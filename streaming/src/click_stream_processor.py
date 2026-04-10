"""VelocityRec – PySpark Structured Streaming click-event processor.

Consumes ``click_events`` from Kafka, computes sliding-window category
affinities per user, and sinks them into Redis for the serving layer.
"""

from __future__ import annotations

import json
import os

from pyspark.sql import SparkSession, DataFrame  # type: ignore[import-unresolved]
from pyspark.sql.functions import (  # type: ignore[import-unresolved]
    col,
    count,
    from_json,
    window,
)
from pyspark.sql.types import (  # type: ignore[import-unresolved]
    LongType,
    StringType,
    StructField,
    StructType,
)

import redis

CLICK_SCHEMA = StructType(
    [
        StructField("user_id", StringType()),
        StructField("product_id", StringType()),
        StructField("category", StringType()),
        StructField("timestamp", LongType()),
    ]
)


def create_spark_session(app_name: str = "VelocityRecStreaming") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config(
            "spark.jars.packages",
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0",
        )
        .getOrCreate()
    )


def build_streaming_query(
    spark: SparkSession,
    kafka_servers: str,
    redis_host: str,
    redis_port: int,
):
    """Build and start the streaming query."""

    raw_stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", kafka_servers)
        .option("subscribe", "click_events")
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    clicks = (
        raw_stream.select(
            from_json(col("value").cast("string"), CLICK_SCHEMA).alias("data")
        )
        .select("data.*")
        .withColumn("event_time", (col("timestamp") / 1000).cast("timestamp"))
    )

    # Sliding window: 2-minute window, sliding every 30 seconds
    category_counts = (
        clicks.withWatermark("event_time", "1 minute")
        .groupBy(
            col("user_id"),
            window(col("event_time"), "2 minutes", "30 seconds"),
            col("category"),
        )
        .agg(count("*").alias("click_count"))
    )

    def _write_batch(df: DataFrame, epoch_id: int) -> None:  # noqa: ARG001
        write_features_to_redis(df, redis_host, redis_port)

    query = (
        category_counts.writeStream.foreachBatch(_write_batch)
        .outputMode("update")
        .option("checkpointLocation", "/tmp/velocityrec_checkpoint")
        .start()
    )
    return query


def write_features_to_redis(
    df: DataFrame,
    redis_host: str,
    redis_port: int,
) -> None:
    """Collect micro-batch rows and upsert user features into Redis."""
    if df.rdd.isEmpty():
        return

    rows = df.collect()
    user_features: dict[str, dict] = {}
    for row in rows:
        uid = row.user_id
        if uid not in user_features:
            user_features[uid] = {"categories": {}, "total_clicks": 0}
        user_features[uid]["categories"][row.category] = int(row.click_count)
        user_features[uid]["total_clicks"] += int(row.click_count)

    r = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
    pipe = r.pipeline()
    for uid, features in user_features.items():
        key = f"user_features:{uid}"
        pipe.set(key, json.dumps(features))
        pipe.expire(key, 300)  # 5-minute TTL
    pipe.execute()


# ------------------------------------------------------------------
# Entry-point
# ------------------------------------------------------------------
if __name__ == "__main__":
    kafka_servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    redis_host = os.environ.get("REDIS_HOST", "localhost")
    redis_port = int(os.environ.get("REDIS_PORT", "6379"))

    spark = create_spark_session()
    query = build_streaming_query(spark, kafka_servers, redis_host, redis_port)
    query.awaitTermination()
