FROM apache/airflow:2.8.0-python3.11

USER airflow
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt || true

COPY dags/ /opt/airflow/dags/
