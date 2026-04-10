"""Tests for streaming.src.feature_computation."""

import sys
import os
import json

import pytest

# Ensure the src package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from feature_computation import (
    CATEGORIES,
    NUM_CATEGORIES,
    USER_FEATURE_DIM,
    compute_user_features,
    user_features_to_vector,
    serialize_features,
    deserialize_features,
)


class TestComputeUserFeatures:
    def test_single_user_single_click(self):
        events = [{"user_id": "u1", "category": "sneakers"}]
        result = compute_user_features(events)

        assert "u1" in result
        assert result["u1"]["categories"] == {"sneakers": 1}
        assert result["u1"]["total_clicks"] == 1

    def test_single_user_multiple_categories(self):
        events = [
            {"user_id": "u1", "category": "sneakers"},
            {"user_id": "u1", "category": "boots"},
            {"user_id": "u1", "category": "sneakers"},
        ]
        result = compute_user_features(events)

        assert result["u1"]["categories"]["sneakers"] == 2
        assert result["u1"]["categories"]["boots"] == 1
        assert result["u1"]["total_clicks"] == 3

    def test_multiple_users(self):
        events = [
            {"user_id": "u1", "category": "sneakers"},
            {"user_id": "u2", "category": "boots"},
            {"user_id": "u1", "category": "hiking"},
        ]
        result = compute_user_features(events)

        assert len(result) == 2
        assert result["u1"]["total_clicks"] == 2
        assert result["u2"]["total_clicks"] == 1

    def test_empty_events(self):
        assert compute_user_features([]) == {}


class TestUserFeaturesToVector:
    def test_output_length(self):
        features = {"categories": {"sneakers": 3}, "total_clicks": 3}
        vec = user_features_to_vector(features)
        assert len(vec) == USER_FEATURE_DIM

    def test_category_positions(self):
        features = {"categories": {"sneakers": 5, "hiking": 2}, "total_clicks": 7}
        vec = user_features_to_vector(features)

        # sneakers is index 0 in CATEGORIES
        assert vec[CATEGORIES.index("sneakers")] == 5.0
        # hiking is index 9
        assert vec[CATEGORIES.index("hiking")] == 2.0
        # total clicks is last
        assert vec[-1] == 7.0

    def test_zero_vector_for_empty(self):
        features = {"categories": {}, "total_clicks": 0}
        vec = user_features_to_vector(features)
        assert all(v == 0.0 for v in vec)

    def test_unknown_categories_ignored(self):
        features = {"categories": {"unknown_cat": 10}, "total_clicks": 10}
        vec = user_features_to_vector(features)
        # Only the last element (total_clicks) should be non-zero
        assert all(v == 0.0 for v in vec[:-1])
        assert vec[-1] == 10.0


class TestSerialization:
    def test_roundtrip(self):
        original = {"categories": {"sneakers": 3, "boots": 1}, "total_clicks": 4}
        serialized = serialize_features(original)
        deserialized = deserialize_features(serialized)
        assert deserialized == original

    def test_serialize_is_json(self):
        features = {"categories": {}, "total_clicks": 0}
        raw = serialize_features(features)
        parsed = json.loads(raw)
        assert parsed == features
