"""
Tests for preprocessing pipeline.
"""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import (
    TemporalFeatureEngineer,
    AmountDeviationEngineer,
    build_feature_pipeline,
)


@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "Time": np.random.uniform(0, 172800, n),  # 48 hours
        "Amount": np.random.exponential(scale=100, size=n),
        "V1": np.random.randn(n),
        "V2": np.random.randn(n),
        "Class": np.random.choice([0, 1], size=n, p=[0.998, 0.002]),
    })


def test_temporal_features(sample_df):
    eng = TemporalFeatureEngineer()
    out = eng.fit_transform(sample_df)

    assert "hour_of_day" in out.columns
    assert "is_night" in out.columns
    assert out["hour_of_day"].between(0, 23).all()
    assert out["is_night"].isin([0, 1]).all()


def test_amount_deviation(sample_df):
    eng = AmountDeviationEngineer()
    out = eng.fit_transform(sample_df)

    assert "amount_deviation" in out.columns
    assert "amount_log" in out.columns
    assert (out["amount_log"] >= 0).all()
    # Z-scores should be centred near 0
    assert abs(out["amount_deviation"].mean()) < 1.0


def test_no_nans_after_pipeline(sample_df):
    pipeline = build_feature_pipeline()
    X = sample_df.drop(columns=["Class"])
    out = pipeline.fit_transform(X)
    assert not np.isnan(out).any(), "Pipeline output contains NaN values"


def test_pipeline_deterministic(sample_df):
    X = sample_df.drop(columns=["Class"])
    p1 = build_feature_pipeline()
    p2 = build_feature_pipeline()
    out1 = p1.fit_transform(X)
    out2 = p2.fit_transform(X)
    np.testing.assert_array_almost_equal(out1, out2)
