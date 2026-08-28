import numpy as np
import pandas as pd
import pytest

from core import get_bundle
from core.predict import predict_bulk, predict_one
from core.registry import bundle_exists


@pytest.fixture(scope='module')
def bundle():
    if not bundle_exists():
        pytest.skip('No persisted model bundle found; run pipeline first')
    return get_bundle()


def test_predict_one_valid_output(bundle):
    label, age, cluster, latency = predict_one(
        bundle.model, bundle.kmeans, bundle.scaler_geo, bundle.le_fuel,
        bundle.le_risk, bundle.train_median, bundle.feature_cols,
        'Coal', 500.0, 1995, 22.0, 78.0, 2000.0, 0.5,
    )
    assert label in bundle.le_risk.classes_
    assert age == 31
    assert latency > 0


def test_predict_one_unknown_fuel_falls_back(bundle):
    label, _, _, _ = predict_one(
        bundle.model, bundle.kmeans, bundle.scaler_geo, bundle.le_fuel,
        bundle.le_risk, bundle.train_median, bundle.feature_cols,
        'Fusion', 100.0, 2000, 23.0, 70.0, 150.0, 0.2,
    )
    assert label in bundle.le_risk.classes_


def test_predict_bulk_columns(bundle):
    bulk = pd.DataFrame(
        [
            {'fuel1': 'Coal', 'capacity_mw': 500.0, 'latitude': 22.0, 'longitude': 78.0,
             'commissioning_year': 1995, 'avg_generation': 2000.0, 'generation_volatility': 0.5},
            {'fuel1': 'Solar', 'capacity_mw': 50.0, 'latitude': 25.0, 'longitude': 75.0,
             'commissioning_year': 2018, 'avg_generation': 120.0, 'generation_volatility': 0.05},
        ]
    )
    out = predict_bulk(
        bundle.model, bundle.kmeans, bundle.scaler_geo, bundle.le_fuel,
        bundle.le_risk, bundle.train_median, bundle.feature_cols, bulk,
    )
    for col in ['plant_age', 'cluster', 'risk_label', 'latency_ms']:
        assert col in out.columns
    assert len(out) == 2
    assert out['risk_label'].isin(bundle.le_risk.classes_).all()