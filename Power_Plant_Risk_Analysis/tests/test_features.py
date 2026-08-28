import numpy as np
import pandas as pd

from core.data_loader import load_country_data
from core.features import add_derived_features, add_geo_clusters, encode_fuel


def _sample_country_df():
    return pd.DataFrame(
        [
            {'country': 'IND', 'fuel1': 'Coal', 'capacity_mw': 500.0, 'latitude': 22.0, 'longitude': 78.0,
             'commissioning_year': 2000, 'estimated_generation_gwh': 800.0},
            {'country': 'IND', 'fuel1': 'Solar', 'capacity_mw': 50.0, 'latitude': 23.0, 'longitude': 79.0,
             'commissioning_year': 2020, 'estimated_generation_gwh': 90.0},
            {'country': 'USA', 'fuel1': 'Wind', 'capacity_mw': 300.0, 'latitude': 40.0, 'longitude': -100.0,
             'commissioning_year': 2010, 'estimated_generation_gwh': 500.0},
            {'country': 'IND', 'fuel1': 'Gas', 'capacity_mw': None, 'latitude': 24.0, 'longitude': 80.0,
             'commissioning_year': 2005, 'estimated_generation_gwh': 400.0},
        ]
    )


def test_load_country_data_filters_and_cleans():
    df = load_country_data(_sample_country_df())
    assert (df['country'] == 'IND').all()
    assert (df['latitude'].notna()).all()
    assert (df['longitude'].notna()).all()
    assert (df['capacity_mw'].notna()).all()
    assert 'generation_gwh_2013' in df.columns


def test_derived_features_present():
    df = load_country_data(_sample_country_df())
    df = add_derived_features(df)
    for col in ['plant_age', 'generation_volatility', 'avg_generation', 'generation_std', 'generation_trend', 'utilization_ratio']:
        assert col in df.columns
    assert df['plant_age'].notna().all()
    assert (df['generation_volatility'] >= 0).all()


def test_geo_clusters_and_fuel_encoding():
    df = load_country_data(_sample_country_df())
    df = add_derived_features(df)
    df, kmeans, scaler = add_geo_clusters(df, n_clusters=2)
    df, le_fuel = encode_fuel(df)
    assert 'cluster' in df.columns
    assert df['cluster'].nunique() == 2
    assert 'fuel1_encoded' in df.columns
    assert df['fuel1_encoded'].notna().all()


def test_generation_trend_slope_direction():
    df = pd.DataFrame(
        {
            'country': ['IND', 'IND'],
            'fuel1': ['Coal', 'Solar'],
            'capacity_mw': [100.0, 100.0],
            'latitude': [22.0, 23.0],
            'longitude': [78.0, 79.0],
            'commissioning_year': [2000, 2010],
            'generation_gwh_2013': [100.0, 500.0],
            'generation_gwh_2014': [110.0, 450.0],
            'generation_gwh_2015': [120.0, 400.0],
            'generation_gwh_2016': [130.0, 350.0],
        }
    )
    out = add_derived_features(df)
    assert out.loc[0, 'generation_trend'] > 0
    assert out.loc[1, 'generation_trend'] < 0