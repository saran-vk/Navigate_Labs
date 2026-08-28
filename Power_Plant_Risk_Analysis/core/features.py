import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config
from .data_loader import load_country_data
from .labeling import add_risk_labels


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df['plant_age'] = df['commissioning_year'].apply(
        lambda x: config.CURRENT_YEAR - x if pd.notna(x) else np.nan
    )
    df['plant_age'] = df['plant_age'].fillna(df['plant_age'].median())
    gen = df[config.GENERATION_COLS]
    df['generation_volatility'] = gen.std(axis=1) / (gen.mean(axis=1) + 1e-6)
    df['avg_generation'] = gen.mean(axis=1)
    df['generation_std'] = gen.std(axis=1)
    df['generation_trend'] = _linear_slope(gen)
    df['utilization_ratio'] = df['avg_generation'] / (df['capacity_mw'] + 1e-6)
    return df


def _linear_slope(gen: pd.DataFrame) -> pd.Series:
    x = np.arange(gen.shape[1], dtype=float)
    slopes = np.full(len(gen), np.nan)

    for idx, (_, row) in enumerate(gen.iterrows()):
        vals = row.to_numpy(dtype='float64')
        mask = np.isfinite(vals)
        if mask.sum() >= 2:
            slopes[idx] = np.polyfit(x[mask], vals[mask], 1)[0]

    return pd.Series(slopes, index=gen.index)


def add_geo_clusters(
    df: pd.DataFrame,
    kmeans: KMeans | None = None,
    scaler: StandardScaler | None = None,
    n_clusters: int = config.N_GEO_CLUSTERS,
) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    if scaler is None:
        scaler = StandardScaler()
    if kmeans is None:
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=config.RANDOM_STATE,
            n_init=10,
        )

    X_geo = scaler.fit_transform(df[['latitude', 'longitude']])
    df['cluster'] = kmeans.fit_predict(X_geo)
    return df, kmeans, scaler


def encode_fuel(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    le_fuel = LabelEncoder()
    df['fuel1_encoded'] = le_fuel.fit_transform(df['fuel1'].fillna('Unknown'))
    return df, le_fuel


def prepare_dataframe() -> tuple[pd.DataFrame, KMeans, StandardScaler, LabelEncoder]:
    df = load_country_data()
    df = add_derived_features(df)
    df = add_risk_labels(df)
    df, kmeans, scaler = add_geo_clusters(df)
    df, le_fuel = encode_fuel(df)
    return df, kmeans, scaler, le_fuel