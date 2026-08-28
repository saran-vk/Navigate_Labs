import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config


def encode_fuel_value(fuel: str, le_fuel: LabelEncoder) -> int:
    if fuel in le_fuel.classes_:
        return int(le_fuel.transform([fuel])[0])
    if 'Unknown' in le_fuel.classes_:
        return int(le_fuel.transform(['Unknown'])[0])
    return int(le_fuel.transform([le_fuel.classes_[0]])[0])


def _feature_row(
    cluster: int,
    capacity_mw: float,
    plant_age: float,
    generation_volatility: float,
    avg_generation: float,
    fuel_encoded: int,
    feature_cols: list[str],
) -> pd.DataFrame:
    values = {
        'cluster': cluster,
        'capacity_mw': capacity_mw,
        'plant_age': plant_age,
        'generation_volatility': generation_volatility,
        'avg_generation': avg_generation,
        'fuel1_encoded': fuel_encoded,
        'utilization_ratio': avg_generation / (capacity_mw + 1e-6),
    }
    return pd.DataFrame([{c: values.get(c, np.nan) for c in feature_cols}])


def predict_one(
    model: RandomForestClassifier,
    kmeans: KMeans,
    scaler_geo: StandardScaler,
    le_fuel: LabelEncoder,
    le_risk: LabelEncoder,
    train_median: pd.Series,
    feature_cols: list[str],
    fuel_type: str,
    capacity_mw: float,
    commissioning_year: int,
    latitude: float,
    longitude: float,
    avg_generation: float,
    generation_volatility: float,
    current_year: int = config.CURRENT_YEAR,
    generation_std: float | None = None,
    generation_trend: float | None = None,
) -> tuple[str, int, int, float]:
    plant_age = current_year - commissioning_year
    fuel_encoded = encode_fuel_value(fuel_type, le_fuel)
    geo_scaled = scaler_geo.transform([[latitude, longitude]])
    cluster = int(kmeans.predict(geo_scaled)[0])

    row = _feature_row(
        cluster,
        capacity_mw,
        plant_age,
        generation_volatility,
        avg_generation,
        fuel_encoded,
        feature_cols,
    )

    if 'generation_std' in feature_cols:
        row['generation_std'] = generation_std if generation_std is not None else np.nan
    if 'generation_trend' in feature_cols:
        row['generation_trend'] = generation_trend if generation_trend is not None else np.nan
    if 'utilization_ratio' in feature_cols:
        row['utilization_ratio'] = avg_generation / (capacity_mw + 1e-6)

    row = row.fillna(train_median.to_dict())

    start = time.perf_counter()
    pred = model.predict(row)[0]
    latency = (time.perf_counter() - start) * 1000

    risk_label = le_risk.inverse_transform([pred])[0]
    return risk_label, plant_age, cluster, float(latency)


def predict_bulk(
    model: RandomForestClassifier,
    kmeans: KMeans,
    scaler_geo: StandardScaler,
    le_fuel: LabelEncoder,
    le_risk: LabelEncoder,
    train_median: pd.Series,
    feature_cols: list[str],
    bulk: pd.DataFrame,
    current_year: int = config.CURRENT_YEAR,
) -> pd.DataFrame:
    out = bulk.copy()
    out['plant_age'] = current_year - out['commissioning_year']
    out['fuel1_encoded'] = out['fuel1'].fillna('Unknown').map(
        lambda f: encode_fuel_value(f, le_fuel)
    )
    geo_scaled = scaler_geo.transform(out[['latitude', 'longitude']])
    out['cluster'] = kmeans.predict(geo_scaled)

    if 'utilization_ratio' in feature_cols and 'utilization_ratio' not in out.columns:
        out['utilization_ratio'] = out['avg_generation'] / (out['capacity_mw'] + 1e-6)
    if 'generation_std' in feature_cols and 'generation_std' not in out.columns:
        out['generation_std'] = np.nan
    if 'generation_trend' in feature_cols and 'generation_trend' not in out.columns:
        out['generation_trend'] = np.nan

    input_features = out[feature_cols].fillna(train_median.to_dict())

    start = time.perf_counter()
    preds = model.predict(input_features)
    total_time = (time.perf_counter() - start) * 1000

    out['risk_label'] = le_risk.inverse_transform(preds)
    out['latency_ms'] = round(total_time / len(out), 2)

    return out