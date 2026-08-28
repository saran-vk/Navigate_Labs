import datetime as dt
import json
import math

import joblib
import pandas as pd

from . import config
from .bundle import Bundle


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (pd.Series, pd.Index)):
        return _json_safe(value.to_dict())
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def bundle_exists() -> bool:
    required = [
        config.ARTIFACTS_DIR / 'rf_model.joblib',
        config.ARTIFACTS_DIR / 'kmeans.joblib',
        config.ARTIFACTS_DIR / 'scaler_geo.joblib',
        config.ARTIFACTS_DIR / 'le_fuel.joblib',
        config.ARTIFACTS_DIR / 'le_risk.joblib',
        config.ARTIFACTS_DIR / 'meta.json',
        config.PARQUET_FILE,
    ]
    return all(path.exists() for path in required)


def save_bundle(bundle: Bundle) -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(bundle.model, config.ARTIFACTS_DIR / 'rf_model.joblib')
    joblib.dump(bundle.kmeans, config.ARTIFACTS_DIR / 'kmeans.joblib')
    joblib.dump(bundle.scaler_geo, config.ARTIFACTS_DIR / 'scaler_geo.joblib')
    joblib.dump(bundle.le_fuel, config.ARTIFACTS_DIR / 'le_fuel.joblib')
    joblib.dump(bundle.le_risk, config.ARTIFACTS_DIR / 'le_risk.joblib')
    bundle.df.to_parquet(config.PARQUET_FILE, index=False)

    meta = {
        'created_at': dt.datetime.now().isoformat(timespec='seconds'),
        'current_year': config.CURRENT_YEAR,
        'feature_cols': bundle.feature_cols,
        'train_median': _json_safe(bundle.train_median.to_dict()),
        'model_params': _json_safe(bundle.model.get_params()),
        **bundle.metadata,
    }
    with open(config.ARTIFACTS_DIR / 'meta.json', 'w') as fh:
        json.dump(meta, fh, indent=2)


def load_bundle() -> Bundle:
    from .trainer import prepare_train_test

    if not bundle_exists():
        raise FileNotFoundError('No persisted model bundle found. Train first.')

    model = joblib.load(config.ARTIFACTS_DIR / 'rf_model.joblib')
    kmeans = joblib.load(config.ARTIFACTS_DIR / 'kmeans.joblib')
    scaler_geo = joblib.load(config.ARTIFACTS_DIR / 'scaler_geo.joblib')
    le_fuel = joblib.load(config.ARTIFACTS_DIR / 'le_fuel.joblib')
    le_risk = joblib.load(config.ARTIFACTS_DIR / 'le_risk.joblib')

    with open(config.ARTIFACTS_DIR / 'meta.json') as fh:
        meta = json.load(fh)

    if meta.get('feature_cols') != config.ACTIVE_FEATURE_COLS:
        raise ValueError(
            'Persisted feature set does not match active config; '
            'expected a retrain.'
        )
    if meta.get('current_year') != config.CURRENT_YEAR:
        raise ValueError('Persisted model uses a different current year; retrain.')

    df = pd.read_parquet(config.PARQUET_FILE)
    train_median = pd.Series(meta['train_median'], dtype='float64')

    X_train, X_test, y_train, y_test, le_risk_loaded, train_median_recomputed = prepare_train_test(
        df, feature_cols=config.ACTIVE_FEATURE_COLS
    )

    return Bundle(
        model=model,
        kmeans=kmeans,
        scaler_geo=scaler_geo,
        le_fuel=le_fuel,
        le_risk=le_risk,
        feature_cols=config.ACTIVE_FEATURE_COLS,
        train_median=train_median_recomputed,
        df=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        metadata=meta,
    )


def record_metrics(record: dict) -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.ARTIFACTS_DIR / 'model_metrics.csv'
    row = {'timestamp': dt.datetime.now().isoformat(timespec='seconds'), **_json_safe(record)}

    if path.exists():
        existing = pd.read_csv(path)
        pd.concat([existing, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
    else:
        pd.DataFrame([row]).to_csv(path, index=False)


def load_metrics_history() -> pd.DataFrame:
    path = config.ARTIFACTS_DIR / 'model_metrics.csv'
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()