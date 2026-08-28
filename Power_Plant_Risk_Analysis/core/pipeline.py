import numpy as np
import pandas as pd

from . import config
from .bundle import Bundle
from .evaluator import (
    classification_metrics,
    compare_feature_sets,
    cv_f1_scores,
    latency_bench,
)
from .features import prepare_dataframe
from .registry import bundle_exists, load_bundle, record_metrics, save_bundle
from .trainer import prepare_train_test, tune_rf


def build_bundle(tune: bool = True, force_feature_cols: list[str] | None = None) -> Bundle:
    feature_cols = force_feature_cols or config.ACTIVE_FEATURE_COLS

    df, kmeans, scaler_geo, le_fuel = prepare_dataframe()
    X_train, X_test, y_train, y_test, le_risk, train_median = prepare_train_test(
        df, feature_cols=feature_cols
    )

    if tune:
        model, best_params = tune_rf(X_train, y_train)
    else:
        from .trainer import fit_rf

        model = fit_rf(X_train, y_train)
        best_params = {}

    y_pred = model.predict(X_test)
    metrics = classification_metrics(y_test, y_pred)
    cv_mean, cv_std = cv_f1_scores(model, X_train, y_train)
    avg_latency, p95_latency, throughput = latency_bench(model, X_test, n_runs=50)

    metadata = {
        'feature_cols': feature_cols,
        'best_params': best_params,
        'tuned': tune,
        'metrics': {
            'accuracy': metrics['Accuracy'],
            'precision': metrics['Precision'],
            'recall': metrics['Recall'],
            'f1': metrics['F1-Score'],
            'cv_f1_mean': cv_mean,
            'cv_f1_std': cv_std,
            'latency_ms': avg_latency,
            'p95_latency_ms': p95_latency,
            'throughput': throughput,
        },
    }

    bundle = Bundle(
        model=model,
        kmeans=kmeans,
        scaler_geo=scaler_geo,
        le_fuel=le_fuel,
        le_risk=le_risk,
        feature_cols=feature_cols,
        train_median=train_median,
        df=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        metadata=metadata,
    )

    save_bundle(bundle)
    record_metrics(bundle.metadata['metrics'])
    return bundle


def rebuild_bundle(tune: bool = True) -> Bundle:
    return build_bundle(tune=tune)


def get_bundle() -> Bundle:
    if bundle_exists():
        try:
            return load_bundle()
        except (ValueError, FileNotFoundError, KeyError):
            pass
    return build_bundle()


if __name__ == '__main__':
    print('Training and persisting model bundle...')
    bundle = build_bundle()
    print(f"feature_cols={bundle.feature_cols}")
    print(f"best_params={bundle.metadata.get('best_params')}")
    print(f"metrics={bundle.metadata['metrics']}")