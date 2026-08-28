import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from . import config
from .model_factory import supervised_models, unsupervised_models
from .trainer import cv_f1_scores, fit_rf


def classification_metrics(y_true, y_pred) -> dict:
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='weighted'),
        'Recall': recall_score(y_true, y_pred, average='weighted'),
        'F1-Score': f1_score(y_true, y_pred, average='weighted'),
    }


def roc_auc_ovr(model, X_test: pd.DataFrame, y_test, classes: np.ndarray) -> float:
    if len(classes) < 2:
        return np.nan
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X_test)
    else:
        return np.nan
    return float(roc_auc_score(y_test, proba, multi_class='ovr', average='macro'))


def full_report(model, X_test: pd.DataFrame, y_test, classes: np.ndarray) -> pd.DataFrame:
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).transpose(), y_pred


def latency_bench(model, X_test: pd.DataFrame, n_runs: int = 100) -> tuple[float, float, float]:
    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        model.predict(X_test)
        latencies.append((time.perf_counter() - start) * 1000)
    return (
        float(np.mean(latencies)),
        float(np.percentile(latencies, 95)),
        float(len(X_test) / (np.mean(latencies) / 1000)),
    )


def run_supervised_comparison(
    X_train: pd.DataFrame,
    y_train,
    X_test: pd.DataFrame,
    y_test,
    progress_cb=None,
) -> tuple[dict, pd.DataFrame]:
    models = supervised_models()
    results = {}

    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_weighted')

        start = time.perf_counter()
        for _ in range(50):
            model.predict(X_test)
        latency = (time.perf_counter() - start) / 50 * 1000

        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred, average='weighted'),
            'CV F1 (mean)': float(cv_f1.mean()),
            'CV F1 (std)': float(cv_f1.std()),
            'Latency (ms)': float(latency),
            'y_pred': y_pred,
        }
        if progress_cb:
            progress_cb((i + 1) / len(models), f'Trained {name}')

    table = pd.DataFrame(
        {k: {m: v for m, v in vals.items() if m != 'y_pred'} for k, vals in results.items()}
    ).T
    return results, table


def run_unsupervised_comparison(
    df: pd.DataFrame,
    progress_cb=None,
) -> tuple[dict, pd.DataFrame]:
    models = unsupervised_models()
    scaler = StandardScaler()
    X_geo = scaler.fit_transform(df[['latitude', 'longitude']])

    results = {}
    for i, (name, model) in enumerate(models.items()):
        labels = model.fit_predict(X_geo)
        results[name] = {
            'Silhouette': float(silhouette_score(X_geo, labels)),
            'Cluster Dist': dict(pd.Series(labels).value_counts().sort_index()),
        }
        if progress_cb:
            progress_cb((i + 1) / len(models), f'Trained {name}')

    table = pd.DataFrame(
        {k: {m: v for m, v in vals.items() if m != 'Cluster Dist'} for k, vals in results.items()}
    ).T
    return results, table


def compare_feature_sets(
    df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    progress_cb=None,
) -> pd.DataFrame:
    from .trainer import prepare_train_test

    rows = []
    for i, (name, cols) in enumerate(feature_sets.items()):
        X_train, X_test, y_train, y_test, _, _ = prepare_train_test(df, feature_cols=cols)
        model = fit_rf(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_mean, cv_std = cv_f1_scores(model, X_train, y_train)
        rows.append(
            {
                'Feature Set': name,
                'Features': len(cols),
                'Accuracy': accuracy_score(y_test, y_pred),
                'F1-Score': f1_score(y_test, y_pred, average='weighted'),
                'CV F1 (mean)': cv_mean,
                'CV F1 (std)': cv_std,
            }
        )
        if progress_cb:
            progress_cb((i + 1) / len(feature_sets), f'Evaluated {name}')

    return pd.DataFrame(rows)