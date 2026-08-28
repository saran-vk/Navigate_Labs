import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from . import config
from .model_factory import build_gradient_boosting, build_rf


def prepare_train_test(
    df: pd.DataFrame,
    feature_cols: list[str] = config.ACTIVE_FEATURE_COLS,
) -> tuple:
    X = df[feature_cols].copy()
    y = df['risk_label'].copy()

    le_risk = LabelEncoder()
    y_encoded = le_risk.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=config.TRAIN_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y_encoded,
    )

    train_median = X_train.median()
    X_train = X_train.fillna(train_median)
    X_test = X_test.fillna(train_median)

    return X_train, X_test, y_train, y_test, le_risk, train_median


def fit_rf(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    model = build_rf()
    model.fit(X_train, y_train)
    return model


def cv_f1_scores(model, X_train: pd.DataFrame, y_train: pd.Series) -> float:
    cv = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_weighted')
    return float(scores.mean()), float(scores.std())


def tune_rf(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    grid: dict | None = None,
) -> tuple[RandomForestClassifier, dict]:
    from sklearn.model_selection import GridSearchCV

    grid = grid or config.RF_TUNING_GRID
    base = build_rf()
    search = GridSearchCV(
        base,
        grid,
        cv=StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE),
        scoring='f1_weighted',
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def tune_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    grid: dict | None = None,
) -> tuple[GradientBoostingClassifier, dict]:
    from sklearn.model_selection import GridSearchCV

    grid = grid or config.GB_TUNING_GRID
    base = build_gradient_boosting()
    search = GridSearchCV(
        base,
        grid,
        cv=StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE),
        scoring='f1_weighted',
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_