from dataclasses import dataclass, field

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class Bundle:
    model: RandomForestClassifier
    kmeans: KMeans
    scaler_geo: StandardScaler
    le_fuel: LabelEncoder
    le_risk: LabelEncoder
    feature_cols: list
    train_median: pd.Series
    df: pd.DataFrame
    X_train: pd.DataFrame = field(repr=False)
    X_test: pd.DataFrame = field(repr=False)
    y_train: pd.Series = field(repr=False)
    y_test: pd.Series = field(repr=False)
    metadata: dict = field(default_factory=dict, repr=False)