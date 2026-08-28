from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'powerplantdatabases'
ARTIFACTS_DIR = BASE_DIR / 'artifacts'
RESULTS_FILE = BASE_DIR / 'data' / 'risk_predictions.csv'
PARQUET_FILE = ARTIFACTS_DIR / 'india_plants.parquet'

GLOBAL_DB_PARTS = [
    DATA_DIR / 'global_power_plant_database_1.csv',
    DATA_DIR / 'global_power_plant_database_2.csv',
    DATA_DIR / 'global_power_plant_database_3.csv',
]

COUNTRY_FILTER = 'IND'
CURRENT_YEAR = 2026

GENERATION_COLS = [
    'generation_gwh_2013',
    'generation_gwh_2014',
    'generation_gwh_2015',
    'generation_gwh_2016',
]

HIGH_RISK_FUELS = {'Coal', 'Oil', 'Gas'}
LOW_RISK_FUELS = {'Solar', 'Wind', 'Hydro'}

RISK_COLORS = {'High': '#e74c3c', 'Medium': '#f39c12', 'Low': '#2ecc71'}
RISK_ORDER = ['Low', 'Medium', 'High']

N_GEO_CLUSTERS = 6
RANDOM_STATE = 42

TRAIN_SIZE = 0.2
N_SPLITS = 5

BASE_FEATURE_COLS = [
    'cluster',
    'capacity_mw',
    'plant_age',
    'generation_volatility',
    'avg_generation',
    'fuel1_encoded',
]

ENRICHED_FEATURE_COLS = [
    'cluster',
    'capacity_mw',
    'plant_age',
    'generation_volatility',
    'avg_generation',
    'generation_std',
    'generation_trend',
    'utilization_ratio',
    'fuel1_encoded',
]

ACTIVE_FEATURE_COLS = ENRICHED_FEATURE_COLS

RF_PARAMS = dict(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight='balanced',
)

GB_PARAMS = dict(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=RANDOM_STATE,
)

SVC_PARAMS = dict(
    kernel='rbf',
    C=10,
    gamma='scale',
    class_weight='balanced',
    random_state=RANDOM_STATE,
)

KMEANS_PARAMS = dict(n_clusters=N_GEO_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
GMM_PARAMS = dict(n_components=N_GEO_CLUSTERS, random_state=RANDOM_STATE, n_init=5)

RF_TUNING_GRID = {
    'n_estimators': [100, 200],
    'max_depth': [10, 15, 20],
    'min_samples_leaf': [1, 2],
}

GB_TUNING_GRID = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.05, 0.1],
}