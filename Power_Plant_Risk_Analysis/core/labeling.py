import pandas as pd

from . import config


def _fuel_risk(fuel: str) -> int:
    if fuel in config.HIGH_RISK_FUELS:
        return 2
    if fuel in config.LOW_RISK_FUELS:
        return 0
    return 1


def _age_risk(plant_age: float) -> int:
    if plant_age > 30:
        return 2
    if plant_age > 15:
        return 1
    return 0


def _capacity_risk(capacity_mw: float) -> int:
    if capacity_mw < 100:
        return 2
    if capacity_mw < 500:
        return 1
    return 0


def _volatility_risk(volatility: float) -> int:
    if volatility > 1.0:
        return 2
    if volatility > 0.3:
        return 1
    return 0


def _utilization_risk(avg_generation: float, capacity_mw: float) -> int:
    gen_ratio = avg_generation / (capacity_mw + 1e-6)
    if gen_ratio < 0.5:
        return 2
    if gen_ratio < 1.5:
        return 1
    return 0


def assign_risk(row: pd.Series) -> str:
    fuel_risk = _fuel_risk(row.get('fuel1', 'Unknown'))
    age_risk = _age_risk(row['plant_age'])
    cap_risk = _capacity_risk(row['capacity_mw'])
    vol_risk = _volatility_risk(row['generation_volatility'])
    util_risk = _utilization_risk(row['avg_generation'], row['capacity_mw'])

    total = fuel_risk + age_risk + cap_risk + vol_risk + util_risk
    if total >= 6:
        return 'High'
    if total >= 3:
        return 'Medium'
    return 'Low'


def add_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    df['risk_label'] = df.apply(assign_risk, axis=1)
    return df