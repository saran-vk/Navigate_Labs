import pandas as pd

from core.labeling import add_risk_labels, assign_risk


def _row(fuel, age, capacity, volatility, avg_gen):
    return pd.Series(
        {
            'fuel1': fuel,
            'plant_age': age,
            'capacity_mw': capacity,
            'generation_volatility': volatility,
            'avg_generation': avg_gen,
        }
    )


def test_high_risk_scenario():
    assert assign_risk(_row('Coal', 40, 50, 2.0, 10)) == 'High'


def test_medium_risk_scenario():
    assert assign_risk(_row('Coal', 20, 500, 0.5, 300)) == 'Medium'


def test_low_risk_scenario():
    assert assign_risk(_row('Solar', 5, 1000, 0.1, 2000)) == 'Low'


def test_add_risk_labels_column():
    df = pd.DataFrame(
        [
            {'fuel1': 'Coal', 'plant_age': 40, 'capacity_mw': 50, 'generation_volatility': 2.0, 'avg_generation': 10},
            {'fuel1': 'Solar', 'plant_age': 5, 'capacity_mw': 1000, 'generation_volatility': 0.1, 'avg_generation': 2000},
        ]
    )
    out = add_risk_labels(df)
    assert out['risk_label'].tolist() == ['High', 'Low']