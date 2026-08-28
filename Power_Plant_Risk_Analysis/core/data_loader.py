import numpy as np
import pandas as pd

from . import config


def load_global_data() -> pd.DataFrame:
    df_parts = []
    for part_path in config.GLOBAL_DB_PARTS:
        part = pd.read_csv(part_path, low_memory=False)
        if 'primary_fuel' in part.columns and 'fuel1' not in part.columns:
            part.rename(
                columns={
                    'primary_fuel': 'fuel1',
                    'other_fuel1': 'fuel2',
                    'other_fuel2': 'fuel3',
                    'other_fuel3': 'fuel4',
                },
                inplace=True,
            )
        est_cols = [c for c in part.columns if c.startswith('estimated_generation_gwh_20')]
        if est_cols and 'estimated_generation_gwh' not in part.columns:
            part['estimated_generation_gwh'] = part[est_cols].mean(axis=1)
        df_parts.append(part)

    return pd.concat(df_parts, ignore_index=True)


def load_country_data(df_global: pd.DataFrame | None = None) -> pd.DataFrame:
    if df_global is None:
        df_global = load_global_data()
    df = df_global[df_global['country'] == config.COUNTRY_FILTER].reset_index(drop=True)

    for col in config.GENERATION_COLS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = df[col].fillna(df.get('estimated_generation_gwh', pd.Series(dtype=float)))

    df = df.dropna(subset=config.GENERATION_COLS, how='all').reset_index(drop=True)
    df = df.dropna(subset=['latitude', 'longitude', 'capacity_mw']).reset_index(drop=True)
    return df