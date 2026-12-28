"""Apply automatic cleaning steps to a dataframe."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# Share of the filled cells that must parse before a text column is treated as
# numbers. The rest are replaced, and the app lists them before repair.
NUMERIC_SHARE = 0.8
# A column with this few distinct values is a flag, code or small count: its
# rare values are information, not measurement errors.
MAX_DISCRETE_VALUES = 10


def is_mostly_numeric(s: pd.Series) -> bool:
    filled = int(s.notna().sum())
    return filled > 0 and pd.to_numeric(s, errors="coerce").notna().sum() >= NUMERIC_SHARE * filled


def outlier_columns(df: pd.DataFrame) -> List[str]:
    """Columns checked for |z| > 3, by both detection and repair."""
    return [
        c for c in df.columns
        if is_mostly_numeric(df[c])
        and pd.to_numeric(df[c], errors="coerce").nunique() > MAX_DISCRETE_VALUES
    ]


def replaced_values(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Text that repair will overwrite, per column, because the column is converted to numbers."""
    lost: Dict[str, List[str]] = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) and is_mostly_numeric(df[col]):
            bad = df[col].notna() & pd.to_numeric(df[col], errors="coerce").isna()
            if bad.any():
                lost[str(col)] = [str(v) for v in df.loc[bad, col]]
    return lost


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            if is_mostly_numeric(out[col]):
                out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].isna().all():
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = 0.0
            else:
                out[col] = ""
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            med = out[col].median()
            fill = 0.0 if pd.isna(med) else med
            out[col] = out[col].fillna(fill)
        else:
            mode = out[col].mode()
            fill = mode.iloc[0] if len(mode) else ""
            out[col] = out[col].fillna(fill)
    return out


def _drop_outlier_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = outlier_columns(out)
    if not numeric_cols or len(out) < 2:
        return out
    sub = out[numeric_cols].copy()
    filled = sub.fillna(sub.median())
    filled = filled.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    scaler = StandardScaler()
    z = scaler.fit_transform(filled)
    keep = ~np.any(np.abs(z) > 3, axis=1)
    return out.loc[keep].copy()


def _downcast_whole_number_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Use int64 for float columns whose values are all finite whole numbers (e.g. salary, ids)."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_float_dtype(out[col]):
            continue
        s = out[col]
        if s.isna().any():
            continue
        vals = s.to_numpy(dtype=np.float64, copy=False)
        if vals.size == 0:
            continue
        if not np.isfinite(vals).all():
            continue
        if not (np.abs(vals - np.round(vals)) < 1e-9).all():
            continue
        rounded = np.round(vals).astype(np.int64, copy=False)
        if rounded.max() > np.iinfo(np.int64).max or rounded.min() < np.iinfo(np.int64).min:
            continue
        out[col] = rounded
    return out


def _drop_corrupted_rows(df: pd.DataFrame, nan_threshold_ratio: float = 0.5) -> pd.DataFrame:
    thresh = max(1, int(nan_threshold_ratio * len(df.columns)))
    ok = df.isna().sum(axis=1) <= thresh
    return df.loc[ok].copy()


def repair_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply fixes in order:
    1. Coerce object columns that are mostly numeric via to_numeric(errors='coerce')
    2. Drop rows with excessive NaN (corrupted/partial rows)
    3. Fill missing: all-null numeric columns -> 0.0, all-null text -> ""; else median (numeric) / mode (text)
    4. Remove duplicate rows
    5. Remove rows with |z| > 3 on any numeric column (scaling uses a NaN-safe filled matrix)
    6. Downcast float columns to int64 when every value is a finite whole number
    """
    cleaned = df.copy()
    cleaned = _coerce_numeric_columns(cleaned)
    cleaned = _drop_corrupted_rows(cleaned, nan_threshold_ratio=0.5)
    cleaned = _fill_missing(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = _drop_outlier_rows(cleaned)
    cleaned = cleaned.reset_index(drop=True)
    cleaned = _downcast_whole_number_floats(cleaned)
    return cleaned
