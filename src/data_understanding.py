"""CRISP-DM Tahap 2: Data Understanding — Pemuatan, Audit Kualitas, dan EDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATASET_PATH, MONTH_ORDER, TARGET_COL


def load_raw_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Memuat dataset UCI Bank Marketing (bank-full.csv) dan membersihkan spasi string."""
    df = pd.read_csv(path, sep=";")
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()
    return df


def compute_data_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Menjalankan audit kualitas data sesuai BAB 3.5 proposal penelitian."""
    total_rows = int(len(df))
    total_cols = int(df.shape[1])

    target_counts = df[TARGET_COL].value_counts().to_dict()
    yes_count = int(target_counts.get("yes", 0))
    no_count = int(target_counts.get("no", 0))

    unknown_stats = []
    for col in ["job", "education", "contact", "poutcome"]:
        cnt = int((df[col] == "unknown").sum())
        unknown_stats.append(
            {
                "kolom": col,
                "jumlah_unknown": cnt,
                "persentase": round(cnt / total_rows * 100, 2),
            }
        )

    full_duplicates = int(df.duplicated().sum())
    no_duration_duplicates = int(df.drop(columns=["duration"]).duplicated().sum())
    pdays_neg1_count = int((df["pdays"] == -1).sum())
    previous_zero_count = int((df["previous"] == 0).sum())
    pdays_prev_mismatch = int(((df["pdays"] == -1) != (df["previous"] == 0)).sum())
    negative_balance_count = int((df["balance"] < 0).sum())
    missing_nan_total = int(df.isna().sum().sum())

    return {
        "total_rows": total_rows,
        "total_cols": total_cols,
        "yes_count": yes_count,
        "no_count": no_count,
        "yes_pct": round(yes_count / total_rows * 100, 2),
        "no_pct": round(no_count / total_rows * 100, 2),
        "imbalance_ratio": round(no_count / max(yes_count, 1), 2),
        "missing_nan_total": missing_nan_total,
        "unknown_stats": unknown_stats,
        "full_duplicates": full_duplicates,
        "no_duration_duplicates": no_duration_duplicates,
        "pdays_neg1_count": pdays_neg1_count,
        "previous_zero_count": previous_zero_count,
        "pdays_prev_mismatch": pdays_prev_mismatch,
        "negative_balance_count": negative_balance_count,
    }


def _crosstab_conversion(df: pd.DataFrame, col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
    """Menghitung tabulasi silang jumlah & tingkat konversi yes per kategori."""
    ct = pd.crosstab(df[col], df[TARGET_COL])
    for val in ["no", "yes"]:
        if val not in ct.columns:
            ct[val] = 0
    ct["total"] = ct["no"] + ct["yes"]
    ct["yes_rate"] = np.where(ct["total"] > 0, ct["yes"] / ct["total"] * 100, 0.0)

    if order:
        idx = [x for x in order if x in ct.index]
        remaining = [x for x in ct.index if x not in idx]
        ct = ct.loc[idx + remaining]
    else:
        ct = ct.sort_values("yes_rate", ascending=False)

    rows = []
    for k, r in ct.iterrows():
        rows.append(
            {
                "kategori": str(k),
                "no": int(r["no"]),
                "yes": int(r["yes"]),
                "total": int(r["total"]),
                "yes_rate": round(float(r["yes_rate"]), 2),
            }
        )
    return rows


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Menghasilkan ringkasan statistik & agregasi EDA untuk caching cepat."""
    audit = compute_data_audit(df)

    # Kelompok usia
    age_bins = [17, 25, 35, 45, 55, 65, 100]
    age_labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
    temp = df.copy()
    temp["age_group"] = pd.cut(temp["age"], bins=age_bins, labels=age_labels)
    age_group_stats = _crosstab_conversion(temp, "age_group", order=age_labels)

    # Kelompok saldo (kuartil/rentang bisnis)
    bal_bins = [-100000, 0, 500, 2000, 1000000]
    bal_labels = ["Negatif (<€0)", "Rendah (€0-500)", "Menengah (€501-2000)", "Tinggi (>€2000)"]
    temp["balance_group"] = pd.cut(temp["balance"], bins=bal_bins, labels=bal_labels, include_lowest=True)
    balance_group_stats = _crosstab_conversion(temp, "balance_group", order=bal_labels)

    # Statistik deskriptif numerik per kelas target
    num_cols = ["age", "balance", "duration", "campaign", "pdays", "previous"]
    numeric_summary = []
    for col in num_cols:
        s_all = df[col]
        s_yes = df.loc[df[TARGET_COL] == "yes", col]
        s_no = df.loc[df[TARGET_COL] == "no", col]
        numeric_summary.append(
            {
                "atribut": col,
                "mean_all": round(float(s_all.mean()), 2),
                "median_all": round(float(s_all.median()), 2),
                "min": round(float(s_all.min()), 2),
                "max": round(float(s_all.max()), 2),
                "mean_yes": round(float(s_yes.mean()), 2),
                "median_yes": round(float(s_yes.median()), 2),
                "mean_no": round(float(s_no.mean()), 2),
                "median_no": round(float(s_no.median()), 2),
            }
        )

    crosstabs = {
        "job": _crosstab_conversion(df, "job"),
        "marital": _crosstab_conversion(df, "marital"),
        "education": _crosstab_conversion(df, "education"),
        "housing": _crosstab_conversion(df, "housing"),
        "loan": _crosstab_conversion(df, "loan"),
        "default": _crosstab_conversion(df, "default"),
        "contact": _crosstab_conversion(df, "contact"),
        "month": _crosstab_conversion(df, "month", order=MONTH_ORDER),
        "poutcome": _crosstab_conversion(df, "poutcome"),
        "age_group": age_group_stats,
        "balance_group": balance_group_stats,
    }

    return {
        "audit": audit,
        "numeric_summary": numeric_summary,
        "crosstabs": crosstabs,
    }
