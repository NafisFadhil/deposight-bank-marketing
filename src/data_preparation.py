"""CRISP-DM Tahap 3: Data Preparation — Encoding, Pemisahan Skenario & Stratified Split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    BINARY_COLS,
    FEATURES_SCENARIO_1,
    FEATURES_SCENARIO_2,
    NOMINAL_COLS,
    NUMERIC_COLS_NO_DURATION,
    NUMERIC_COLS_WITH_DURATION,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


class BankMarketingPreprocessor:
    """Preprocessor deterministik sesuai BAB 3.5 & BAB 4.3 proposal:
    - Binary Label Encoding (no=0, yes=1) untuk default, housing, loan.
    - One-Hot Encoding untuk fitur nominal multikelas (mempertahankan 'unknown').
    - Tanpa scaling numerik agar aturan ambang batas pohon tetap pada satuan asli.
    """

    def __init__(self, include_duration: bool = False) -> None:
        self.include_duration = include_duration
        self.raw_features = (
            list(FEATURES_SCENARIO_2) if include_duration else list(FEATURES_SCENARIO_1)
        )
        self.numeric_cols = (
            list(NUMERIC_COLS_WITH_DURATION)
            if include_duration
            else list(NUMERIC_COLS_NO_DURATION)
        )
        self.binary_cols = list(BINARY_COLS)
        self.nominal_cols = list(NOMINAL_COLS)
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.feature_names_: list[str] = []
        self.is_fitted_ = False

    def fit(self, df: pd.DataFrame) -> "BankMarketingPreprocessor":
        self.encoder.fit(df[self.nominal_cols].astype(str))
        ohe_names = list(self.encoder.get_feature_names_out(self.nominal_cols))
        self.feature_names_ = self.numeric_cols + self.binary_cols + ohe_names
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("BankMarketingPreprocessor belum di-fit.")

        work = df[self.raw_features].copy()

        # Numeric: pertahankan skala asli (integer/float)
        num_df = work[self.numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

        # Binary Label Encoding: no -> 0, yes -> 1
        bin_df = pd.DataFrame(index=work.index)
        for col in self.binary_cols:
            bin_df[col] = (
                work[col].astype(str).str.strip().str.lower() == "yes"
            ).astype(int)

        # One-Hot Encoding pada atribut nominal
        ohe_arr = self.encoder.transform(work[self.nominal_cols].astype(str))
        ohe_names = list(self.encoder.get_feature_names_out(self.nominal_cols))
        ohe_df = pd.DataFrame(ohe_arr, columns=ohe_names, index=work.index)

        return pd.concat([num_df, bin_df, ohe_df], axis=1)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def map_encoded_to_original_feature(self, encoded_col_name: str) -> str:
        """Memetakan nama kolom hasil One-Hot Encoding kembali ke nama atribut asli."""
        if encoded_col_name in self.numeric_cols or encoded_col_name in self.binary_cols:
            return encoded_col_name
        for nom in self.nominal_cols:
            prefix = f"{nom}_"
            if encoded_col_name.startswith(prefix):
                return nom
        return encoded_col_name


@dataclass
class PreparedDatasets:
    """Menampung data latih dan uji tersinkronisasi untuk Skenario 1 & Skenario 2."""

    train_raw: pd.DataFrame
    test_raw: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    prep_no_dur: BankMarketingPreprocessor
    prep_with_dur: BankMarketingPreprocessor
    X_train_no_dur: pd.DataFrame
    X_test_no_dur: pd.DataFrame
    X_train_with_dur: pd.DataFrame
    X_test_with_dur: pd.DataFrame
    feature_baselines: dict[str, Any]


def compute_feature_baselines(df_train: pd.DataFrame) -> dict[str, Any]:
    """Menghitung median (numerik) dan modus (kategorikal) data latih sebagai acuan XAI."""
    baselines: dict[str, Any] = {}
    for col in FEATURES_SCENARIO_2:
        if pd.api.types.is_numeric_dtype(df_train[col]):
            baselines[col] = {
                "type": "numeric",
                "median": float(df_train[col].median()),
                "mean": round(float(df_train[col].mean()), 2),
                "p25": float(df_train[col].quantile(0.25)),
                "p75": float(df_train[col].quantile(0.75)),
            }
        else:
            mode_val = str(df_train[col].mode().iloc[0])
            yes_rate_by_cat = (
                df_train.groupby(col)[TARGET_COL]
                .apply(lambda s: round(float((s == "yes").mean() * 100), 2))
                .to_dict()
            )
            baselines[col] = {
                "type": "categorical",
                "mode": mode_val,
                "yes_rate": yes_rate_by_cat,
            }
    return baselines


def prepare_scenarios(df: pd.DataFrame) -> PreparedDatasets:
    """Membagi data secara stratified 80:20 dan mentransformasi Skenario 1 & Skenario 2."""
    y_all = (df[TARGET_COL].astype(str).str.lower() == "yes").astype(int).to_numpy()

    idx_train, idx_test = train_test_split(
        df.index.to_numpy(),
        test_size=TEST_SIZE,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )

    train_raw = df.loc[idx_train].reset_index(drop=True)
    test_raw = df.loc[idx_test].reset_index(drop=True)
    y_train = (train_raw[TARGET_COL] == "yes").astype(int).to_numpy()
    y_test = (test_raw[TARGET_COL] == "yes").astype(int).to_numpy()

    prep_no_dur = BankMarketingPreprocessor(include_duration=False)
    X_train_no_dur = prep_no_dur.fit_transform(train_raw)
    X_test_no_dur = prep_no_dur.transform(test_raw)

    prep_with_dur = BankMarketingPreprocessor(include_duration=True)
    X_train_with_dur = prep_with_dur.fit_transform(train_raw)
    X_test_with_dur = prep_with_dur.transform(test_raw)

    baselines = compute_feature_baselines(train_raw)

    return PreparedDatasets(
        train_raw=train_raw,
        test_raw=test_raw,
        y_train=y_train,
        y_test=y_test,
        prep_no_dur=prep_no_dur,
        prep_with_dur=prep_with_dur,
        X_train_no_dur=X_train_no_dur,
        X_test_no_dur=X_test_no_dur,
        X_train_with_dur=X_train_with_dur,
        X_test_with_dur=X_test_with_dur,
        feature_baselines=baselines,
    )
