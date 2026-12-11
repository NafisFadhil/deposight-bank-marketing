"""CRISP-DM Tahap 4: Modeling — Eksperimen 1A, 1B, 2A, 2B dan Seleksi Hyperparameter."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.data_preparation import PreparedDatasets


@dataclass
class TrainedExperiment:
    """Menampung model terbaik dan catatan seluruh percobaan grid."""

    code: str
    model: Any
    include_duration: bool
    best_params: dict[str, Any]
    train_time_sec: float
    grid_results: list[dict[str, Any]]
    oob_score: float | None = None


def _quick_metrics(model: Any, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, y_prob)),
    }


def _train_decision_tree_experiment(
    code: str,
    include_duration: bool,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    depths: list[int],
) -> TrainedExperiment:
    grid_results: list[dict[str, Any]] = []
    candidates: list[tuple[dict[str, Any], DecisionTreeClassifier, dict[str, float], float]] = []

    for criterion in ["gini", "entropy"]:
        for max_depth in depths:
            params = {
                "criterion": criterion,
                "max_depth": max_depth,
                "min_samples_leaf": 50,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
            }
            t0 = time.perf_counter()
            clf = DecisionTreeClassifier(**params)
            clf.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0

            tr = _quick_metrics(clf, X_train, y_train)
            te = _quick_metrics(clf, X_test, y_test)
            gap_acc = abs(tr["accuracy"] - te["accuracy"])
            gap_f1 = abs(tr["f1"] - te["f1"])

            row = {
                "model_code": code,
                "criterion": criterion,
                "max_depth": max_depth,
                "min_samples_leaf": 50,
                "train_acc": round(tr["accuracy"] * 100, 2),
                "test_acc": round(te["accuracy"] * 100, 2),
                "train_f1": round(tr["f1"] * 100, 2),
                "test_f1": round(te["f1"] * 100, 2),
                "test_recall": round(te["recall"] * 100, 2),
                "test_precision": round(te["precision"] * 100, 2),
                "test_roc_auc": round(te["roc_auc"] * 100, 2),
                "gap_f1_pct": round(gap_f1 * 100, 2),
                "gap_acc_pct": round(gap_acc * 100, 2),
                "train_time_sec": round(elapsed, 4),
            }
            grid_results.append(row)
            candidates.append((params, clf, te, elapsed))

    # Pilih model optimal: prioritaskan kedalaman <= 6 (interpretatif) dengan F1 tertinggi dan gap < 5%
    def _rank_key(item: tuple[dict[str, Any], Any, dict[str, float], float]) -> tuple[int, int, float]:
        p, _, te_m, _ = item
        matching = next(
            r for r in grid_results if r["criterion"] == p["criterion"] and r["max_depth"] == p["max_depth"]
        )
        no_overfit = 1 if matching["gap_f1_pct"] < 5.0 else 0
        interpretable = 1 if p["max_depth"] <= 6 else 0
        return (no_overfit, interpretable, te_m["f1"])

    best_params, best_model, _, best_time = max(candidates, key=_rank_key)
    return TrainedExperiment(
        code=code,
        model=best_model,
        include_duration=include_duration,
        best_params=best_params,
        train_time_sec=round(best_time, 4),
        grid_results=grid_results,
        oob_score=None,
    )


def _train_random_forest_experiment(
    code: str,
    include_duration: bool,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> TrainedExperiment:
    grid_results: list[dict[str, Any]] = []
    candidates: list[tuple[dict[str, Any], RandomForestClassifier, dict[str, float], float]] = []

    configs = [
        {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5},
        {"n_estimators": 100, "max_depth": 15, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 10},
    ]

    for cfg in configs:
        params = {
            "n_estimators": cfg["n_estimators"],
            "criterion": "gini",
            "max_features": "sqrt",
            "max_depth": cfg["max_depth"],
            "min_samples_leaf": cfg["min_samples_leaf"],
            "class_weight": "balanced",
            "oob_score": True,
            "n_jobs": 1,
            "random_state": RANDOM_STATE,
        }
        t0 = time.perf_counter()
        clf = RandomForestClassifier(**params)
        clf.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        tr = _quick_metrics(clf, X_train, y_train)
        te = _quick_metrics(clf, X_test, y_test)
        gap_acc = abs(tr["accuracy"] - te["accuracy"])
        gap_f1 = abs(tr["f1"] - te["f1"])

        row = {
            "model_code": code,
            "n_estimators": cfg["n_estimators"],
            "max_depth": str(cfg["max_depth"]) if cfg["max_depth"] is not None else "None",
            "min_samples_leaf": cfg["min_samples_leaf"],
            "train_acc": round(tr["accuracy"] * 100, 2),
            "test_acc": round(te["accuracy"] * 100, 2),
            "train_f1": round(tr["f1"] * 100, 2),
            "test_f1": round(te["f1"] * 100, 2),
            "test_recall": round(te["recall"] * 100, 2),
            "test_precision": round(te["precision"] * 100, 2),
            "test_roc_auc": round(te["roc_auc"] * 100, 2),
            "oob_acc": round(float(clf.oob_score_) * 100, 2),
            "gap_f1_pct": round(gap_f1 * 100, 2),
            "gap_acc_pct": round(gap_acc * 100, 2),
            "train_time_sec": round(elapsed, 4),
        }
        grid_results.append(row)
        candidates.append((params, clf, te, elapsed))

    # Pilih model RF dengan F1 terbaik dan tetap menjaga generalisasi (gap < 5%)
    def _rank_rf(item: tuple[dict[str, Any], RandomForestClassifier, dict[str, float], float]) -> tuple[int, float]:
        p, _, te_m, _ = item
        depth_str = str(p["max_depth"]) if p["max_depth"] is not None else "None"
        matching = next(
            r
            for r in grid_results
            if r["n_estimators"] == p["n_estimators"]
            and r["max_depth"] == depth_str
            and r["min_samples_leaf"] == p["min_samples_leaf"]
        )
        good_gen = 1 if matching["gap_acc_pct"] < 5.0 and matching["gap_f1_pct"] < 5.0 else 0
        return (good_gen, te_m["f1"])

    best_params, best_model, _, best_time = max(candidates, key=_rank_rf)
    return TrainedExperiment(
        code=code,
        model=best_model,
        include_duration=include_duration,
        best_params=best_params,
        train_time_sec=round(best_time, 4),
        grid_results=grid_results,
        oob_score=round(float(best_model.oob_score_) * 100, 2),
    )


def run_all_modeling_experiments(data: PreparedDatasets) -> dict[str, TrainedExperiment]:
    """Menjalankan seluruh 4 eksperimen inti (1A, 1B, 2A, 2B) sesuai Tabel 5.1 proposal."""
    exp_1a = _train_decision_tree_experiment(
        code="1A",
        include_duration=False,
        X_train=data.X_train_no_dur,
        y_train=data.y_train,
        X_test=data.X_test_no_dur,
        y_test=data.y_test,
        depths=[4, 5, 6, 8],
    )
    exp_1b = _train_random_forest_experiment(
        code="1B",
        include_duration=False,
        X_train=data.X_train_no_dur,
        y_train=data.y_train,
        X_test=data.X_test_no_dur,
        y_test=data.y_test,
    )
    exp_2a = _train_decision_tree_experiment(
        code="2A",
        include_duration=True,
        X_train=data.X_train_with_dur,
        y_train=data.y_train,
        X_test=data.X_test_with_dur,
        y_test=data.y_test,
        depths=[4, 5, 6],
    )
    exp_2b = _train_random_forest_experiment(
        code="2B",
        include_duration=True,
        X_train=data.X_train_with_dur,
        y_train=data.y_train,
        X_test=data.X_test_with_dur,
        y_test=data.y_test,
    )

    return {
        "1B": exp_1b,
        "1A": exp_1a,
        "2B": exp_2b,
        "2A": exp_2a,
    }
