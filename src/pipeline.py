"""Orkestrator CRISP-DM penuh & manajemen cache artefak DepoSight."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

import joblib
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    BUNDLE_PATH,
    DATASET_PATH,
    EDA_CACHE_PATH,
    EXPERIMENT_META,
    RANDOM_STATE,
    RESULTS_PATH,
)
from src.data_preparation import prepare_scenarios
from src.data_understanding import compute_eda_summary, load_raw_dataset
from src.evaluation import (
    compute_aggregated_feature_importance,
    evaluate_classifier,
    extract_decision_rules,
)
from src.modeling import run_all_modeling_experiments


def run_full_crisp_dm_pipeline(verbose: bool = True) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Menjalankan seluruh fase CRISP-DM 1–5 dan menyimpan artefak terkompresi."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if verbose:
        print("[1/5] Memuat dataset UCI Bank Marketing...")
    df_raw = load_raw_dataset(DATASET_PATH)

    if verbose:
        print("[2/5] Menjalankan Data Understanding (Audit & EDA)...")
    eda_summary = compute_eda_summary(df_raw)

    if verbose:
        print("[3/5] Menjalankan Data Preparation (Encoding & Stratified Split 80:20)...")
    prepared = prepare_scenarios(df_raw)

    if verbose:
        print("[4/5] Melatih 4 eksperimen model (1A, 1B, 2A, 2B)...")
    trained_exps = run_all_modeling_experiments(prepared)

    if verbose:
        print("[5/5] Mengevaluasi model, Feature Importance, dan Decision Rules...")
    experiments_results: dict[str, Any] = {}
    models_dict: dict[str, Any] = {}
    total_train_sec = 0.0

    for code in ["1B", "1A", "2B", "2A"]:
        exp = trained_exps[code]
        models_dict[code] = exp.model
        total_train_sec += exp.train_time_sec

        if exp.include_duration:
            X_tr, X_te = prepared.X_train_with_dur, prepared.X_test_with_dur
            prep = prepared.prep_with_dur
        else:
            X_tr, X_te = prepared.X_train_no_dur, prepared.X_test_no_dur
            prep = prepared.prep_no_dur

        metrics = evaluate_classifier(exp.model, X_tr, prepared.y_train, X_te, prepared.y_test)
        fi = compute_aggregated_feature_importance(exp.model, prep)

        rules_data = None
        if code in {"1A", "2A"}:
            rules_data = extract_decision_rules(exp.model, prep.feature_names_)

        meta = EXPERIMENT_META[code]
        # Sanitasi best_params agar aman diserialisasi JSON
        clean_params = {
            k: (str(v) if v is None else v) for k, v in exp.best_params.items() if k != "n_jobs"
        }

        experiments_results[code] = {
            **meta,
            "best_params": clean_params,
            "train_time_sec": exp.train_time_sec,
            "oob_score": exp.oob_score,
            "metrics": metrics,
            "feature_importance": fi,
            "decision_rules": rules_data,
            "grid_results": exp.grid_results,
        }

    # Simpan 100 sampel acak data uji untuk fitur Preset Acak & Uji Batch CSV di UI
    test_sample_df = prepared.test_raw.sample(n=min(100, len(prepared.test_raw)), random_state=RANDOM_STATE)
    sample_records = test_sample_df.to_dict(orient="records")

    results_payload: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pipeline_total_sec": round(time.perf_counter() - t_start, 2),
        "modeling_total_sec": round(total_train_sec, 2),
        "split_info": {
            "train_rows": int(len(prepared.train_raw)),
            "test_rows": int(len(prepared.test_raw)),
            "train_yes": int(prepared.y_train.sum()),
            "test_yes": int(prepared.y_test.sum()),
            "n_features_scenario_1": int(prepared.X_train_no_dur.shape[1]),
            "n_features_scenario_2": int(prepared.X_train_with_dur.shape[1]),
            "random_state": RANDOM_STATE,
        },
        "experiments": experiments_results,
        "test_samples": sample_records,
    }

    bundle_payload = {
        "models": models_dict,
        "prep_no_dur": prepared.prep_no_dur,
        "prep_with_dur": prepared.prep_with_dur,
        "baselines": prepared.feature_baselines,
    }

    joblib.dump(bundle_payload, BUNDLE_PATH, compress=3)
    RESULTS_PATH.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    EDA_CACHE_PATH.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

    if verbose:
        print(f"Selesai dalam {results_payload['pipeline_total_sec']} dtk! Artefak disimpan ke {ARTIFACTS_DIR}")

    return bundle_payload, results_payload, eda_summary


def load_artifacts(force_retrain: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Memuat artefak dari disk, atau menjalankan pipeline otomatis bila belum tersedia."""
    if (
        force_retrain
        or not BUNDLE_PATH.exists()
        or not RESULTS_PATH.exists()
        or not EDA_CACHE_PATH.exists()
    ):
        return run_full_crisp_dm_pipeline(verbose=False)

    bundle = joblib.load(BUNDLE_PATH)
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    eda = json.loads(EDA_CACHE_PATH.read_text(encoding="utf-8"))
    return bundle, results, eda
