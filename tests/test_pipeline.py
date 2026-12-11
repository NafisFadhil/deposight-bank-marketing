"""Pengujian otomatis pipeline CRISP-DM, evaluasi model, Local XAI, dan AI Assistant."""

from __future__ import annotations

import json
from pathlib import Path

from src.ai_assistant import generate_grounded_local_response
from src.config import BUNDLE_PATH, EDA_CACHE_PATH, PRESET_PROFILES, RESULTS_PATH
from src.data_understanding import compute_data_audit, load_raw_dataset
from src.evaluation import explain_single_prediction
from src.pipeline import load_artifacts


def test_raw_dataset_audit_matches_proposal() -> None:
    df = load_raw_dataset()
    audit = compute_data_audit(df)
    assert audit["total_rows"] == 45211
    assert audit["total_cols"] == 17
    assert audit["yes_count"] == 5289
    assert audit["no_count"] == 39922
    assert audit["missing_nan_total"] == 0
    assert audit["full_duplicates"] == 0
    assert audit["pdays_prev_mismatch"] == 0


def test_artifacts_exist_and_meet_proposal_targets() -> None:
    assert Path(BUNDLE_PATH).exists()
    assert Path(RESULTS_PATH).exists()
    assert Path(EDA_CACHE_PATH).exists()

    results = json.loads(Path(RESULTS_PATH).read_text(encoding="utf-8"))
    assert results["split_info"]["train_rows"] == 36168
    assert results["split_info"]["test_rows"] == 9043

    exps = results["experiments"]
    assert set(exps.keys()) == {"1B", "1A", "2B", "2A"}

    # Target BAB 5.4: Recall kelas YES >= 60% pada model utama 1B tanpa duration & >= 80% dengan duration
    assert exps["1B"]["metrics"]["recall"] >= 60.0
    assert exps["1A"]["metrics"]["recall"] >= 50.0
    assert exps["2B"]["metrics"]["recall"] >= 80.0
    assert exps["2A"]["metrics"]["recall"] >= 80.0
    assert exps["1B"]["metrics"]["train_test_acc_gap"] < 5.0
    assert exps["1B"]["metrics"]["train_test_f1_gap"] < 5.0

    # Verifikasi dominasi duration pada Skenario 2B
    top_2b = exps["2B"]["feature_importance"]["aggregated"][0]["feature"]
    assert top_2b == "duration"
    # Verifikasi Scenario 1B tidak memuat duration sama sekali
    feats_1b = {f["feature"] for f in exps["1B"]["feature_importance"]["aggregated"]}
    assert "duration" not in feats_1b


def test_single_prediction_and_local_xai() -> None:
    bundle, results, eda = load_artifacts()

    prof_pot = {k: v for k, v in PRESET_PROFILES["potensial"].items() if k != "label"}
    exp_pot = explain_single_prediction(
        model=bundle["models"]["1B"],
        preprocessor=bundle["prep_no_dur"],
        raw_profile=prof_pot,
        baselines=bundle["baselines"],
        tree_1a_model=bundle["models"]["1A"],
        prep_1a=bundle["prep_no_dur"],
    )
    assert 0.0 <= exp_pot["prob_yes"] <= 100.0
    assert round(exp_pot["prob_yes"] + exp_pot["prob_no"], 1) in {99.9, 100.0, 100.1}
    assert len(exp_pot["top_factors"]) >= 5
    assert exp_pot["matched_rule_1a"] is not None

    prof_risk = {k: v for k, v in PRESET_PROFILES["berisiko"].items() if k != "label"}
    exp_risk = explain_single_prediction(
        model=bundle["models"]["1B"],
        preprocessor=bundle["prep_no_dur"],
        raw_profile=prof_risk,
        baselines=bundle["baselines"],
        tree_1a_model=bundle["models"]["1A"],
        prep_1a=bundle["prep_no_dur"],
    )
    assert exp_pot["prob_yes"] > exp_risk["prob_yes"]

    # Verifikasi AI Studio grounded responder
    reply = generate_grounded_local_response(
        "Mengapa prediksi terakhir seperti itu?",
        results,
        eda,
        last_prediction=exp_pot,
    )
    assert str(exp_pot["prob_yes"]) in reply
