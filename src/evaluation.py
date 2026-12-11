"""CRISP-DM Tahap 5: Evaluation — Metrik Multi-Kelas, Feature Importance, Rules & Local XAI."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import DecisionTreeClassifier, _tree, export_text

from src.config import FEATURE_LABELS_ID
from src.data_preparation import BankMarketingPreprocessor


def evaluate_classifier(
    model: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Menghitung metrik lengkap (CM, Accuracy, Precision, Recall, F1, Macro/Weighted F1, ROC-AUC)."""
    y_pred_test = model.predict(X_test)
    y_prob_test = model.predict_proba(X_test)[:, 1]
    y_pred_train = model.predict(X_train)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_test, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_prob_test)

    # Downsample kurva ROC ke <= 120 titik agar JSON ringan namun tetap halus
    if len(fpr) > 120:
        idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr_sampled = [round(float(fpr[i]), 4) for i in idx]
        tpr_sampled = [round(float(tpr[i]), 4) for i in idx]
    else:
        fpr_sampled = [round(float(v), 4) for v in fpr]
        tpr_sampled = [round(float(v), 4) for v in tpr]

    acc_test = float(accuracy_score(y_test, y_pred_test))
    acc_train = float(accuracy_score(y_train, y_pred_train))
    prec_yes = float(precision_score(y_test, y_pred_test, pos_label=1, zero_division=0))
    rec_yes = float(recall_score(y_test, y_pred_test, pos_label=1, zero_division=0))
    f1_yes = float(f1_score(y_test, y_pred_test, pos_label=1, zero_division=0))
    f1_train = float(f1_score(y_train, y_pred_train, pos_label=1, zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob_test))
    specificity = float(tn / max(tn + fp, 1))

    return {
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "accuracy": round(acc_test * 100, 2),
        "train_accuracy": round(acc_train * 100, 2),
        "precision": round(prec_yes * 100, 2),
        "recall": round(rec_yes * 100, 2),
        "specificity": round(specificity * 100, 2),
        "f1_score": round(f1_yes * 100, 2),
        "train_f1_score": round(f1_train * 100, 2),
        "f1_macro": round(f1_macro * 100, 2),
        "f1_weighted": round(f1_weighted * 100, 2),
        "roc_auc": round(roc_auc * 100, 2),
        "train_test_acc_gap": round(abs(acc_train - acc_test) * 100, 2),
        "train_test_f1_gap": round(abs(f1_train - f1_yes) * 100, 2),
        "roc_curve": {"fpr": fpr_sampled, "tpr": tpr_sampled},
    }


def compute_aggregated_feature_importance(
    model: Any,
    preprocessor: BankMarketingPreprocessor,
) -> dict[str, list[dict[str, Any]]]:
    """Menghitung Gini Importance tingkat one-hot dan agregasi per atribut asli."""
    importances = model.feature_importances_
    feature_names = preprocessor.feature_names_

    encoded_list = []
    agg_map: dict[str, float] = defaultdict(float)

    for col_name, imp in zip(feature_names, importances):
        imp_val = float(imp)
        orig = preprocessor.map_encoded_to_original_feature(col_name)
        agg_map[orig] += imp_val
        encoded_list.append(
            {
                "encoded_feature": col_name,
                "original_feature": orig,
                "importance_pct": round(imp_val * 100, 2),
            }
        )

    encoded_list.sort(key=lambda x: x["importance_pct"], reverse=True)

    aggregated_list = []
    for orig, imp_sum in agg_map.items():
        aggregated_list.append(
            {
                "feature": orig,
                "label": FEATURE_LABELS_ID.get(orig, orig),
                "importance_pct": round(imp_sum * 100, 2),
            }
        )
    aggregated_list.sort(key=lambda x: x["importance_pct"], reverse=True)

    return {
        "aggregated": aggregated_list,
        "encoded_top15": encoded_list[:15],
    }


def _format_condition(feature_name: str, threshold: float, is_left: bool) -> str:
    """Mengubah kondisi split pohon menjadi ungkapan bahasa bisnis yang mudah dibaca."""
    if "_" in feature_name and not feature_name.startswith("pdays"):
        # Kemungkinan fitur One-Hot (misal poutcome_success)
        parts = feature_name.split("_", 1)
        if parts[0] in {"job", "marital", "education", "contact", "month", "poutcome"}:
            attr, cat = parts[0], parts[1]
            if threshold <= 0.5:
                return f"{attr} != '{cat}'" if is_left else f"{attr} == '{cat}'"
    if feature_name in {"default", "housing", "loan"}:
        if threshold <= 0.5:
            return f"{feature_name} == 'no'" if is_left else f"{feature_name} == 'yes'"

    op = "<=" if is_left else ">"
    val_str = f"{int(round(threshold))}" if abs(threshold - round(threshold)) < 0.05 else f"{threshold:.1f}"
    return f"{feature_name} {op} {val_str}"


def extract_decision_rules(
    tree_model: DecisionTreeClassifier,
    feature_names: list[str],
    top_n: int = 12,
) -> dict[str, Any]:
    """Mengekstrak aturan IF-THEN terstruktur dari model Decision Tree."""
    tree_ = tree_model.tree_
    total_samples = int(tree_.n_node_samples[0])
    rules: list[dict[str, Any]] = []

    def _recurse(node_id: int, conditions: list[str]) -> None:
        if tree_.feature[node_id] != _tree.TREE_UNDEFINED:
            fname = feature_names[tree_.feature[node_id]]
            thresh = float(tree_.threshold[node_id])
            _recurse(tree_.children_left[node_id], conditions + [_format_condition(fname, thresh, True)])
            _recurse(tree_.children_right[node_id], conditions + [_format_condition(fname, thresh, False)])
        else:
            val = tree_.value[node_id][0]
            total_w = float(val.sum())
            prob_yes = float(val[1] / total_w) if total_w > 0 else 0.0
            pred_class = "yes" if prob_yes >= 0.5 else "no"
            n_samp = int(tree_.n_node_samples[node_id])
            rules.append(
                {
                    "conditions": conditions,
                    "rule_text": "JIKA " + " DAN ".join(conditions) + f" MAKA y = {pred_class.upper()}",
                    "prediction": pred_class,
                    "prob_yes_pct": round(prob_yes * 100, 1),
                    "samples": n_samp,
                    "coverage_pct": round(n_samp / max(total_samples, 1) * 100, 2),
                }
            )

    _recurse(0, [])

    # Pisahkan aturan positif (YES) berkeyakinan tinggi dan negatif (NO) dominan
    yes_rules = sorted(
        [r for r in rules if r["prediction"] == "yes"],
        key=lambda r: (r["prob_yes_pct"], r["samples"]),
        reverse=True,
    )
    no_rules = sorted(
        [r for r in rules if r["prediction"] == "no"],
        key=lambda r: (100 - r["prob_yes_pct"], r["samples"]),
        reverse=True,
    )

    text_repr = export_text(tree_model, feature_names=feature_names, max_depth=4)

    return {
        "total_leaves": len(rules),
        "top_yes_rules": yes_rules[:top_n],
        "top_no_rules": no_rules[:6],
        "tree_text_preview": text_repr,
    }


def _single_tree_path_contrib(tree_: Any, x_row: np.ndarray) -> np.ndarray:
    """Menghitung dekomposisi kontribusi probabilitas kelas positif sepanjang jalur pohon (metode Saabas)."""
    contrib = np.zeros(len(x_row), dtype=np.float64)
    node_id = 0
    val_curr = tree_.value[node_id][0]
    p_curr = float(val_curr[1] / val_curr.sum()) if val_curr.sum() > 0 else 0.0

    while tree_.feature[node_id] != _tree.TREE_UNDEFINED:
        feat_idx = int(tree_.feature[node_id])
        thresh = float(tree_.threshold[node_id])
        next_node = (
            int(tree_.children_left[node_id])
            if x_row[feat_idx] <= thresh
            else int(tree_.children_right[node_id])
        )
        val_next = tree_.value[next_node][0]
        p_next = float(val_next[1] / val_next.sum()) if val_next.sum() > 0 else p_curr
        contrib[feat_idx] += p_next - p_curr
        p_curr = p_next
        node_id = next_node

    return contrib


def explain_single_prediction(
    model: Any,
    preprocessor: BankMarketingPreprocessor,
    raw_profile: dict[str, Any],
    baselines: dict[str, Any],
    tree_1a_model: DecisionTreeClassifier | None = None,
    prep_1a: BankMarketingPreprocessor | None = None,
) -> dict[str, Any]:
    """Menghasilkan prediksi probabilitas + Local XAI (faktor pendorong/penahan) untuk 1 profil nasabah."""
    df_one = pd.DataFrame([raw_profile])
    X_enc = preprocessor.transform(df_one)
    x_arr = X_enc.iloc[0].to_numpy(dtype=np.float64)

    probs = model.predict_proba(X_enc)[0]
    prob_no = float(probs[0])
    prob_yes = float(probs[1])
    pred_label = "yes" if prob_yes >= 0.5 else "no"

    # Hitung kontribusi lokal jalur pohon
    if hasattr(model, "estimators_"):
        total_c = np.zeros(len(x_arr), dtype=np.float64)
        for est in model.estimators_:
            total_c += _single_tree_path_contrib(est.tree_, x_arr)
        total_c /= len(model.estimators_)
    else:
        total_c = _single_tree_path_contrib(model.tree_, x_arr)

    agg_contrib: dict[str, float] = defaultdict(float)
    for col_name, c_val in zip(preprocessor.feature_names_, total_c):
        orig = preprocessor.map_encoded_to_original_feature(col_name)
        agg_contrib[orig] += float(c_val)

    total_abs = sum(abs(v) for v in agg_contrib.values()) or 1.0
    factors = []
    for orig, signed_c in agg_contrib.items():
        base = baselines.get(orig, {})
        raw_val = raw_profile.get(orig)
        if base.get("type") == "numeric":
            med = base.get("median", 0)
            if raw_val > med * 1.15:
                cmp_txt = f"di atas median ({int(med)})"
            elif raw_val < med * 0.85:
                cmp_txt = f"di bawah median ({int(med)})"
            else:
                cmp_txt = f"sekitar median ({int(med)})"
        else:
            mode_val = base.get("mode", "-")
            rate = base.get("yes_rate", {}).get(str(raw_val), 11.7)
            cmp_txt = f"konversi historis {rate:.1f}% (modus: {mode_val})"

        factors.append(
            {
                "feature": orig,
                "label": FEATURE_LABELS_ID.get(orig, orig),
                "value": raw_val,
                "comparison": cmp_txt,
                "signed_contrib_pct": round(signed_c * 100, 2),
                "share_pct": round(abs(signed_c) / total_abs * 100, 1),
                "direction": "mendorong YES" if signed_c >= 0 else "menahan ke NO",
            }
        )

    factors.sort(key=lambda x: abs(x["signed_contrib_pct"]), reverse=True)

    # Ekstrak aturan pohon Decision Tree 1A yang cocok dengan profil nasabah ini
    matched_rule = None
    if tree_1a_model is not None and prep_1a is not None:
        X_1a = prep_1a.transform(df_one)
        x_1a_arr = X_1a.iloc[0].to_numpy(dtype=np.float64)
        t_ = tree_1a_model.tree_
        nid = 0
        conds = []
        while t_.feature[nid] != _tree.TREE_UNDEFINED:
            fidx = int(t_.feature[nid])
            thr = float(t_.threshold[nid])
            fname = prep_1a.feature_names_[fidx]
            go_left = x_1a_arr[fidx] <= thr
            conds.append(_format_condition(fname, thr, go_left))
            nid = int(t_.children_left[nid]) if go_left else int(t_.children_right[nid])
        leaf_val = t_.value[nid][0]
        leaf_prob = float(leaf_val[1] / leaf_val.sum()) if leaf_val.sum() > 0 else 0.0
        matched_rule = {
            "conditions": conds,
            "rule_text": "JIKA " + " DAN ".join(conds),
            "leaf_prob_yes_pct": round(leaf_prob * 100, 1),
            "leaf_samples": int(t_.n_node_samples[nid]),
        }

    return {
        "prediction": pred_label,
        "prob_yes": round(prob_yes * 100, 1),
        "prob_no": round(prob_no * 100, 1),
        "confidence": round(max(prob_yes, prob_no) * 100, 1),
        "priority_tier": (
            "Prioritas Utama (Tier A)"
            if prob_yes >= 0.65
            else ("Potensial Sedang (Tier B)" if prob_yes >= 0.45 else "Prioritas Rendah (Tier C)")
        ),
        "top_factors": factors[:6],
        "matched_rule_1a": matched_rule,
        "profile": raw_profile,
    }
