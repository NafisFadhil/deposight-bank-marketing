"""Tab 3: Model — CRISP-DM Tahap 4 (Modeling) & Tahap 5 (Evaluation)."""

from __future__ import annotations

import io
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.tree import plot_tree

from src.pipeline import run_full_crisp_dm_pipeline
from ui.styles import render_page_header


def _render_tree_image(model: Any, feature_names: list[str], max_depth_viz: int = 3) -> bytes:
    """Merender diagram pohon keputusan ke gambar PNG resolusi tinggi."""
    fig, ax = plt.subplots(figsize=(20, 9), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["NO", "YES"],
        filled=True,
        rounded=True,
        proportion=True,
        max_depth=max_depth_viz,
        fontsize=8,
        impurity=False,
        ax=ax,
    )
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def render_model(bundle: dict[str, Any], results: dict[str, Any]) -> None:
    """Merender halaman Modeling & Evaluation dengan perbandingan Skenario 1 vs 2 yang gamblang."""
    exps = results["experiments"]
    split = results["split_info"]

    render_page_header(
        badge_text="CRISP-DM TAHAP 4–5 · MODELING & EVALUATION",
        title="Evaluasi Model & Pembuktian Pergeseran Faktor",
        subtitle=(
            "Membandingkan Decision Tree dan Random Forest pada dua skenario: Skenario 1 (Tanpa duration — realistis pra-kampanye) "
            "dan Skenario 2 (Dengan duration — pembanding pasca-panggilan)."
        ),
    )

    st.info(
        "**Panduan Membaca Hasil:** Model **1B (Random Forest Tanpa `duration`)** adalah model operasional utama karena seluruh fiturnya "
        "tersedia **sebelum** panggilan dilakukan. Model **2A & 2B** menyertakan durasi telepon sehingga skornya lebih tinggi, namun hanya berfungsi "
        "sebagai pembanding untuk membuktikan bagaimana `duration` menutupi faktor profil nasabah."
    )

    # 4 Kartu Model Arena menggunakan komponen native Streamlit yang bersih
    cols = st.columns(4, gap="medium")
    for col, code in zip(cols, ["1B", "1A", "2B", "2A"]):
        e = exps[code]
        m = e["metrics"]
        time_lbl = f"{e['train_time_sec']:.2f} dtk" if e["train_time_sec"] >= 0.1 else f"{e['train_time_sec']*1000:.0f} ms"
        with col:
            with st.container(border=True):
                if code == "1B":
                    st.success(f"**{code} · {e['algorithm']}** (UTAMA)")
                else:
                    st.markdown(f"**{code} · {e['algorithm']}**")
                st.caption(e["subtitle"])
                st.metric("Recall (Calon Deposan YES)", f"{m['recall']:.1f}%", f"F1-Score: {m['f1_score']:.1f}%")
                st.markdown(
                    f"- **Accuracy:** `{m['accuracy']:.1f}%`\n"
                    f"- **Precision (YES):** `{m['precision']:.1f}%`\n"
                    f"- **ROC-AUC:** `{m['roc_auc']:.1f}%`\n"
                    f"- **Gap Train–Test F1:** `{m['train_test_f1_gap']:.2f}%`\n"
                    f"- **Waktu Latih:** `{time_lbl}`"
                )

    # Baris info split & tombol latih ulang
    m_col, btn_col = st.columns([4.2, 1.3], vertical_alignment="center")
    with m_col:
        st.caption(
            f"Data Latih: **{split['train_rows']:,}** · Data Uji: **{split['test_rows']:,}** · "
            f"Seed `{split['random_state']}` · OOB Accuracy 1B: **{exps['1B'].get('oob_score', '-')}%** · "
            f"Terakhir dilatih: `{results['generated_at']}`"
        )
    with btn_col:
        if st.button("🔄 Latih Ulang Model", width="stretch", key="retrain_btn"):
            with st.spinner("Menjalankan ulang pelatihan 4 eksperimen (1A, 1B, 2A, 2B)..."):
                run_full_crisp_dm_pipeline(verbose=False)
                st.cache_resource.clear()
                st.cache_data.clear()
            st.success("Seluruh model berhasil dilatih ulang!")
            st.rerun()

    # Pembuktian Pergeseran Feature Importance: Side-by-Side (Skenario 1B vs Skenario 2B)
    with st.container(border=True):
        st.subheader("1. Pergeseran Faktor Penentu: Tanpa `duration` (1B) vs Dengan `duration` (2B)")
        st.caption(
            "Menjawab Rumusan Masalah 2: Ketika `duration` disertakan (kanan), ia menyedot bobot hingga 45%+ dan menutupi faktor profil. "
            "Saat dikeluarkan (kiri), faktor pra-kampanye sejati terlihat jelas."
        )
        fi_l, fi_r = st.columns(2, gap="medium")

        with fi_l:
            df_1b = pd.DataFrame(exps["1B"]["feature_importance"]["aggregated"][:10]).iloc[::-1]
            fig_1b = go.Figure(
                go.Bar(
                    x=df_1b["importance_pct"],
                    y=df_1b["feature"],
                    orientation="h",
                    marker_color="#1E40AF",
                    text=[f"{v:.1f}%" for v in df_1b["importance_pct"]],
                    textposition="outside",
                )
            )
            fig_1b.update_layout(
                title="Skenario 1B: Pra-Kampanye (Tanpa duration)",
                height=330,
                margin=dict(t=40, b=15, l=10, r=45),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(range=[0, max(df_1b["importance_pct"].max() * 1.25, 22)], showgrid=True, gridcolor="#E2E8F0", ticksuffix="%"),
            )
            st.plotly_chart(fig_1b, width="stretch", config={"displayModeBar": False})

        with fi_r:
            df_2b = pd.DataFrame(exps["2B"]["feature_importance"]["aggregated"][:10]).iloc[::-1]
            colors_2b = ["#DC2626" if f == "duration" else "#64748B" for f in df_2b["feature"]]
            fig_2b = go.Figure(
                go.Bar(
                    x=df_2b["importance_pct"],
                    y=df_2b["feature"],
                    orientation="h",
                    marker_color=colors_2b,
                    text=[f"{v:.1f}%" for v in df_2b["importance_pct"]],
                    textposition="outside",
                )
            )
            fig_2b.update_layout(
                title="Skenario 2B: Pembanding (Dengan duration — merah)",
                height=330,
                margin=dict(t=40, b=15, l=10, r=45),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(range=[0, max(df_2b["importance_pct"].max() * 1.25, 50)], showgrid=True, gridcolor="#E2E8F0", ticksuffix="%"),
            )
            st.plotly_chart(fig_2b, width="stretch", config={"displayModeBar": False})

    # Perbandingan Metrik & Kurva ROC + Confusion Matrix dengan Penjelasan Jelas
    c_left, c_right = st.columns([1.05, 0.95], gap="medium")

    with c_left:
        with st.container(border=True):
            st.subheader("2. Perbandingan Metrik Evaluasi (Data Uji)")
            st.caption("Membandingkan akurasi, sensitivitas menemukan kelas YES (Recall), F1-Score, dan ROC-AUC.")
            model_labels = ["1B · RF\n(Tanpa Dur)", "1A · DT\n(Tanpa Dur)", "2B · RF\n(+Dur)", "2A · DT\n(+Dur)"]
            codes_order = ["1B", "1A", "2B", "2A"]
            fig_cmp = go.Figure()
            for m_label, m_key, m_color in [
                ("Accuracy", "accuracy", "#0F172A"),
                ("Recall (YES)", "recall", "#0D9488"),
                ("F1-Score (YES)", "f1_score", "#1E40AF"),
                ("ROC-AUC", "roc_auc", "#0284C7"),
            ]:
                fig_cmp.add_trace(
                    go.Bar(
                        name=m_label,
                        x=model_labels,
                        y=[exps[c]["metrics"][m_key] for c in codes_order],
                        marker_color=m_color,
                        text=[f"{exps[c]['metrics'][m_key]:.1f}%" for c in codes_order],
                        textposition="auto",
                    )
                )
            fig_cmp.update_layout(
                barmode="group",
                height=330,
                margin=dict(t=15, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
                yaxis=dict(range=[0, 108], showgrid=True, gridcolor="#E2E8F0", ticksuffix="%"),
            )
            st.plotly_chart(fig_cmp, width="stretch", config={"displayModeBar": False})

    with c_right:
        with st.container(border=True):
            st.subheader("3. Kurva ROC Keempat Model")
            st.caption("Semakin mendekati pojok kiri atas (AUC mendekati 100%), semakin baik pemisahan kelas.")
            fig_roc = go.Figure()
            roc_styles = {
                "1B": ("#1E40AF", "solid"),
                "1A": ("#0284C7", "dash"),
                "2B": ("#0D9488", "solid"),
                "2A": ("#D97706", "dash"),
            }
            for code in ["1B", "1A", "2B", "2A"]:
                rc = exps[code]["metrics"]["roc_curve"]
                auc_val = exps[code]["metrics"]["roc_auc"]
                clr, dsh = roc_styles[code]
                fig_roc.add_trace(
                    go.Scatter(
                        x=rc["fpr"],
                        y=rc["tpr"],
                        mode="lines",
                        name=f"{code} (AUC {auc_val:.1f}%)",
                        line=dict(color=clr, width=2.8 if code == "1B" else 2, dash=dsh),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Tebakan Acak (50%)",
                    line=dict(color="#CBD5E1", width=1.5, dash="dot"),
                )
            )
            fig_roc.update_layout(
                height=330,
                margin=dict(t=15, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="False Positive Rate (Salah Prediksi YES)", showgrid=True, gridcolor="#E2E8F0"),
                yaxis=dict(title="True Positive Rate (Recall YES)", showgrid=True, gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_roc, width="stretch", config={"displayModeBar": False})

    # Confusion Matrix Interaktif + Interpretasi Praktis
    with st.container(border=True):
        cm_h, cm_s = st.columns([1.5, 1.0], vertical_alignment="center")
        with cm_h:
            st.subheader("4. Confusion Matrix & Arti Praktis bagi Bank")
            st.caption("Evaluasi detail jumlah prediksi benar dan salah pada 9.043 data uji.")
        with cm_s:
            cm_code = st.selectbox(
                "Pilih Model untuk Confusion Matrix",
                ["1B", "1A", "2B", "2A"],
                format_func=lambda c: f"{c} · {exps[c]['title']}",
                label_visibility="collapsed",
            )

        sel_m = exps[cm_code]["metrics"]
        cm = sel_m["confusion_matrix"]
        cm_l, cm_r = st.columns([1.05, 1.0], gap="medium", vertical_alignment="center")
        with cm_l:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                    x=["Prediksi Model: NO", "Prediksi Model: YES"],
                    y=["Kenyataan: NO", "Kenyataan: YES"],
                    text=[
                        [f"TN: {cm['tn']:,}<br>(Benar Tolak)", f"FP: {cm['fp']:,}<br>(Salah Tawar)"],
                        [f"FN: {cm['fn']:,}<br>(Terlewat)", f"TP: {cm['tp']:,}<br>(Tepat Sasaran)"],
                    ],
                    texttemplate="<b>%{text}</b>",
                    textfont={"size": 13},
                    colorscale=[[0, "#F8FAFC"], [0.4, "#93C5FD"], [1.0, "#1E40AF"]],
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                height=260,
                margin=dict(t=10, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False})

        with cm_r:
            st.markdown(
                f"""
                **Ringkasan Interpretasi Model `{cm_code}`:**
                - **True Positive (TP = {cm['tp']:,}):** Calon deposan aktual yang **berhasil ditemukan** model (`Recall = {sel_m['recall']}%`).
                - **False Negative (FN = {cm['fn']:,}):** Calon deposan aktual yang **terlewat** oleh model.
                - **True Negative (TN = {cm['tn']:,}):** Nasabah penolak yang **berhasil disaring** agar tidak ditelepon sia-sia (`Spesifisitas = {sel_m['specificity']}%`).
                - **False Positive (FP = {cm['fp']:,}):** Nasabah yang ditelepon karena diprediksi `YES`, namun ternyata menolak (`Precision = {sel_m['precision']}%`).
                """
            )

    # Ekstraksi Pengetahuan: Aturan Bisnis, Pohon & Grid Hyperparameter
    with st.container(border=True):
        st.subheader("5. Ekstraksi Pengetahuan: Aturan Bisnis (`IF-THEN`), Diagram Pohon & Cek Overfitting")
        tab_rules, tab_tree, tab_grid = st.tabs(
            [
                "📜 Aturan Bisnis IF-THEN (Model 1A)",
                "🌳 Diagram Pohon Keputusan",
                "🧪 Tabel Grid Hyperparameter & Cek Overfitting",
            ]
        )

        with tab_rules:
            rules_1a = exps["1A"]["decision_rules"]
            st.caption(
                f"Diekstraksi dari Decision Tree 1A (Pra-Kampanye, `max_depth={exps['1A']['best_params']['max_depth']}`, "
                f"total {rules_1a['total_leaves']} simpul daun). Aturan ini dapat langsung dipakai sebagai panduan skrip agen."
            )
            col_ry, col_rn = st.columns(2, gap="medium")
            with col_ry:
                st.markdown("**✅ Top-5 Aturan Segmen Potensial (`y = YES`)**")
                for idx, r in enumerate(rules_1a["top_yes_rules"][:5], start=1):
                    with st.container(border=True):
                        st.markdown(f"**Aturan Potensial #{idx}** — Keyakinan YES: **`{r['prob_yes_pct']}%`** (`{r['samples']:,}` sampel)")
                        st.code(r["rule_text"].replace(" DAN ", "\n  DAN ").replace(" MAKA ", "\nMAKA "), language="text")
            with col_rn:
                st.markdown("**⛔ Top-5 Aturan Segmen Penolakan (`y = NO`)**")
                for idx, r in enumerate(rules_1a["top_no_rules"][:5], start=1):
                    prob_no = round(100 - r["prob_yes_pct"], 1)
                    with st.container(border=True):
                        st.markdown(f"**Aturan Penolakan #{idx}** — Keyakinan NO: **`{prob_no}%`** (`{r['samples']:,}` sampel)")
                        st.code(r["rule_text"].replace(" DAN ", "\n  DAN ").replace(" MAKA ", "\nMAKA "), language="text")

        with tab_tree:
            t_col1, t_col2 = st.columns([1.2, 1.0])
            with t_col1:
                tree_choice = st.radio(
                    "Pilih Pohon Keputusan",
                    ["1A · Decision Tree (Tanpa duration)", "2A · Decision Tree (Dengan duration)"],
                    horizontal=True,
                )
            with t_col2:
                viz_depth = st.slider("Kedalaman visualisasi pohon", min_value=2, max_value=5, value=3)

            t_code = "1A" if tree_choice.startswith("1A") else "2A"
            prep_key = "prep_no_dur" if t_code == "1A" else "prep_with_dur"
            img_bytes = _render_tree_image(
                bundle["models"][t_code],
                bundle[prep_key].feature_names_,
                max_depth_viz=viz_depth,
            )
            st.image(img_bytes, width="stretch")
            with st.expander("Lihat teks struktur pohon"):
                st.code(exps[t_code]["decision_rules"]["tree_text_preview"], language="text")

        with tab_grid:
            grid_choice = st.selectbox(
                "Pilih Eksperimen",
                ["1B", "1A", "2B", "2A"],
                format_func=lambda c: f"{c} · {exps[c]['title']}",
                key="grid_sel",
            )
            st.markdown(f"**Parameter Terpilih ({grid_choice}):** `{exps[grid_choice]['best_params']}`")
            df_grid = pd.DataFrame(exps[grid_choice]["grid_results"])
            st.dataframe(df_grid, width="stretch", hide_index=True)
            st.caption(
                "Model terpilih menjaga selisih performa Train vs Test (Accuracy & F1-Score) di bawah 5% sehingga terbebas dari overfitting."
            )
