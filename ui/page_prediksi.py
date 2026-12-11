"""Tab 4: Prediksi — CRISP-DM Tahap 6 (Deployment, Simulator Real-Time & Batch Lead Scoring)."""

from __future__ import annotations

import random
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CATEGORY_OPTIONS, FEATURES_SCENARIO_1, PRESET_PROFILES
from src.evaluation import explain_single_prediction
from ui.styles import render_page_header


def _init_profile_state() -> None:
    """Menginisialisasi nilai input profil nasabah pada session_state jika belum ada."""
    if "pred_profile_initialized" not in st.session_state:
        default_prof = PRESET_PROFILES["potensial"]
        for k, v in default_prof.items():
            if k != "label":
                st.session_state[f"inp_{k}"] = v
        st.session_state["pred_profile_initialized"] = True


def _apply_profile_to_state(profile: dict[str, Any]) -> None:
    """Menerapkan kamus profil nasabah ke widget input di session_state."""
    for k in [
        "age",
        "job",
        "marital",
        "education",
        "default",
        "balance",
        "housing",
        "loan",
        "contact",
        "day",
        "month",
        "duration",
        "campaign",
        "pdays",
        "previous",
        "poutcome",
    ]:
        if k in profile:
            val = profile[k]
            if k in {"age", "balance", "day", "duration", "campaign", "pdays", "previous"}:
                val = int(val)
            st.session_state[f"inp_{k}"] = val


def _render_propensity_bullet(prob_yes: float) -> go.Figure:
    """Bullet gauge horizontal yang bersih tanpa tabrakan angka maupun garis tick liar."""
    color = "#0D9488" if prob_yes >= 65 else ("#D97706" if prob_yes >= 45 else "#DC2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_yes,
            number={"suffix": "%", "font": {"size": 26, "color": color}},
            gauge={
                "shape": "bullet",
                "axis": {"range": [0, 100], "tickvals": [0, 45, 65, 100], "ticktext": ["0%", "45%", "65%", "100%"]},
                "bar": {"color": color, "thickness": 0.45},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 45], "color": "#FEE2E2"},
                    {"range": [45, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#CCFBF1"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 2}, "thickness": 0.8, "value": 50},
            },
        )
    )
    fig.update_layout(height=95, margin=dict(t=12, b=24, l=10, r=15), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _render_xai_chart(factors: list[dict[str, Any]]) -> go.Figure:
    """Grafik batang horizontal (Plotly) menampilkan faktor pendorong (+) vs penahan (-)."""
    top = list(reversed(factors[:6]))
    labels = [f"{f['feature']} = {f['value']}" for f in top]
    vals = [f["signed_contrib_pct"] for f in top]
    colors = ["#0D9488" if v >= 0 else "#DC2626" for v in vals]
    texts = [f"{v:+.1f}%" for v in vals]
    hover = [
        f"<b>{f['label']}</b><br>Nilai: {f['value']} ({f['comparison']})<br>Kontribusi: {f['signed_contrib_pct']:+.2f}% ({f['direction']})<extra></extra>"
        for f in top
    ]

    max_abs = max((abs(v) for v in vals), default=10.0)
    pad = max(max_abs * 1.35, 10.0)

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="outside",
            hovertemplate=hover,
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#475569")
    fig.update_layout(
        height=255,
        margin=dict(t=10, b=10, l=10, r=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[-pad, pad],
            showgrid=True,
            gridcolor="#E2E8F0",
            title="Kontribusi ke Peluang YES (%)",
            ticksuffix="%",
        ),
    )
    return fig


def render_prediksi(bundle: dict[str, Any], results: dict[str, Any]) -> None:
    """Merender halaman Deployment: Simulator Profil Nasabah + Batch CSV Lead Scoring."""
    _init_profile_state()

    render_page_header(
        badge_text="CRISP-DM TAHAP 6 · DEPLOYMENT & LEAD SCORING",
        title="Simulasi Prediksi & Penentuan Prioritas Nasabah",
        subtitle=(
            "Uji profil calon nasabah secara real-time menggunakan model pra-kampanye (1B) atau jalankan penilaian massal (CSV) "
            "untuk menyusun daftar prioritas panggilan agen telemarketing."
        ),
    )

    mode_single, mode_batch = st.tabs(["🎯 Simulasi Nasabah Tunggal", "📋 Batch Lead Scoring (Unggah CSV)"])

    with mode_single:
        # Baris Preset Cepat + Pemilih Model
        p_col, m_col = st.columns([2.2, 1.4], vertical_alignment="center")
        with p_col:
            b1, b2, b3, b4 = st.columns(4, gap="small")
            with b1:
                if st.button("🛡️ Profil Potensial", width="stretch", key="pre_pot"):
                    _apply_profile_to_state(PRESET_PROFILES["potensial"])
                    st.rerun()
            with b2:
                if st.button("⚠️ Risiko Menolak", width="stretch", key="pre_risk"):
                    _apply_profile_to_state(PRESET_PROFILES["berisiko"])
                    st.rerun()
            with b3:
                if st.button("📋 Profil Rata-Rata", width="stretch", key="pre_mid"):
                    _apply_profile_to_state(PRESET_PROFILES["tengah"])
                    st.rerun()
            with b4:
                if st.button("🎲 Acak (Data Uji)", width="stretch", key="pre_rand"):
                    sample = random.choice(results["test_samples"])
                    _apply_profile_to_state(sample)
                    st.rerun()

        with m_col:
            model_choice = st.selectbox(
                "Model Prediksi Aktif",
                ["1B", "1A", "2B", "2A"],
                format_func=lambda c: f"{c} · {results['experiments'][c]['title']}",
                label_visibility="collapsed",
            )

        include_dur = model_choice in {"2A", "2B"}

        left_col, right_col = st.columns([1.0, 1.08], gap="large")

        with left_col:
            with st.container(border=True):
                st.subheader("1. Demografi Nasabah")
                st.slider("Usia Nasabah (`age`, Tahun)", 18, 95, key="inp_age")
                d1, d2 = st.columns(2)
                with d1:
                    st.selectbox("Jenis Pekerjaan (`job`)", CATEGORY_OPTIONS["job"], key="inp_job")
                    st.selectbox("Status Pernikahan (`marital`)", CATEGORY_OPTIONS["marital"], key="inp_marital")
                with d2:
                    st.selectbox("Pendidikan (`education`)", CATEGORY_OPTIONS["education"], key="inp_education")

            with st.container(border=True):
                st.subheader("2. Kondisi Keuangan")
                st.slider(
                    "Rata-rata Saldo Tahunan (`balance`, €)",
                    -4000,
                    30000,
                    step=50,
                    key="inp_balance",
                    help="Saldo rata-rata tahunan dalam Euro. Nilai negatif berarti overdraft (saldo minus).",
                )
                f1, f2, f3 = st.columns(3)
                with f1:
                    st.selectbox("KPR (`housing`)", CATEGORY_OPTIONS["housing"], key="inp_housing")
                with f2:
                    st.selectbox("Pinjaman (`loan`)", CATEGORY_OPTIONS["loan"], key="inp_loan")
                with f3:
                    st.selectbox("Kredit Macet (`default`)", CATEGORY_OPTIONS["default"], key="inp_default")

            with st.container(border=True):
                st.subheader("3. Kontak & Riwayat Kampanye")
                k1, k2, k3 = st.columns(3)
                with k1:
                    st.selectbox("Saluran (`contact`)", CATEGORY_OPTIONS["contact"], key="inp_contact")
                with k2:
                    st.selectbox("Bulan (`month`)", CATEGORY_OPTIONS["month"], key="inp_month")
                with k3:
                    st.selectbox("Hasil Lalu (`poutcome`)", CATEGORY_OPTIONS["poutcome"], key="inp_poutcome")

                s1, s2 = st.columns(2)
                with s1:
                    st.slider("Tanggal Kontak (`day`)", 1, 31, key="inp_day")
                    st.slider("Frekuensi Kampanye Ini (`campaign`)", 1, 20, key="inp_campaign")
                with s2:
                    st.slider(
                        "Jeda Hari Lalu (`pdays`)",
                        -1,
                        500,
                        key="inp_pdays",
                        help="Nilai -1 berarti nasabah belum pernah dihubungi pada kampanye sebelumnya.",
                    )
                    st.slider("Kontak Sebelumnya (`previous`)", 0, 20, key="inp_previous")

                if include_dur:
                    st.slider(
                        "Durasi Panggilan (`duration`, detik — Khusus Skenario 2)",
                        0,
                        1500,
                        step=5,
                        key="inp_duration",
                    )

        current_profile = {
            "age": st.session_state["inp_age"],
            "job": st.session_state["inp_job"],
            "marital": st.session_state["inp_marital"],
            "education": st.session_state["inp_education"],
            "default": st.session_state["inp_default"],
            "balance": st.session_state["inp_balance"],
            "housing": st.session_state["inp_housing"],
            "loan": st.session_state["inp_loan"],
            "contact": st.session_state["inp_contact"],
            "day": st.session_state["inp_day"],
            "month": st.session_state["inp_month"],
            "duration": st.session_state.get("inp_duration", 180),
            "campaign": st.session_state["inp_campaign"],
            "pdays": st.session_state["inp_pdays"],
            "previous": st.session_state["inp_previous"],
            "poutcome": st.session_state["inp_poutcome"],
        }

        prep_active = bundle["prep_with_dur"] if include_dur else bundle["prep_no_dur"]
        explanation = explain_single_prediction(
            model=bundle["models"][model_choice],
            preprocessor=prep_active,
            raw_profile=current_profile,
            baselines=bundle["baselines"],
            tree_1a_model=bundle["models"]["1A"],
            prep_1a=bundle["prep_no_dur"],
        )
        st.session_state["last_prediction"] = explanation

        with right_col:
            is_yes = explanation["prediction"] == "yes"
            with st.container(border=True):
                st.subheader(f"Hasil Prediksi (Model {model_choice})")
                if is_yes:
                    st.success(
                        f"### ✅ BERLANGGANAN (YES)\n"
                        f"Peluang berlangganan: **{explanation['prob_yes']:.1f}%** · **{explanation['priority_tier']}**"
                    )
                else:
                    st.error(
                        f"### ⛔ TIDAK BERLANGGANAN (NO)\n"
                        f"Peluang berlangganan: **{explanation['prob_yes']:.1f}%** (Menolak **{explanation['prob_no']:.1f}%**) · "
                        f"**{explanation['priority_tier']}**"
                    )

                p_a, p_b = st.columns(2)
                p_a.metric("Probabilitas YES", f"{explanation['prob_yes']:.1f}%")
                p_b.metric("Probabilitas NO", f"{explanation['prob_no']:.1f}%")

                st.markdown("**Skor Peluang Deposito vs Ambang Batas Prioritas**")
                st.plotly_chart(_render_propensity_bullet(explanation["prob_yes"]), width="stretch", config={"displayModeBar": False})
                st.caption("Zona Merah (<45%): Rendah · Zona Kuning (45–64%): Sedang · Zona Hijau (≥65%): Prioritas Utama · Garis hitam (50%): Batas prediksi YES/NO")

                if explanation["prob_yes"] >= 65:
                    st.info("**Rekomendasi Tindakan:** Masukkan ke daftar panggilan prioritas utama (Tier A) dan tawarkan program deposito unggulan.")
                elif explanation["prob_yes"] >= 45:
                    st.warning("**Rekomendasi Tindakan:** Potensi sedang (Tier B) — hubungi jika kuota agen tersedia dan tonjolkan fleksibilitas tenor.")
                else:
                    st.caption("**Rekomendasi Tindakan:** Prioritas rendah (Tier C) — tunda panggilan agar biaya operasional telemarketing lebih hemat.")

            # Local XAI Full-Width pada kolom kanan agar label rapi dan tidak terpotong
            with st.container(border=True):
                st.subheader("Faktor Pendorong vs Penahan (Local XAI)")
                st.caption("Batang hijau (+) menaikkan peluang berlangganan; batang merah (-) menurunkan peluang.")
                st.plotly_chart(_render_xai_chart(explanation["top_factors"]), width="stretch", config={"displayModeBar": False})

            # Jejak Aturan Pohon Keputusan 1A (format multi-baris rapi)
            rule = explanation.get("matched_rule_1a")
            if rule:
                with st.container(border=True):
                    r_h1, r_h2 = st.columns([1.6, 1.0], vertical_alignment="center")
                    with r_h1:
                        st.markdown("**Jejak Aturan Pohon Keputusan (Model 1A)**")
                    with r_h2:
                        st.caption(f"Probabilitas Leaf YES: **{rule['leaf_prob_yes_pct']}%** (`{rule['leaf_samples']:,}` sampel)")
                    formatted_rule = rule["rule_text"].replace(" DAN ", "\n  DAN ").replace(" MAKA ", "\nMAKA ")
                    st.code(formatted_rule, language="text")

    with mode_batch:
        with st.container(border=True):
            st.subheader("Penyaringan Daftar Panggilan Prioritas (`Lead Scoring · Model 1B`)")
            st.caption(
                "Unggah berkas CSV berisi 15 atribut pra-kampanye nasabah (pemisah `,` atau `;`), atau uji langsung "
                "menggunakan 100 sampel data uji UCI Bank Marketing."
            )
            b_l, b_r = st.columns([1.4, 1.0], vertical_alignment="center")
            with b_l:
                uploaded_csv = st.file_uploader("Unggah CSV Calon Nasabah", type=["csv"])
            with b_r:
                use_sample = st.button("⚡ Gunakan 100 Sampel Data Uji", type="primary", width="stretch")

            batch_df = None
            if uploaded_csv is not None:
                raw_bytes = uploaded_csv.getvalue().decode("utf-8", errors="ignore")
                sep = ";" if raw_bytes.splitlines()[0].count(";") > raw_bytes.splitlines()[0].count(",") else ","
                uploaded_csv.seek(0)
                batch_df = pd.read_csv(uploaded_csv, sep=sep)
            elif use_sample or "batch_sample_df" in st.session_state:
                if use_sample:
                    st.session_state["batch_sample_df"] = pd.DataFrame(results["test_samples"])
                batch_df = st.session_state.get("batch_sample_df")

            if batch_df is not None:
                missing_cols = [c for c in FEATURES_SCENARIO_1 if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Kolom wajib berikut tidak ditemukan di CSV: {missing_cols}")
                else:
                    X_batch = bundle["prep_no_dur"].transform(batch_df)
                    probs = bundle["models"]["1B"].predict_proba(X_batch)[:, 1]
                    out_df = batch_df[FEATURES_SCENARIO_1].copy()
                    out_df["probabilitas_yes_pct"] = (probs * 100).round(2)
                    out_df["prediksi_1B"] = ["YES" if p >= 0.5 else "NO" for p in probs]
                    out_df["prioritas_panggilan"] = [
                        "Tier A (Prioritas Utama)" if p >= 0.65 else ("Tier B (Potensial)" if p >= 0.45 else "Tier C (Rendah)")
                        for p in probs
                    ]
                    out_df = out_df.sort_values("probabilitas_yes_pct", ascending=False).reset_index(drop=True)

                    tier_a_cnt = int((out_df["prioritas_panggilan"] == "Tier A (Prioritas Utama)").sum())
                    pred_yes_cnt = int((out_df["prediksi_1B"] == "YES").sum())
                    st.success(
                        f"Penilaian selesai untuk **{len(out_df):,} nasabah**: **{pred_yes_cnt} diprediksi YES**, "
                        f"dengan **{tier_a_cnt} nasabah Tier A (Prioritas Utama)**."
                    )
                    st.dataframe(out_df.head(100), width="stretch", hide_index=True)
                    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Unduh Daftar Prioritas Panggilan (.csv)",
                        data=csv_bytes,
                        file_name="deposight_lead_scoring_1B.csv",
                        mime="text/csv",
                    )
