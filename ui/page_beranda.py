"""Tab 1: Beranda — CRISP-DM Tahap 1 (Business Understanding) & Ringkasan Proyek."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.config import RESEARCHER_NAME, RESEARCHER_NIM
from ui.styles import render_page_header


def render_beranda(results: dict[str, Any], eda: dict[str, Any]) -> None:
    """Merender halaman Beranda yang ringkas, jelas, dan langsung menjawab tujuan bisnis."""
    audit = eda["audit"]
    e1b = results["experiments"]["1B"]
    e2b = results["experiments"]["2B"]
    m1b = e1b["metrics"]
    m2b = e2b["metrics"]
    top3_1b = ", ".join(f"**{f['feature']}** ({f['importance_pct']}%)" for f in e1b["feature_importance"]["aggregated"][:3])

    render_page_header(
        badge_text="CRISP-DM TAHAP 1 · BUSINESS UNDERSTANDING",
        title="Prediksi Keputusan Nasabah Berlangganan Deposito Berjangka",
        subtitle=(
            f"Penelitian Data Mining oleh {RESEARCHER_NAME} ({RESEARCHER_NIM}) pada dataset UCI Bank Marketing "
            f"({audit['total_rows']:,} interaksi telemarketing). Membantu bank menyaring calon deposan potensial "
            "sebelum panggilan dilakukan."
        ),
    )

    # 4 KPI Utama dengan penjelasan gamblang
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        with st.container(border=True):
            st.metric("Total Data Nasabah", f"{audit['total_rows']:,}".replace(",", "."), "16 atribut + 1 target (y)")
    with k2:
        with st.container(border=True):
            st.metric("Proporsi Berlangganan (YES)", f"{audit['yes_pct']}%", f"{audit['yes_count']:,} dari {audit['total_rows']:,} data")
    with k3:
        with st.container(border=True):
            st.metric(
                "Recall Model Utama (1B)",
                f"{m1b['recall']:.1f}%",
                f"AUC {m1b['roc_auc']:.1f}% · Pra-kampanye",
            )
    with k4:
        with st.container(border=True):
            st.metric("Total Waktu Pelatihan", f"{results['modeling_total_sec']:.1f} dtk", "4 eksperimen (1A, 1B, 2A, 2B)")

    # Konten Inti: Masalah & Tujuan vs Perbandingan Dua Skenario
    col_l, col_r = st.columns([1.15, 1.0], gap="large")

    with col_l:
        with st.container(border=True):
            st.subheader("🎯 Latar Belakang & Rumusan Masalah")
            st.markdown(
                """
                Pemasaran deposito berjangka secara massal lewat telepon (*telemarketing*) memakan biaya tinggi dan sering
                mengganggu nasabah yang tidak berminat—terlebih karena hanya **11,7%** nasabah pada dataset historis yang
                akhirnya menyetujui penawaran (`y = yes`).

                Penelitian ini menjawab tiga pertanyaan utama:
                1. **Profil Nasabah:** Bagaimana perbedaan karakteristik nasabah yang berlangganan vs menolak deposito?
                2. **Faktor Pra-Kampanye:** Atribut apa yang paling menentukan keputusan nasabah *sebelum* panggilan telepon terjadi?
                3. **Perbandingan Algoritma:** Bagaimana kinerja **Decision Tree** (*white-box rules*) dan **Random Forest** (*ensemble*) pada data tidak seimbang?
                """
            )
            b1, b2 = st.columns(2, gap="small")
            with b1:
                if st.button("🎯 Buka Simulator Prediksi", type="primary", width="stretch", key="home_go_pred"):
                    st.session_state["active_tab"] = "prediksi"
                    st.rerun()
            with b2:
                if st.button("🗂️ Eksplorasi Dataset", type="secondary", width="stretch", key="home_go_data"):
                    st.session_state["active_tab"] = "dataset"
                    st.rerun()

    with col_r:
        with st.container(border=True):
            st.subheader("⚖️ Mengapa Atribut `duration` Dipisahkan?")
            st.info(
                "**Inti Metodologi Penelitian:** Atribut `duration` (durasi telepon) baru diketahui **setelah** panggilan selesai. "
                "Jika dimasukkan ke model utama, hasilnya tampak tinggi semu dan menutupi profil asli nasabah."
            )
            st.markdown(
                f"""
                - **Skenario 1 — Pra-Kampanye (Model Utama `1B`, Tanpa `duration`):**
                  Realistis dipakai untuk menyaring daftar telepon *sebelum* agen menghubungi nasabah.
                  Menangkap **{m1b['recall']:.1f}%** calon deposan dengan 3 faktor teratas: {top3_1b}.
                - **Skenario 2 — Pembanding (`2B`, Dengan `duration`):**
                  Hanya sebagai tolok ukur pasca-panggilan. Recall naik menjadi **{m2b['recall']:.1f}%**,
                  tetapi `duration` mendominasi **{e2b['feature_importance']['aggregated'][0]['importance_pct']:.1f}%** bobot keputusan.
                """
            )

    st.subheader("🗺️ Peta Alur 6 Fase CRISP-DM di Aplikasi Ini")

    phases = [
        ("1. Business Understanding", "Halaman ini: merumuskan efisiensi telemarketing, target Recall kelas YES, dan pemisahan bias duration.", "beranda", "Sedang Dibuka"),
        ("2. Data Understanding", "Audit 45.211 baris, rasio ketimpangan 11,7% vs 88,3%, sebaran usia, saldo, pekerjaan, dan riwayat kampanye.", "dataset", "Buka Tahap 2"),
        ("3. Data Preparation", "Mempertahankan label 'unknown', Binary & One-Hot Encoding, tanpa scaling numerik, serta Stratified Split 80:20.", "dataset", "Buka Tahap 3"),
        ("4. Modeling", "Melatih Decision Tree & Random Forest pada Skenario 1 (1A/1B) dan Skenario 2 (2A/2B) dengan class_weight='balanced'.", "model", "Buka Tahap 4"),
        ("5. Evaluation", "Evaluasi Confusion Matrix, Accuracy, Precision, Recall, F1, ROC-AUC, pergeseran Feature Importance & aturan IF-THEN.", "model", "Buka Tahap 5"),
        ("6. Deployment & XAI", "Simulator profil nasabah real-time, grafik kontribusi faktor (XAI), Batch CSV Lead Scoring, dan Asisten AI Studio.", "prediksi", "Coba Sekarang"),
    ]

    for row_start in [0, 3]:
        cols = st.columns(3, gap="medium")
        for col, (p_title, p_desc, target_tab, btn_txt) in zip(cols, phases[row_start : row_start + 3]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{p_title}**")
                    st.caption(p_desc)
                    if target_tab != "beranda":
                        if st.button(btn_txt, key=f"jump_{p_title}", width="stretch"):
                            st.session_state["active_tab"] = target_tab
                            st.rerun()
                    else:
                        st.caption("✓ Halaman aktif saat ini")
