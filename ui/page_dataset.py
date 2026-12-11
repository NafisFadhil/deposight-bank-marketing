"""Tab 2: Dataset — CRISP-DM Tahap 2 (Data Understanding) & Tahap 3 (Data Preparation)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import FEATURE_LABELS_ID
from src.data_understanding import load_raw_dataset
from ui.styles import render_page_header


@st.cache_data(show_spinner=False)
def _get_raw_df() -> pd.DataFrame:
    return load_raw_dataset()


def render_dataset(results: dict[str, Any], eda: dict[str, Any]) -> None:
    """Merender halaman Eksplorasi Data & Audit Kualitas dengan penjelasan yang jelas."""
    audit = eda["audit"]
    crosstabs = eda["crosstabs"]
    split = results["split_info"]

    render_page_header(
        badge_text="CRISP-DM TAHAP 2–3 · DATA UNDERSTANDING & PREPARATION",
        title=f"Eksplorasi & Persiapan Dataset ({audit['total_rows']:,} Nasabah)".replace(",", "."),
        subtitle=(
            "Memahami karakteristik nasabah pada UCI Bank Marketing (bank-full.csv), mengaudit keutuhan data, "
            "dan menyiapkan fitur yang siap diolah oleh algoritma Decision Tree dan Random Forest."
        ),
    )

    # 4 Kartu KPI
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        with st.container(border=True):
            st.metric("Total Interaksi", f"{audit['total_rows']:,}".replace(",", "."), f"{audit['total_cols']} kolom atribut")
    with c2:
        with st.container(border=True):
            st.metric("Berlangganan (y = YES)", f"{audit['yes_count']:,}".replace(",", "."), f"{audit['yes_pct']}% dari total data")
    with c3:
        with st.container(border=True):
            st.metric("Tidak Berlangganan (y = NO)", f"{audit['no_count']:,}".replace(",", "."), f"{audit['no_pct']}% dari total data")
    with c4:
        with st.container(border=True):
            st.metric("Rasio Ketimpangan Kelas", f"1 : {audit['imbalance_ratio']}", "Ditangani dgn class_weight='balanced'")

    # Baris Grafik 1: Donut Ketimpangan Kelas + Konversi per Dimensi
    g1, g2 = st.columns([0.9, 1.3], gap="medium")

    with g1:
        with st.container(border=True):
            st.subheader("1. Komposisi Kelas Target (`y`)")
            st.caption("Distribusi nasabah yang setuju vs menolak deposito berjangka.")
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Menolak (No)", "Berlangganan (Yes)"],
                        values=[audit["no_count"], audit["yes_count"]],
                        hole=0.60,
                        marker=dict(colors=["#DC2626", "#0D9488"], line=dict(color="#FFFFFF", width=3)),
                        textinfo="percent",
                        textposition="inside",
                        insidetextfont=dict(color="#FFFFFF", size=13),
                        hovertemplate="%{label}: <b>%{value:,}</b> nasabah (%{percent})<extra></extra>",
                    )
                ]
            )
            fig_donut.update_layout(
                height=300,
                margin=dict(t=15, b=42, l=15, r=15),
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=True,
                legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5),
                annotations=[
                    dict(
                        text=f"<b>{audit['yes_pct']}%</b><br><span style='font-size:12px;color:#475569'>Kelas YES</span>",
                        x=0.5,
                        y=0.5,
                        font_size=18,
                        showarrow=False,
                    )
                ],
            )
            st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})
            st.info(
                "Karena kelas `yes` hanya 11,7%, akurasi saja dapat menipu (menebak `no` semua sudah memberi akurasi 88,3%). "
                "Oleh karena itu, evaluasi difokuskan pada **Recall, Precision, F1-Score, dan ROC-AUC**."
            )

    with g2:
        with st.container(border=True):
            h_l, h_r = st.columns([1.3, 1.0], vertical_alignment="center")
            with h_l:
                st.subheader("2. Tingkat Konversi per Kategori")
                st.caption("Persentase nasabah yang berlangganan (`y = yes`) di tiap segmen.")
            with h_r:
                dim_choice = st.selectbox(
                    "Pilih Atribut",
                    options=[
                        "poutcome",
                        "month",
                        "job",
                        "housing",
                        "loan",
                        "default",
                        "contact",
                        "education",
                        "marital",
                    ],
                    format_func=lambda k: f"{FEATURE_LABELS_ID.get(k, k)} ({k})",
                    label_visibility="collapsed",
                )

            df_dim = pd.DataFrame(crosstabs[dim_choice])
            if dim_choice == "housing":
                df_dim["kategori"] = df_dim["kategori"].replace(
                    {"no": "no (Tidak Punya KPR)", "yes": "yes (Punya KPR)"}
                )
            elif dim_choice == "loan":
                df_dim["kategori"] = df_dim["kategori"].replace(
                    {"no": "no (Tanpa Pinjaman)", "yes": "yes (Punya Pinjaman)"}
                )
            elif dim_choice == "default":
                df_dim["kategori"] = df_dim["kategori"].replace(
                    {"no": "no (Tidak Macet)", "yes": "yes (Kredit Macet)"}
                )
            fig_dim = px.bar(
                df_dim,
                x="kategori",
                y="yes_rate",
                text="yes_rate",
                color="yes_rate",
                color_continuous_scale=["#BFDBFE", "#2563EB", "#1E3A8A"],
                labels={"kategori": "Kategori", "yes_rate": "Tingkat Konversi YES (%)"},
            )
            fig_dim.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Konversi YES: %{y:.2f}%<br>Berlangganan: %{customdata[0]:,} dari %{customdata[1]:,}<extra></extra>",
                customdata=df_dim[["yes", "total"]],
            )
            fig_dim.update_layout(
                height=290,
                margin=dict(t=15, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
                yaxis=dict(showgrid=True, gridcolor="#E2E8F0", range=[0, max(df_dim["yes_rate"].max() * 1.24, 15)]),
                xaxis=dict(tickangle=-20),
            )
            st.plotly_chart(fig_dim, width="stretch", config={"displayModeBar": False})

            top_seg = df_dim.sort_values("yes_rate", ascending=False).iloc[0]
            st.success(
                f"Segmen konversi tertinggi pada `{dim_choice}` adalah **{top_seg['kategori']}** "
                f"dengan tingkat berlangganan **{top_seg['yes_rate']:.1f}%** ({int(top_seg['yes']):,} dari {int(top_seg['total']):,} nasabah)."
            )

    # Baris Grafik 2: Usia & Saldo/Pinjaman
    g3, g4 = st.columns(2, gap="medium")

    with g3:
        with st.container(border=True):
            st.subheader("3. Sebaran Kelompok Usia Nasabah")
            st.caption("Perbandingan jumlah nasabah yang berlangganan vs menolak menurut rentang usia.")
            df_age = pd.DataFrame(crosstabs["age_group"])
            fig_age = go.Figure()
            fig_age.add_trace(
                go.Bar(name="Berlangganan (Yes)", x=df_age["kategori"], y=df_age["yes"], marker_color="#0D9488")
            )
            fig_age.add_trace(
                go.Bar(name="Menolak (No)", x=df_age["kategori"], y=df_age["no"], marker_color="#94A3B8")
            )
            fig_age.update_layout(
                barmode="stack",
                height=275,
                margin=dict(t=10, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                yaxis=dict(showgrid=True, gridcolor="#E2E8F0", title="Jumlah Nasabah"),
                xaxis=dict(title="Rentang Usia (Tahun)"),
            )
            st.plotly_chart(fig_age, width="stretch", config={"displayModeBar": False})

    with g4:
        with st.container(border=True):
            st.subheader("4. Pengaruh Saldo & Beban Pinjaman")
            st.caption("Nasabah tanpa beban KPR/pinjaman & saldo lebih tinggi cenderung lebih mudah berlangganan.")
            df_bal = pd.DataFrame(crosstabs["balance_group"])
            df_hsg = pd.DataFrame(crosstabs["housing"])
            df_loan = pd.DataFrame(crosstabs["loan"])

            cmp_rows = []
            for _, r in df_bal.iterrows():
                cmp_rows.append({"Segmen": f"Saldo {r['kategori']}", "Konversi (%)": r["yes_rate"], "Kelompok": "Saldo Tahunan"})
            for _, r in df_hsg.iterrows():
                cmp_rows.append({"Segmen": f"KPR: {r['kategori']}", "Konversi (%)": r["yes_rate"], "Kelompok": "Beban Pinjaman"})
            for _, r in df_loan.iterrows():
                cmp_rows.append({"Segmen": f"Loan: {r['kategori']}", "Konversi (%)": r["yes_rate"], "Kelompok": "Beban Pinjaman"})

            df_cmp = pd.DataFrame(cmp_rows)
            fig_cmp = px.bar(
                df_cmp,
                x="Segmen",
                y="Konversi (%)",
                color="Kelompok",
                text="Konversi (%)",
                color_discrete_map={"Saldo Tahunan": "#1E40AF", "Beban Pinjaman": "#0284C7"},
            )
            fig_cmp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_cmp.update_layout(
                height=275,
                margin=dict(t=15, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
                yaxis=dict(showgrid=True, gridcolor="#E2E8F0", range=[0, df_cmp["Konversi (%)"].max() * 1.25]),
                xaxis=dict(title=None, tickangle=-22),
            )
            st.plotly_chart(fig_cmp, width="stretch", config={"displayModeBar": False})

    # Tahap 2 Audit & Tahap 3 Data Preparation (100% Native Components, Zero Raw HTML)
    a_col, p_col = st.columns(2, gap="medium")

    with a_col:
        with st.container(border=True):
            st.subheader("🔍 Audit Kualitas Data (Tahap 2)")
            st.caption("Ringkasan pemeriksaan nilai kosong, label 'unknown', duplikasi, dan nilai khusus.")
            df_unk = pd.DataFrame(audit["unknown_stats"])
            df_unk.columns = ["Atribut Kategorikal", "Jumlah 'unknown'", "Persentase (%)"]
            st.dataframe(df_unk, width="stretch", hide_index=True)

            m1, m2 = st.columns(2)
            m1.metric("Sel Kosong (NaN / NULL)", f"{audit['missing_nan_total']} baris", "'unknown' disimpan sbg kategori")
            m2.metric("Duplikat Penuh (17 Kolom)", f"{audit['full_duplicates']} baris", f"{audit['no_duration_duplicates']} jika tanpa duration")
            m3, m4 = st.columns(2)
            m3.metric("Inkonsistensi pdays=-1 vs prev=0", f"{audit['pdays_prev_mismatch']} baris", "100% konsisten")
            m4.metric("Saldo Negatif (Overdraft)", f"{audit['negative_balance_count']:,} baris", "Sah secara perbankan")

    with p_col:
        with st.container(border=True):
            st.subheader("🛠️ Pipeline Data Preparation (Tahap 3)")
            st.caption("Langkah transformasi data agar siap dilatih oleh Decision Tree dan Random Forest.")
            st.info(
                "**1. Mempertahankan Kategori `'unknown'`:** Menghapus baris `'unknown'` akan membuang >80% data "
                "(`poutcome` saja 81,75%), sehingga dipertahankan sebagai kategori informatif."
            )
            st.info(
                "**2. Encoding Kategorikal:**\n"
                "- **Binary Label Encoding (0/1):** `default`, `housing`, `loan`, dan target `y` (`no=0`, `yes=1`).\n"
                f"- **One-Hot Encoding:** `job`, `marital`, `education`, `contact`, `month`, `poutcome` → "
                f"menghasilkan **{split['n_features_scenario_1']} fitur** (Skenario 1) dan **{split['n_features_scenario_2']} fitur** (Skenario 2)."
            )
            st.info(
                "**3. Tanpa Normalisasi Skala Numerik:** Atribut `age`, `balance`, `day`, `campaign`, `pdays`, `previous` "
                "dibiarkan dalam satuan asli (tahun / Euro / hari) agar aturan pohon keputusan tetap mudah dibaca."
            )
            st.success(
                f"**4. Stratified Train-Test Split 80:20 (`random_state={split['random_state']}`):** "
                f"**{split['train_rows']:,} Data Latih** ({split['train_yes']:,} YES) & "
                f"**{split['test_rows']:,} Data Uji** ({split['test_yes']:,} YES) dengan rasio kelas identik 11,7%."
            )

    with st.expander("📋 Lihat Statistik Numerik & Pratinjau Data Mentah (`bank-full.csv`)", expanded=False):
        st.markdown("**Statistik Deskriptif Atribut Numerik (Keseluruhan vs Kelas YES / NO)**")
        st.dataframe(pd.DataFrame(eda["numeric_summary"]), width="stretch", hide_index=True)

        st.markdown("**Pratinjau Data Mentah**")
        raw_df = _get_raw_df()
        f1, f2 = st.columns([1, 2])
        with f1:
            filter_y = st.radio("Filter Target `y`", ["Semua", "yes", "no"], horizontal=True)
        with f2:
            filter_job = st.multiselect("Filter Pekerjaan (`job`)", sorted(raw_df["job"].unique().tolist()))

        view_df = raw_df
        if filter_y != "Semua":
            view_df = view_df[view_df["y"] == filter_y]
        if filter_job:
            view_df = view_df[view_df["job"].isin(filter_job)]

        st.dataframe(view_df.head(200), width="stretch", hide_index=True)
        st.caption(f"Menampilkan maksimal 200 baris teratas dari {len(view_df):,} baris terfilter.")
