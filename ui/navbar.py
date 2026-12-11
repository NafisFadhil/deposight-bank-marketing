"""Navigasi ganda yang selalu terlihat: Top Bar CRISP-DM + Sidebar Peneliti."""

from __future__ import annotations

import streamlit as st

from src.config import APP_NAME, RESEARCHER_NAME, RESEARCHER_NIM

NAV_ITEMS = [
    ("beranda", "1. Business Understanding · Beranda", "1. Beranda"),
    ("dataset", "2–3. Data & Preparation · Dataset", "2–3. Dataset"),
    ("model", "4–5. Modeling & Evaluation · Model", "4–5. Model"),
    ("prediksi", "6. Deployment · Prediksi Nasabah", "6. Prediksi"),
    ("ai_studio", "6. XAI Assistant · AI Studio", "6. AI Studio"),
]


def render_navbar(active_tab: str) -> None:
    """Merender navigasi di Sidebar DAN bar navigasi atas agar mudah diakses kapan saja."""
    with st.sidebar:
        st.markdown(f"### 🏦 {APP_NAME}")
        st.caption("Prediksi Deposito Berjangka · CRISP-DM")
        st.divider()

        st.markdown("**Alur Tahapan CRISP-DM**")
        for tab_key, side_label, _ in NAV_ITEMS:
            is_active = active_tab == tab_key
            if st.button(
                side_label,
                key=f"nav_{tab_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_tab"] = tab_key
                st.rerun()

        st.divider()
        st.markdown("**Identitas Penelitian**")
        st.caption(
            f"Peneliti: **{RESEARCHER_NAME}**  \n"
            f"NIM: `{RESEARCHER_NIM}`  \n"
            "Dataset: UCI Bank Marketing (`45.211` baris)"
        )
        st.divider()
        st.markdown("**Catatan Model Utama**")
        st.caption(
            "Model utama (**1B**) mengecualikan `duration` agar realistis digunakan **sebelum** panggilan telepon dilakukan."
        )

    # Bar navigasi atas di area utama (tetap terlihat meskipun sidebar ditutup)
    brand_col, nav_col = st.columns([1.4, 5.2], vertical_alignment="center")
    with brand_col:
        st.markdown(f"**🏦 {APP_NAME}** · `CRISP-DM`")
    with nav_col:
        cols = st.columns(len(NAV_ITEMS), gap="small")
        for col, (tab_key, _, short_label) in zip(cols, NAV_ITEMS):
            with col:
                is_active = active_tab == tab_key
                if st.button(
                    short_label,
                    key=f"top_nav_{tab_key}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["active_tab"] = tab_key
                    st.rerun()
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
