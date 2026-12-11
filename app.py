"""Entry point aplikasi Streamlit DepoSight — Prediksi Deposito Berjangka (CRISP-DM)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="DepoSight · Prediksi Keputusan Deposito Berjangka (CRISP-DM)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.pipeline import load_artifacts
from ui.navbar import render_navbar
from ui.page_ai_studio import render_ai_studio
from ui.page_beranda import render_beranda
from ui.page_dataset import render_dataset
from ui.page_model import render_model
from ui.page_prediksi import render_prediksi
from ui.styles import inject_global_styles


@st.cache_resource(show_spinner="Memuat model & artefak CRISP-DM...")
def get_cached_artifacts():
    """Memuat bundle model, hasil eksperimen, dan ringkasan EDA ke cache memori."""
    return load_artifacts()


def main() -> None:
    inject_global_styles()

    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "beranda"

    bundle, results, eda = get_cached_artifacts()
    active_tab = st.session_state["active_tab"]
    render_navbar(active_tab)

    if active_tab == "beranda":
        render_beranda(results, eda)
    elif active_tab == "dataset":
        render_dataset(results, eda)
    elif active_tab == "model":
        render_model(bundle, results)
    elif active_tab == "prediksi":
        render_prediksi(bundle, results)
    elif active_tab == "ai_studio":
        render_ai_studio(results, eda)


if __name__ == "__main__":
    main()
