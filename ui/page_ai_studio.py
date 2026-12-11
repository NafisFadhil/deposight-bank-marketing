"""Tab 5: AI Studio — Asisten XAI Kontekstual Berbasis Data Aktual."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ai_assistant import (
    build_system_context,
    generate_grounded_local_response,
    query_external_llm,
    stream_text_tokens,
)
from ui.styles import render_page_header

QUICK_PROMPTS = [
    ("📈 Faktor penentu deposito pra-kampanye", "Apa saja faktor penentu utama keputusan deposito pada skenario pra-kampanye?"),
    ("🔍 Mengapa prediksi terakhir seperti itu?", "Mengapa prediksi terakhir di Laboratorium Prediksi menghasilkan hasil seperti itu?"),
    ("⏱️ Dampak penghapusan duration", "Bagaimana dampak penghapusan atribut duration pada Skenario 1 dibandingkan Skenario 2?"),
    ("⚖️ Decision Tree vs Random Forest", "Bagaimana perbandingan metrik Decision Tree (1A) vs Random Forest (1B)?"),
    ("📞 Rekomendasi strategi telemarketing", "Apa rekomendasi strategi telemarketing dan SOP prioritas nasabah dari hasil model?"),
]


def _init_chat_state() -> None:
    if "ai_messages" not in st.session_state:
        st.session_state["ai_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Halo! Saya **DepoSight Analyst** — asisten XAI (*Explainable AI*) untuk penelitian "
                    "CRISP-DM Prediksi Keputusan Deposito Berjangka.\n\n"
                    "Saya membaca langsung hasil audit dataset **UCI Bank Marketing (`45.211` baris)**, metrik model "
                    "**1A, 1B, 2A, 2B**, aturan pohon keputusan, serta simulasi terakhir Anda di halaman **Prediksi Nasabah**. "
                    "Pilih salah satu *Pertanyaan Cepat* di kanan atau ketik pertanyaan Anda di bawah."
                ),
            }
        ]
    if "ai_provider" not in st.session_state:
        st.session_state["ai_provider"] = "Analis Lokal (Grounded)"
    if "ai_api_key" not in st.session_state:
        st.session_state["ai_api_key"] = ""
    if "ai_model_name" not in st.session_state:
        st.session_state["ai_model_name"] = ""
    if "ai_ollama_url" not in st.session_state:
        st.session_state["ai_ollama_url"] = "http://localhost:11434/api/chat"


def render_ai_studio(results: dict[str, Any], eda: dict[str, Any]) -> None:
    """Merender halaman AI Studio dengan tata letak bersih dan status engine yang jelas."""
    _init_chat_state()
    last_pred = st.session_state.get("last_prediction")

    render_page_header(
        badge_text="CRISP-DM TAHAP 6 · AI INSIGHT STUDIO",
        title="Asisten Penjelasan Data & Model (XAI)",
        subtitle=(
            "Tanyakan interpretasi metrik evaluasi, alasan perbedaan Skenario 1 vs Skenario 2, faktor penentu prediksi "
            "nasabah terakhir, hingga rekomendasi operasional telemarketing."
        ),
    )

    chat_col, side_col = st.columns([1.45, 0.8], gap="large")

    with side_col:
        with st.container(border=True):
            st.subheader("Pertanyaan Cepat")
            st.caption("Klik untuk langsung menanyakan topik utama penelitian.")
            queued_prompt = None
            for btn_lbl, full_q in QUICK_PROMPTS:
                if st.button(btn_lbl, width="stretch", key=f"qp_{btn_lbl}"):
                    queued_prompt = full_q

        with st.container(border=True):
            st.subheader("Status Konteks & Engine")
            prov = st.session_state["ai_provider"]
            is_ext = prov != "Analis Lokal (Grounded)"
            model_disp = st.session_state["ai_model_name"] or ("crisp-dm-xai-local" if not is_ext else "default")
            pred_status = (
                f"Tersedia ({last_pred['prediction'].upper()} · {last_pred['prob_yes']}%)"
                if last_pred
                else "Belum ada simulasi di tab Prediksi"
            )
            st.markdown(
                f"- **Mode Engine:** `{prov}`\n"
                f"- **Model:** `{model_disp}`\n"
                f"- **Konteks Dataset & Metrik:** `Aktif (Tertanam)`\n"
                f"- **Prediksi Terakhir:** `{pred_status}`"
            )

            with st.expander("Konfigurasi LLM Eksternal (Opsional)"):
                st.selectbox(
                    "Mode Provider",
                    ["Analis Lokal (Grounded)", "Gemini", "OpenAI", "Ollama (Lokal)"],
                    key="ai_provider",
                )
                if st.session_state["ai_provider"] in {"Gemini", "OpenAI"}:
                    st.text_input("API Key", type="password", key="ai_api_key")
                    st.text_input(
                        "Nama Model",
                        placeholder="gemini-2.5-flash / gpt-4o-mini",
                        key="ai_model_name",
                    )
                elif st.session_state["ai_provider"] == "Ollama (Lokal)":
                    st.text_input("Endpoint Ollama", key="ai_ollama_url")
                    st.text_input("Model Ollama", placeholder="llama3.1", key="ai_model_name")

    with chat_col:
        with st.container(border=True):
            h1, h2, h3 = st.columns([2.2, 1.1, 0.6], vertical_alignment="center")
            with h1:
                st.markdown("**🤖 DepoSight Analyst** — *Terhubung ke Artefak CRISP-DM*")
            with h2:
                use_ctx = st.toggle("Sertakan Konteks Data", value=True, key="ai_use_ctx")
            with h3:
                if st.button("🗑️ Reset", help="Bersihkan riwayat percakapan", key="clear_chat", width="stretch"):
                    del st.session_state["ai_messages"]
                    st.rerun()

            st.divider()

            chat_box = st.container(height=420, border=False)
            with chat_box:
                for msg in st.session_state["ai_messages"]:
                    with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "👤"):
                        st.markdown(msg["content"])

            user_input = st.chat_input("Ketik pertanyaan Anda tentang data, model, atau prediksi...")
            prompt_to_run = queued_prompt or user_input

            if prompt_to_run:
                st.session_state["ai_messages"].append({"role": "user", "content": prompt_to_run})
                with chat_box:
                    with st.chat_message("user", avatar="👤"):
                        st.markdown(prompt_to_run)

                    with st.chat_message("assistant", avatar="🤖"):
                        provider = st.session_state["ai_provider"]
                        if provider == "Analis Lokal (Grounded)":
                            reply = generate_grounded_local_response(
                                prompt_to_run,
                                results,
                                eda,
                                last_prediction=last_pred if use_ctx else None,
                            )
                        else:
                            try:
                                sys_ctx = (
                                    build_system_context(results, eda, last_pred)
                                    if use_ctx
                                    else "Anda adalah asisten Data Mining berbahasa Indonesia."
                                )
                                history = [
                                    {"role": m["role"], "content": m["content"]}
                                    for m in st.session_state["ai_messages"][-6:]
                                ]
                                reply = query_external_llm(
                                    provider=provider,
                                    api_key=st.session_state["ai_api_key"],
                                    model_name=st.session_state["ai_model_name"],
                                    system_prompt=sys_ctx,
                                    messages=history,
                                    ollama_url=st.session_state["ai_ollama_url"],
                                )
                            except Exception as exc:
                                fallback = generate_grounded_local_response(
                                    prompt_to_run, results, eda, last_prediction=last_pred
                                )
                                reply = (
                                    f"> ⚠️ *Gagal terhubung ke {provider} ({exc}). "
                                    f"Beralih otomatis ke Analis Lokal Grounded:*\n\n{fallback}"
                                )

                        st.write_stream(stream_text_tokens(reply))

                st.session_state["ai_messages"].append({"role": "assistant", "content": reply})
                st.rerun()
