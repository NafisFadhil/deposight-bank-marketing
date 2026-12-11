"""Stylesheet CSS bersih bertema Royal Banking Blue & Cool Slate untuk DepoSight."""

from __future__ import annotations

import streamlit as st


def inject_global_styles() -> None:
    """Menyuntikkan tema visual Banking Blue & Cool Slate yang kontras, bersih, dan mudah dibaca."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --ds-primary: #1E40AF;
            --ds-accent: #0284C7;
            --ds-teal: #0D9488;
            --ds-bg: #F8FAFC;
            --ds-card: #FFFFFF;
            --ds-border: #E2E8F0;
            --ds-text: #0F172A;
            --ds-muted: #475569;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        #MainMenu, footer {
            visibility: hidden;
        }

        .stApp {
            background-color: var(--ds-bg);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--ds-text);
        }

        .block-container {
            max-width: 1280px !important;
            padding-top: 3.1rem !important;
            padding-bottom: 3rem !important;
        }

        section[data-testid="stSidebar"] {
            background-color: #0F172A !important;
            border-right: 1px solid #1E293B;
            color: #F1F5F9;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 1rem !important;
            padding-bottom: 1rem !important;
        }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.42rem !important;
        }
        section[data-testid="stSidebar"] hr {
            margin: 0.45rem 0 !important;
            border-color: #1E293B !important;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #94A3B8 !important;
        }
        section[data-testid="stSidebar"] code {
            background-color: #1E293B !important;
            color: #93C5FD !important;
            border: 1px solid #334155 !important;
            padding: 1px 6px !important;
            border-radius: 5px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stAlert"],
        section[data-testid="stSidebar"] [data-testid="stAlertContainer"],
        section[data-testid="stSidebar"] div[role="alert"] {
            background-color: #1E293B !important;
            border-color: #3B82F6 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stAlert"] p,
        section[data-testid="stSidebar"] [data-testid="stAlert"] span {
            color: #F8FAFC !important;
        }
        section[data-testid="stSidebar"] .stButton > button {
            background-color: #1E293B !important;
            color: #E2E8F0 !important;
            border: 1px solid #334155 !important;
            border-radius: 10px !important;
            text-align: left !important;
            justify-content: flex-start !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background-color: #1E3A8A !important;
            border-color: #3B82F6 !important;
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2563EB 0%, #1D4ED8 100%) !important;
            border-color: #60A5FA !important;
            color: #FFFFFF !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid var(--ds-border) !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        }

        .ds-banner {
            background: linear-gradient(135deg, #1E3A8A 0%, #1E40AF 55%, #0284C7 100%);
            color: #FFFFFF;
            padding: 1.15rem 1.5rem;
            border-radius: 14px;
            margin-bottom: 0.75rem;
            box-shadow: 0 8px 24px rgba(30, 58, 138, 0.14);
        }
        .ds-banner h1, .ds-banner p {
            color: #FFFFFF !important;
            margin: 0;
        }
        .ds-banner h1 {
            font-size: 1.85rem !important;
            font-weight: 800 !important;
            line-height: 1.25 !important;
            margin-bottom: 0.45rem !important;
        }
        .ds-banner p {
            font-size: 0.96rem !important;
            opacity: 0.92;
            line-height: 1.55;
        }

        .ds-section-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            color: #FFFFFF;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin-bottom: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(badge_text: str, title: str, subtitle: str) -> None:
    """Merender header halaman yang tegas, kontras, dan bebas teks membingungkan."""
    st.markdown(
        f'<div class="ds-banner"><span class="ds-section-badge">{badge_text}</span><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
