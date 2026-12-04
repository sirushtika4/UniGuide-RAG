"""Static, trusted CSS for the Streamlit presentation layer."""

import streamlit as st


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --ruhenga-bg: #0B1220;
          --ruhenga-side: #111C2E;
          --ruhenga-surface: #142033;
          --ruhenga-accent: #2563EB;
          --ruhenga-highlight: #60A5FA;
          --ruhenga-text: #F1F5F9;
          --ruhenga-muted: #94A3B8;
          --ruhenga-border: #334155;
        }
        .stApp { background: var(--ruhenga-bg); color: var(--ruhenga-text); }
        [data-testid="stSidebar"] { background: var(--ruhenga-side); border-right: 1px solid var(--ruhenga-border); }
        .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 7rem; }
        .ruhenga-kicker { color: var(--ruhenga-highlight); font-size: .82rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
        .ruhenga-subtitle { color: var(--ruhenga-muted); margin-top: -.55rem; }
        .ruhenga-welcome { background: var(--ruhenga-surface); border: 1px solid var(--ruhenga-border); border-radius: 20px; padding: clamp(1.25rem, 4vw, 2.5rem); margin: 1.5rem 0; }
        .ruhenga-welcome h2 { margin: 0 0 .5rem 0; }
        div[data-testid="stChatMessage"] { border: 1px solid rgba(51, 65, 85, .7); border-radius: 16px; padding: 1rem; }
        div[data-testid="stChatInput"] { border-color: var(--ruhenga-border); }
        div[data-testid="stButton"] > button { border-radius: 12px; min-height: 2.65rem; }
        div[data-testid="stButton"] > button[kind="primary"] { background: var(--ruhenga-accent); border-color: var(--ruhenga-accent); }
        .ruhenga-status { color: var(--ruhenga-muted); font-size: .86rem; }
        @media (max-width: 640px) {
          .block-container { padding: 1.1rem .8rem 6rem .8rem; }
          div[data-testid="stChatMessage"] { padding: .75rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
