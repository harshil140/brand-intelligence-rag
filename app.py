"""Brand Intelligence — Streamlit entrypoint.

Loads the preloaded data and renders the shared sidebar filters on every run,
then hands over to the selected page. All analysis logic lives in ``src/`` as
pure, typed functions with no Streamlit imports.
"""
import streamlit as st

import ui

st.set_page_config(page_title=ui.APP_NAME, page_icon="👗", layout="wide")
ui.inject_css()
ui.ensure_data()

pages = {
    "": [
        st.Page("home.py", title="Home", icon="🏠", default=True),
    ],
    "Analyze": [
        st.Page("pages/3_Analysis.py", title="Analysis", icon="📊"),
        st.Page("pages/4_Embedding_Space.py", title="Embedding Space", icon="🧭"),
        st.Page("pages/5_Drift_Detection.py", title="Drift Detection", icon="📉"),
        st.Page("pages/6_Engagement.py", title="Engagement", icon="📈"),
    ],
    "Ask & Share": [
        st.Page("pages/7_Ask_The_Corpus.py", title="Ask the Data", icon="💬"),
        st.Page("pages/8_Export.py", title="Export", icon="📦"),
    ],
    "Data": [
        st.Page("pages/1_Corpus_Builder.py", title="Data Sources", icon="📚"),
        st.Page("pages/2_Preprocessing.py", title="Text Cleaning", icon="🧹"),
    ],
}

nav = st.navigation(pages)
ui.global_filters()
nav.run()
