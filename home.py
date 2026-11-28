"""Home — what's in the data, at a glance."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ui
from src import ingest

ui.setup("Brand Intelligence", "👗",
         "Content, audience and engagement analytics for Anita Dongre and peer brands.")

for w in st.session_state.get("load_warnings", []):
    st.warning(f"Skipped {w}")

corpus = ui.corpus()
ui.filter_note()
if corpus.empty:
    st.info("No data matches the current filters.")
    st.stop()

dates = pd.to_datetime(corpus["date"], errors="coerce").dropna()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Records", f"{len(corpus):,}")
k2.metric("Brands", corpus["entity"].nunique())
k3.metric("Instagram posts", f"{int((corpus['source'] == 'instagram_post').sum()):,}")
k4.metric("Data since", f"{dates.min():%b %Y}" if len(dates) else "—")

st.subheader("Coverage")
cov = ingest.corpus_summary(corpus, "entity", "source")
cov = cov.rename(columns={c: ui.source_label(c) for c in cov.columns if c != "Total"})
cov.index.name = "Brand"
st.dataframe(cov, width="stretch")
by_voice = corpus["voice"].value_counts()
st.caption(" · ".join(f"{v}: {n:,}" for v, n in by_voice.items())
           + " — Brand = the brand's own posts, Audience = comments, Reddit and "
             "reviews, Press = news.")

st.subheader("Explore")
a, b, c, d = st.columns(4)
a.page_link("pages/3_Analysis.py", label="Analysis", icon="📊")
a.caption("What customers say about each brand, and how they feel.")
b.page_link("pages/4_Embedding_Space.py", label="Embedding Space", icon="🧭")
b.caption("How close brands are, visually and in what they say.")
c.page_link("pages/6_Engagement.py", label="Engagement", icon="📈")
c.caption("Which kinds of posts do better than a brand's usual.")
d.page_link("pages/7_Ask_The_Corpus.py", label="Ask the Data", icon="💬")
d.caption("Ask a question, get an answer with the evidence.")

st.divider()
if st.button("Reset session", help="Clears uploads, filters and results."):
    st.session_state.clear()
    st.rerun()
