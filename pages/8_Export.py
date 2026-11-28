"""Page 8 -- Export.

Thin UI wrapper over ``src.export``: assemble ``session_config.json`` from every
page's selections, regenerate all figures at 300 dpi, and download the corpus,
embeddings and figures as one reproducible bundle.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ui

from src import export

ui.setup("Export", "📦",
         "Download the data, embeddings, figures and the settings used to produce them.")
ui.filter_note()

corpus = ui.corpus()
if corpus.empty:
    st.info("No data matches the current filters.")
    st.stop()

preprocessed = ui.preprocessed()
preprocessed = preprocessed[ui.mask(preprocessed)]
embeddings = st.session_state.get("embeddings")
sentiment_df = corpus.merge(ui.sentiment(), on="id", how="left")
topic_result = st.session_state.get("topic_result")
rag_log_rows = st.session_state.get("rag_log")
rag_log = pd.DataFrame(rag_log_rows) if rag_log_rows else None

config = export.collect_session_config(st.session_state, corpus)

# ---- what's captured -------------------------------------------------------- #
rows = [
    ("Dataset", f"{len(corpus):,} records", True),
    ("Text cleaning", "custom settings" if config.get("preprocess") else "default settings", True),
    ("Analysis settings", ", ".join((config.get("analysis") or {}).keys()) or "open Analysis",
     bool(config.get("analysis"))),
    ("Embeddings", f"{int(embeddings.ok.sum()):,} vectors" if embeddings is not None else "recompute in Embedding Space",
     embeddings is not None),
    ("Engagement settings", "captured" if config.get("engagement") else "fit a model in Engagement", bool(config.get("engagement"))),
    ("Ask the Data settings", "captured" if config.get("rag") else "open Ask the Data", bool(config.get("rag"))),
    ("Questions asked", f"{len(rag_log)}" if rag_log is not None else "none yet",
     rag_log is not None),
]
st.dataframe(
    {"Item": [r[0] for r in rows], "Status": [r[1] for r in rows],
     "Included": ["✅" if r[2] else "—" for r in rows]},
    width="stretch", hide_index=True)

# ---- session_config.json ------------------------------------------------- #
st.subheader("Settings")
import json

config_bytes = json.dumps(config, indent=2, default=str).encode("utf-8")
st.download_button("session_config.json", config_bytes, "session_config.json",
                   "application/json")
with st.expander("View settings"):
    st.json(config)

# ---- individual artefacts ---------------------------------------------- #
st.subheader("Downloads")
c1, c2, c3 = st.columns(3)
c1.download_button("dataset.csv", corpus.to_csv(index=False).encode("utf-8"),
                   "dataset.csv", "text/csv")
drop = [c for c in preprocessed.columns if c.endswith("_tokens")]
c2.download_button("cleaned_text.csv",
                   preprocessed.drop(columns=drop).to_csv(index=False).encode("utf-8"),
                   "cleaned_text.csv", "text/csv")
if embeddings is not None:
    import io
    import zipfile

    ebuf = io.BytesIO()
    with zipfile.ZipFile(ebuf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname, data in export.embeddings_files(embeddings).items():
            z.writestr(fname, data)
    c3.download_button("embeddings.zip", ebuf.getvalue(), "embeddings.zip",
                       "application/zip")
else:
    c3.button("embeddings.zip", disabled=True, help="Recompute in Embedding Space first")
if rag_log is not None:
    st.download_button("questions_log.csv", rag_log.to_csv(index=False).encode("utf-8"),
                       "questions_log.csv", "text/csv")

# ---- figures ---------------------------------------------------------- #
st.subheader("Figures")
dpi = st.slider("PNG resolution (dpi)", 100, 600, 300, 50)
if st.button("Build figures"):
    with st.spinner("Rebuilding figures …"):
        figs, notes = export.regenerate_figures(
            corpus, config, sentiment_df=sentiment_df, topic_result=topic_result,
            embeddings=embeddings)
    st.session_state.export_figs = figs
    st.session_state.export_fig_notes = notes

figs = st.session_state.get("export_figs")
if figs:
    st.caption(f"{len(figs)} figure(s): " + ", ".join(figs))
    for note in st.session_state.get("export_fig_notes", []):
        st.caption(f"⚠️ {note}")
    cols = st.columns(2)
    for i, (name, fig) in enumerate(figs.items()):
        with cols[i % 2]:
            st.markdown(f"**{name}**")
            if hasattr(fig, "savefig"):
                st.pyplot(fig)
            else:
                st.plotly_chart(fig, width="stretch")

# ---- full bundle ---------------------------------------------------- #
st.subheader("Everything in one file")
st.caption("Settings, data, cleaned text, embeddings, figures (PNG) and the questions log, "
           "as one zip.")
if st.button("Build zip", type="primary"):
    with st.spinner("Building bundle …"):
        blob = export.build_bundle(
            corpus, config, preprocessed=preprocessed, embeddings=embeddings,
            sentiment_df=sentiment_df, topic_result=topic_result, rag_log=rag_log, dpi=dpi)
    st.download_button("Download brand_intelligence_export.zip", blob,
                       "brand_intelligence_export.zip", "application/zip")
    st.success(f"Ready — {len(blob) / 1024:.0f} KB.")
