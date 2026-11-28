"""Shared app layer: styling, the preloaded data, global filters, derived state.

Streamlit-side only (the analysis code in ``src/`` never imports this). Called
from the ``app.py`` entrypoint on every run, so the data and filters are
available on every page, including when a page is opened directly.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src import dataset, ingest

APP_NAME = "Brand Intelligence"
DATA_DIR = Path(__file__).parent / "data" / "real" / "anita_dongre"
EMB_DIR = DATA_DIR / "embeddings"
INDEX_DIR = ".chroma"
MIN_GROUP_ROWS = 20

# Everything computed from the corpus. Cleared whenever the corpus changes so
# no page ever shows results computed from different data.
DERIVED_KEYS = (
    "preprocessed", "preprocess_config", "sentiment_scored", "topic_result",
    "embeddings", "embedding_config", "post_dynamics", "composition_features",
    "engagement_result", "engagement_config", "retrieval_split", "chroma_summary",
    "rag_eval_retrieval", "rag_eval_generation", "last_rag_answer", "chat_history",
    "topic_view",
)

_CSS = """
<style>
/* hide Streamlit chrome: deploy button, fork/GitHub icon, main menu, footer */
[data-testid="stToolbar"], [data-testid="stDeployButton"],
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], #MainMenu, footer { display: none !important; visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; height: 2.5rem; }

.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }
h1 { font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.15rem; }
h2, h3 { font-weight: 650; letter-spacing: -0.01em; }
[data-testid="stCaptionContainer"] { color: #6b7280; }

[data-testid="stMetric"] {
  background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px;
  padding: 14px 18px; box-shadow: 0 1px 2px rgba(16,24,40,0.04);
}
[data-testid="stMetricLabel"] { color: #6b7280; }
[data-testid="stMetricValue"] { font-weight: 650; }

.stButton > button, .stDownloadButton > button {
  border-radius: 10px; font-weight: 600; padding: 0.45rem 1.1rem;
}
[data-testid="stExpander"] { border: 1px solid #e5e7eb; border-radius: 12px; }
[data-testid="stExpander"] summary { font-weight: 600; }
[data-baseweb="tab-list"] { gap: 6px; }
[data-testid="stDataFrame"] { border: 1px solid #e5e7eb; border-radius: 10px; }
[data-testid="stSidebar"] { border-right: 1px solid #e5e7eb; }
hr { margin: 1.4rem 0; }
</style>
"""


# --------------------------------------------------------------------------- #
# page chrome
# --------------------------------------------------------------------------- #
def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def setup(title: str, icon: str, subtitle: str | None = None) -> None:
    """Tab title + page heading. The entrypoint has already loaded the data."""
    page_title = APP_NAME if title == APP_NAME else f"{title} · {APP_NAME}"
    st.set_page_config(page_title=page_title, page_icon=icon, layout="wide")
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def source_label(source: str) -> str:
    return dataset.SOURCE_LABELS.get(source, source.replace("_", " ").title())


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner="Loading data …")
def _load_preloaded(directory: str, stamp: float):
    parts, warns = ingest.load_sample_corpus(directory)
    return parts, warns


@st.cache_data(show_spinner=False)
def _enrich(frames: tuple, directory: str, stamp: float) -> pd.DataFrame:
    return dataset.enrich(ingest.combine_corpus(list(frames)), directory)


@st.cache_resource(show_spinner="Loading embeddings …")
def _load_embeddings(fp: str, _corpus: pd.DataFrame, stamp: float):
    from src import embeddings as emb
    return emb.load_embeddings(EMB_DIR, _corpus, fp)


@st.cache_data(show_spinner="Cleaning text …")
def _default_preprocess(fp: str, _corpus: pd.DataFrame) -> pd.DataFrame:
    from src import preprocess as pp
    return pp.preprocess_corpus(_corpus, pp.PreprocessConfig(), text_col="text")


def rebuild_corpus() -> None:
    frames = tuple(st.session_state.base_parts) + tuple(st.session_state.uploaded_parts)
    corpus = _enrich(frames, str(DATA_DIR), _mtime(DATA_DIR / "manifest.json"))
    set_corpus(corpus)


def ensure_data() -> None:
    """Load the preloaded dataset (and its precomputed embeddings) once per session."""
    if "corpus" in st.session_state:
        return
    parts, warns = _load_preloaded(str(DATA_DIR), _mtime(DATA_DIR / "manifest.json"))
    st.session_state.base_parts = list(parts)
    st.session_state.uploaded_parts = []
    st.session_state.load_warnings = list(warns)
    rebuild_corpus()


def set_corpus(corpus: pd.DataFrame) -> None:
    """Replace the working dataset and drop everything computed from the old one."""
    for key in DERIVED_KEYS:
        st.session_state.pop(key, None)
    st.session_state.corpus = corpus
    fp = dataset.fingerprint(corpus)
    st.session_state.corpus_fp = fp
    result = _load_embeddings(fp, corpus, _mtime(EMB_DIR / "meta.json"))
    if result is not None:
        st.session_state.embeddings = result
        st.session_state.embedding_config = {
            "text_model": result.text_model, "clip_model": result.clip_model,
            "persist_dir": INDEX_DIR, "precomputed": True}


def clear_uploaded() -> None:
    st.session_state.uploaded_parts = []
    rebuild_corpus()


def full_corpus() -> pd.DataFrame:
    return st.session_state.corpus


def preprocessed() -> pd.DataFrame:
    """Custom Preprocessing-page output if the user ran one, else the default
    cleaning (computed once per dataset)."""
    custom = st.session_state.get("preprocessed")
    if custom is not None:
        return custom
    return _default_preprocess(st.session_state.corpus_fp, full_corpus())


# --------------------------------------------------------------------------- #
# global filters
# --------------------------------------------------------------------------- #
def _date_bounds(df: pd.DataFrame):
    d = pd.to_datetime(df["date"], errors="coerce").dropna()
    return (d.min().date(), d.max().date()) if len(d) else (None, None)


def global_filters() -> None:
    """Sidebar brand / source / date filters, shared by every page."""
    corpus = full_corpus()
    brands = sorted(corpus["entity"].astype(str).unique())
    sources = sorted(corpus["source"].astype(str).unique())
    lo, hi = _date_bounds(corpus)
    with st.sidebar:
        st.markdown("**Filters**")
        st.multiselect("Brands", brands, default=brands, key="flt_brands")
        st.multiselect("Sources", sources, default=sources, key="flt_sources",
                       format_func=source_label)
        if lo is not None:
            st.date_input("Dates", value=(lo, hi), min_value=lo, max_value=hi,
                          key="flt_dates", format="DD/MM/YYYY")
        if active_filters():
            if st.button("Clear filters", width="stretch"):
                for k in ("flt_brands", "flt_sources", "flt_dates"):
                    st.session_state.pop(k, None)
                st.rerun()


def _filter_values():
    corpus = full_corpus()
    brands = st.session_state.get("flt_brands") or sorted(corpus["entity"].astype(str).unique())
    sources = st.session_state.get("flt_sources") or sorted(corpus["source"].astype(str).unique())
    dates = st.session_state.get("flt_dates")
    start = end = None
    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        lo, hi = _date_bounds(corpus)
        if (dates[0], dates[1]) != (lo, hi):
            start, end = dates
    return brands, sources, start, end


def active_filters() -> dict:
    """Only the filters that actually narrow the data (for display / retrieval)."""
    corpus = full_corpus()
    brands, sources, start, end = _filter_values()
    out: dict = {}
    if set(brands) != set(corpus["entity"].astype(str).unique()):
        out["brands"] = list(brands)
    if set(sources) != set(corpus["source"].astype(str).unique()):
        out["sources"] = list(sources)
    if start is not None:
        out["date_from"], out["date_to"] = start, end
    return out


def mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of rows in *df* that pass the global filters."""
    brands, sources, start, end = _filter_values()
    m = df["entity"].astype(str).isin(brands) & df["source"].astype(str).isin(sources)
    if start is not None:
        d = pd.to_datetime(df["date"], errors="coerce").dt.date
        m &= d.between(start, end)
    return m


def corpus() -> pd.DataFrame:
    """The dataset with the global filters applied."""
    df = full_corpus()
    return df[mask(df)]


def filter_note() -> None:
    """One-line reminder when filters are narrowing what a page shows."""
    f = active_filters()
    if not f:
        return
    bits = []
    if "brands" in f:
        bits.append(", ".join(f["brands"]) or "no brands")
    if "sources" in f:
        bits.append(", ".join(source_label(s) for s in f["sources"]) or "no sources")
    if "date_from" in f:
        bits.append(f"{f['date_from']:%d %b %Y} – {f['date_to']:%d %b %Y}")
    st.caption("Filtered: " + " · ".join(bits))


def small_groups(df: pd.DataFrame, col: str) -> list[str]:
    counts = df[col].astype(str).value_counts()
    return counts[counts < MIN_GROUP_ROWS].index.tolist()


# --------------------------------------------------------------------------- #
# shared, cached analyses
# --------------------------------------------------------------------------- #
SENTIMENT_METHODS = {
    "vader": "Fast — English + Hinglish",
    "multilingual": "Multilingual model (slower)",
    "transformer": "English model (slower)",
    "textblob": "TextBlob",
}


@st.cache_data(show_spinner="Scoring sentiment …")
def _sentiment(fp: str, method: str, _corpus: pd.DataFrame) -> pd.DataFrame:
    from src import sentiment as sm
    scored = sm.score_sentiment(_corpus, method=method, text_col="text")
    return scored[["id", "sent_method", "sent_score", "sent_label"]]


def sentiment(method: str | None = None) -> pd.DataFrame:
    """``id, sent_method, sent_score, sent_label`` for every row of the full
    dataset, scored once per dataset and method. Defaults to the method last
    chosen on the Analysis page (VADER otherwise)."""
    method = method or st.session_state.get("sentiment_method", "vader")
    return _sentiment(st.session_state.corpus_fp, method, full_corpus())
