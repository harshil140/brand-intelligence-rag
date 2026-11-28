"""Page 2 -- Preprocessing.

Thin UI wrapper over ``src.preprocess``: configure the cleaning pipeline, write
the result to a NEW column (all metadata preserved), preview and download.
"""
from __future__ import annotations

import re

import streamlit as st

import ui

from src import preprocess as pp

ui.setup("Text Cleaning", "🧹",
         "Word clouds and topics use cleaned text. Default settings are applied "
         "automatically; change them here if you need to.")

corpus = ui.full_corpus()


@st.cache_resource(show_spinner="Loading spaCy model …")
def _load_spacy():
    return pp.get_spacy()


text_cols = [c for c in corpus.columns if corpus[c].dtype == object] or list(corpus.columns)

with st.sidebar:
    st.markdown("**Cleaning settings**")
    text_col = st.selectbox("Text column", text_cols,
                            index=text_cols.index("text") if "text" in text_cols else 0)

    st.subheader("Character cleaning")
    lowercase = st.checkbox("Lowercase", True)
    strip_urls = st.checkbox("Strip URLs", True)
    strip_emojis = st.checkbox("Strip emojis", True)
    strip_special = st.checkbox("Strip special characters", True)

    st.subheader("Stopwords")
    remove_sw = st.checkbox("Remove stopwords", True)
    custom_sw = st.text_area("Custom stopwords (comma / space separated)", "")

    st.subheader("Tokenization")
    tok = st.selectbox("Method", ["word", "sentence", "regex"])
    regex_pat = st.text_input("Regex pattern (regex mode)", r"\w+")

    st.subheader("Normalization")
    stemmer = st.selectbox("Stemmer", ["none", "porter", "snowball", "lancaster"])
    lemmatize = st.checkbox("Lemmatize (spaCy)", False)
    min_len = st.slider("Minimum token length", 1, 5, 2)
    ng_lo, ng_hi = st.slider("N-gram range", 1, 4, (1, 1))

    st.subheader("POS filtering (spaCy)")
    pos_filter = st.checkbox("Enable POS filtering", False)
    keep_nouns = st.checkbox("Keep nouns", True)
    keep_verbs = st.checkbox("Keep verbs", True)
    keep_adj = st.checkbox("Keep adjectives", True)
    keep_adv = st.checkbox("Keep adverbs", True)
    keep_pron = st.checkbox("Keep pronouns", False)

cfg = pp.PreprocessConfig(
    lowercase=lowercase, strip_urls=strip_urls, strip_emojis=strip_emojis,
    strip_special_chars=strip_special, remove_stopwords=remove_sw,
    custom_stopwords=tuple(w for w in re.split(r"[,\s]+", custom_sw.strip()) if w),
    tokenize=tok, regex_pattern=regex_pat,
    stemmer=None if stemmer == "none" else stemmer, lemmatize=lemmatize,
    ngram_range=(ng_lo, ng_hi), pos_filter=pos_filter,
    keep_nouns=keep_nouns, keep_verbs=keep_verbs, keep_adjectives=keep_adj,
    keep_adverbs=keep_adv, keep_pronouns=keep_pron, min_token_len=min_len,
)

custom = st.session_state.get("preprocessed") is not None
st.caption("Currently using: **" + ("custom settings" if custom else "default settings") + "**")

b1, b2, _ = st.columns([1, 1, 4])
if custom and b2.button("Back to defaults"):
    st.session_state.pop("preprocessed", None)
    st.session_state.pop("preprocess_config", None)
    st.rerun()
if b1.button("Apply settings", type="primary"):
    try:
        nlp = _load_spacy() if (lemmatize or pos_filter) else None
        result = pp.preprocess_corpus(corpus, cfg, text_col=text_col, nlp=nlp)
    except (ImportError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"{type(exc).__name__}: {exc}")
        st.stop()

    st.session_state.preprocessed = result
    st.session_state.preprocess_config = pp.config_to_dict(cfg)
    st.rerun()

shown = ui.preprocessed()
st.markdown("**Before → after**")
st.dataframe(shown[["text", "clean_text"]].head(20), width="stretch", hide_index=True)
