"""Analysis — word clouds, sentiment and topics, split by whose voice it is.

Thin UI wrapper over ``src.wordcloud_viz``, ``src.sentiment`` and
``src.topic_modeling``.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ui

from src import ingest
from src import sentiment as sentiment_mod
from src import topic_modeling as tm
from src import wordcloud_viz as wcv

ui.setup("Analysis", "📊", "What customers, the brands and the press are saying, and how they feel.")
ui.filter_note()

base = ui.preprocessed()
base = base[ui.mask(base)]

VOICE_HELP = ("Audience = Instagram comments, Reddit and reviews. Brand = the brand's own "
              "Instagram posts. Press = news. Mixing them skews results: a brand's own "
              "captions are always upbeat.")
GROUPS = {"Brand": "entity", "Source": "source", "Month": "month", "Voice": "voice"}

c1, c2, c3 = st.columns([2, 2, 1])
voice = c1.segmented_control("Voice", ["Audience", "Brand", "Press", "All"],
                             default="Audience", help=VOICE_HELP) or "Audience"
group_label = c2.segmented_control("Compare by", list(GROUPS), default="Brand") or "Brand"
hide_small = c3.toggle(f"Hide groups under {ui.MIN_GROUP_ROWS}", True,
                       help="Groups with very few records produce unreliable word clouds, "
                            "sentiment and topic shares.")

df = base if voice == "All" else base[base["voice"] == voice]
group_by = GROUPS[group_label]
gdf, gcol = ingest.add_group_column(df, group_by)
hidden = ui.small_groups(gdf, gcol) if hide_small else []
if hidden:
    gdf = gdf[~gdf[gcol].astype(str).isin(hidden)]
    st.caption(f"Hidden (fewer than {ui.MIN_GROUP_ROWS} records): {', '.join(hidden)}")
if gdf.empty:
    st.info("No records for this voice and filter combination.")
    st.stop()

text_col = "clean_text" if "clean_text" in gdf.columns else "text"
tokens_col = "clean_text_tokens" if "clean_text_tokens" in gdf.columns else None
st.caption(f"{len(gdf):,} records across {gdf[gcol].nunique()} groups")

acfg = st.session_state.setdefault("analysis_config", {})
acfg.update({"voice": voice, "group_by": group_by, "filters": {
    k: (str(v) if not isinstance(v, list) else v) for k, v in ui.active_filters().items()}})
view_key = (st.session_state.corpus_fp, repr(ui.active_filters()), voice, group_by,
            tuple(hidden), st.session_state.get("preprocess_config") is not None)

tab_wc, tab_sent, tab_topic = st.tabs(["☁️ Word Cloud", "😊 Sentiment", "🧩 Topics"])


@st.cache_resource(show_spinner="Drawing word clouds …", max_entries=16)
def _wordclouds(key, colormap: str, max_words: int, _df, _gcol, _text_col, _tokens_col):
    return wcv.wordclouds_by_group(_df, _gcol, text_col=_text_col, tokens_col=_tokens_col,
                                   colormap=colormap, max_words=max_words)


# --------------------------------------------------------------------------- #
with tab_wc:
    w1, w2 = st.columns(2)
    colormap = w1.selectbox("Colours", ["viridis", "plasma", "cividis", "magma",
                                        "Blues", "Greens", "tab10"])
    max_words = w2.slider("Max words", 50, 400, 200, step=25)
    acfg["wordcloud"] = {"colormap": colormap, "max_words": max_words}
    try:
        figs = dict(_wordclouds(view_key, colormap, max_words, gdf, gcol, text_col, tokens_col))
        st.markdown("**All selected groups**")
        st.pyplot(figs.pop("__aggregate__"))
        items = list(figs.items())
        for start in range(0, len(items), 3):
            cols = st.columns(3)
            for col, (name, fig) in zip(cols, items[start:start + 3]):
                with col:
                    st.caption(name)
                    st.pyplot(fig)
    except ImportError as exc:
        st.warning(str(exc))

# --------------------------------------------------------------------------- #
with tab_sent:
    methods = list(ui.SENTIMENT_METHODS)
    current = st.session_state.get("sentiment_method", "vader")
    method = st.radio("Model", methods, index=methods.index(current), horizontal=True,
                      format_func=ui.SENTIMENT_METHODS.get,
                      help="Fast handles English and common Hinglish words. The "
                           "multilingual model is slower and downloads ~1 GB on first use.")
    st.session_state.sentiment_method = method
    acfg["sentiment"] = {"method": method}
    try:
        scores = ui.sentiment(method)
    except (ImportError, OSError) as exc:
        st.warning(str(exc))
    else:
        scored = gdf.drop(columns=[c for c in ("sent_score", "sent_label") if c in gdf.columns]) \
            .merge(scores[["id", "sent_score", "sent_label"]], on="id", how="left")
        summary = sentiment_mod.sentiment_summary(scored, group_by=gcol)
        summary["group"] = summary["group"].replace({"__aggregate__": "All selected"})
        summary = summary.rename(columns={"group": group_label, "n": "Records",
                                          "mean_score": "Mean score", "pct_positive": "% positive",
                                          "pct_neutral": "% neutral", "pct_negative": "% negative"})
        st.dataframe(summary, width="stretch", hide_index=True)
        s1, s2 = st.columns(2)
        s1.plotly_chart(sentiment_mod.plot_sentiment_by_group(scored, group_by=gcol),
                        width="stretch")
        s2.plotly_chart(sentiment_mod.plot_label_breakdown(scored, group_by=gcol),
                        width="stretch")
        with st.expander("Most negative records"):
            neg = scored.sort_values("sent_score").head(15)
            st.dataframe(neg[[gcol, "source", "date", "text", "sent_score"]]
                         .rename(columns={gcol: group_label}),
                         width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
with tab_topic:
    TOPIC_METHODS = {"guided_nmf": "Business categories (guided)", "lda": "Discovered (LDA)",
                     "nmf": "Discovered (NMF)", "bertopic": "Discovered (BERTopic)"}
    t1, t2 = st.columns([3, 2])
    tmethod = t1.radio("Topics", list(TOPIC_METHODS), horizontal=True,
                       format_func=TOPIC_METHODS.get,
                       help="Business categories anchors topics to named themes (fit & "
                            "returns, sustainability, bridal …) so results map to decisions. "
                            "Discovered methods find whatever clusters the text forms.")
    n_top_words = t2.slider("Words per topic", 5, 20, 10)

    seed_topics = tm.DEFAULT_SEED_TOPICS
    num_topics, min_topic_size = 6, 10
    if tmethod == "guided_nmf":
        with st.expander("Edit categories"):
            seed_df = pd.DataFrame([{"category": k, "seed_words": ", ".join(v)}
                                    for k, v in tm.DEFAULT_SEED_TOPICS.items()])
            edited = st.data_editor(seed_df, num_rows="dynamic", width="stretch",
                                    key="seed_topics_editor", hide_index=True)
            seed_topics = {
                str(r["category"]).strip(): [w.strip() for w in str(r["seed_words"]).split(",")
                                             if w.strip()]
                for _, r in edited.iterrows() if str(r["category"]).strip()}
    else:
        a1, a2 = st.columns(2)
        num_topics = a1.slider("Number of topics", 2, 20, 6)
        if tmethod == "bertopic":
            min_topic_size = a2.slider("Minimum topic size", 2, 50, 10)

    acfg["topics"] = {"method": tmethod, "num_topics": num_topics,
                      "min_topic_size": min_topic_size, "n_top_words": n_top_words,
                      "seed_topics": seed_topics if tmethod == "guided_nmf" else None}

    b1, b2, _ = st.columns([1, 1.4, 3])
    run_single = b1.button("Find topics", type="primary", key="run_topic")
    run_compare = b2.button("Compare with LDA", key="run_compare",
                            help="Fits discovered (LDA) and business-category topics side "
                                 "by side with a coherence score for each.")

    if run_compare:
        try:
            cmp = tm.compare_topic_methods(
                gdf, methods=("lda", "guided_nmf"), text_col=text_col,
                num_topics=num_topics, seed_topics=seed_topics, n_top_words=n_top_words)
        except (ImportError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.dataframe(cmp, width="stretch", hide_index=True)
            st.caption("Higher coherence means each topic's words appear together more "
                       "consistently.")

    if run_single:
        try:
            with st.spinner("Finding topics …"):
                res = tm.fit_topics(gdf, method=tmethod, text_col=text_col,
                                    num_topics=num_topics, min_topic_size=min_topic_size,
                                    n_top_words=n_top_words, seed_topics=seed_topics)
        except ImportError as exc:
            st.warning(str(exc))
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state.topic_result = res
            st.session_state.topic_view = {"gdf": gdf, "gcol": gcol, "label": group_label}

    res = st.session_state.get("topic_result")
    view = st.session_state.get("topic_view")
    if res is not None and view is not None:
        st.dataframe(tm.topic_table(res), width="stretch", hide_index=True)
        if res.coherence is not None and res.coherence == res.coherence:
            st.metric("Coherence (higher is better)", round(res.coherence, 3))
        share = tm.topic_share_by_group(view["gdf"], res, group_by=view["gcol"])
        st.markdown(f"**Topic share by {view['label'].lower()}**")
        st.plotly_chart(tm.plot_topic_heatmap(share, title=""), width="stretch")
        with st.expander("Table"):
            st.dataframe(share.round(3), width="stretch")
        idm = tm.plot_intertopic_distance(res)
        if idm is not None:
            with st.expander("Topic map"):
                st.plotly_chart(idm, width="stretch")
