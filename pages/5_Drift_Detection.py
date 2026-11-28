"""Drift Detection — when a brand's content, engagement or sentiment shifts.

Thin UI wrapper over ``src.drift``:

* **Content drift** — average content embedding per brand per period,
  similarity between consecutive periods, flagged when unusually low for that
  brand, and checked against the other brands (brand-specific vs.
  category-wide).
* **Metric drift** — rolling z-score over likes (posts), comments (posts) or
  customer sentiment.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ui

from src import drift
from src import embeddings as emb

ui.setup("Drift Detection", "📉",
         "Spot periods where a brand's content or engagement shifts sharply, and whether "
         "it's just that brand or the whole category.")
ui.filter_note()

PERIODS = {"W": "Week", "M": "Month", "D": "Day"}
corpus = ui.corpus()

tab_embed, tab_scalar = st.tabs(["🧭 Content drift", "📊 Engagement & sentiment drift"])

# --------------------------------------------------------------------------- #
with tab_embed:
    result = st.session_state.get("embeddings")
    if result is None:
        st.info("Needs embeddings — recompute them in Embedding Space (the data changed).")
    else:
        c1, c2, c3, c4 = st.columns(4)
        basis = c1.selectbox("Based on", ["Brand posts", "Audience", "Everything"],
                             help="Brand posts tracks each brand's own positioning. "
                                  "Audience tracks what people say about it.")
        freq = c2.selectbox("Period", list(PERIODS), format_func=PERIODS.get,
                            help="Most brands post about once a day, so daily periods mostly "
                                 "compare one post with the next. Weekly is the default.")
        sensitivity = c3.slider("Flag when unusual by", 1.0, 4.0, 2.0, 0.25,
                                help="A period is flagged when its change from the previous "
                                     "period is this many standard deviations larger than "
                                     "is normal for that brand. Lower = more flags. Weeks "
                                     "with a single post are never flagged.")
        space = c4.selectbox("Space", ["Text (MiniLM)", "Image + text (CLIP)"])
        use_clip = space.startswith("Image")

        sel = ui.mask(result.df) & result.df["emb_ok"]
        if basis == "Brand posts":
            sel = sel & result.df["source"].eq("instagram_post")
        elif basis == "Audience":
            sel = sel & result.df["voice"].eq("Audience")
        sel = sel.to_numpy(dtype=bool, copy=True)
        sub = emb.EmbeddingResult(
            df=result.df[sel].reset_index(drop=True), clip=result.clip[sel],
            minilm=result.minilm[sel], clip_model=result.clip_model,
            text_model=result.text_model, dim_clip=result.dim_clip, dim_text=result.dim_text)
        vecs = sub.clip if use_clip else sub.minilm
        periods = drift.daily_avg_embeddings(vecs, sub.df, group_col="entity", freq=freq)
        if periods.empty:
            st.info("No dated records to compute drift from.")
        else:
            dd = drift.flag_unusual(drift.consecutive_drift(periods, group_col="entity"),
                                    group_col="entity", z_thresh=sensitivity)
            st.plotly_chart(drift.plot_drift(dd, group_col="entity", title=""),
                            width="stretch")
            flagged = dd[dd["is_anomaly"]]
            st.subheader(f"Flagged periods — {len(flagged)}")
            if flagged.empty:
                st.success("Nothing flagged at this threshold.")
            else:
                diagnosed = drift.diagnose_against_peers(dd, flagged, group_col="entity")
                for _, row in diagnosed.sort_values("z_score").head(10).iterrows():
                    st.markdown(f"**{row['entity']} · {PERIODS[freq].lower()} of "
                                f"{row['period']:%d %b %Y}** (similarity {row['similarity']:.2f}) "
                                f"— {row['diagnosis']}")
                with st.expander("Table"):
                    tbl = diagnosed[["entity", "period", "n_posts", "similarity", "z_score",
                                     "peers_flagged", "peers_total", "diagnosis"]].copy()
                    tbl["period"] = pd.to_datetime(tbl["period"]).dt.strftime("%d %b %Y")
                    st.dataframe(tbl.round(3).rename(columns={"entity": "brand",
                                                              "n_posts": "records"}),
                                 width="stretch", hide_index=True)
                with st.expander("The records behind the flagged periods"):
                    posts = drift.drilldown_posts(sub.df, diagnosed, group_col="entity", freq=freq)
                    cols = [c for c in ("entity", "date", "source", "text", "likes")
                            if c in posts.columns]
                    st.dataframe(posts[cols], width="stretch", hide_index=True)
            st.session_state.drift_config = {
                "space": "clip" if use_clip else "minilm", "basis": basis,
                "freq": freq, "z_threshold": sensitivity}

# --------------------------------------------------------------------------- #
with tab_scalar:
    METRICS = {
        "likes": "Likes per post",
        "comments": "Comments per post",
        "sent_score": "Customer sentiment",
    }
    c1, c2, c3, c4 = st.columns(4)
    value_col = c1.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    freq2 = c2.selectbox("Period", list(PERIODS), format_func=PERIODS.get, key="scalar_freq")
    window = c3.slider("Rolling window (periods)", 3, 30, 6)
    z_thresh = c4.slider("Flag beyond (z-score)", 1.0, 5.0, drift.DEFAULT_Z_THRESHOLD, 0.5)

    if value_col == "sent_score":
        scores = ui.sentiment()
        work = corpus[corpus["voice"] == "Audience"].merge(
            scores[["id", "sent_score"]], on="id", how="left")
        st.caption("Sentiment of comments, Reddit and reviews (customer voice only).")
    else:
        work = corpus[corpus["source"] == "instagram_post"]
        st.caption("The brands' own Instagram posts only (comment likes are a different scale).")

    ts = drift.compute_timeseries(work, group_by="entity", freq=freq2, value_col=value_col)
    if ts.empty:
        st.info("No data for this metric and filter combination.")
    else:
        anomalies = drift.detect_scalar_anomalies(
            ts, group_col="entity", value_col=value_col, window=window, z_thresh=z_thresh)
        st.plotly_chart(drift.plot_scalar_drift(anomalies, group_col="entity",
                                                value_col=value_col),
                        width="stretch")
        flagged2 = anomalies[anomalies["is_anomaly"]]
        st.subheader(f"Flagged periods — {len(flagged2)}")
        if flagged2.empty:
            st.success("Nothing flagged at this threshold.")
        else:
            show = flagged2[["entity", "period", value_col, "rolling_mean", "z_score"]].copy()
            show["period"] = pd.to_datetime(show["period"]).dt.strftime("%d %b %Y")
            st.dataframe(show.rename(columns={"entity": "brand", value_col: METRICS[value_col],
                                              "rolling_mean": "usual level"}).round(2),
                         width="stretch", hide_index=True)
