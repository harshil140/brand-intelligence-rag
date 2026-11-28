"""Engagement — which kinds of posts do better than a brand's usual.

Thin UI wrapper over ``src.engagement``: OLS on the brands' own Instagram
posts, reporting coefficients, p-values and feature importance.
"""
from __future__ import annotations

import numpy as np
import streamlit as st

import ui

from src import engagement as eng

ui.setup("Engagement", "📈",
         "Which kinds of posts get more likes than a brand's usual, based on the brands' "
         "own Instagram posts.")
ui.filter_note()
corpus = ui.corpus()

ok, reason = eng.has_engagement_data(corpus)
if not ok:
    st.info(reason)
    st.stop()

# ---- inputs from other pages ------------------------------------------------ #
sent_df = ui.sentiment()
topic_res = st.session_state.get("topic_result")
topic_map = None
if topic_res is not None:
    dom = np.asarray(topic_res.doc_topic).argmax(axis=1)
    topic_map = {topic_res.doc_ids[k]: topic_res.topic_labels[dom[k]] for k in range(len(dom))}
post_dynamics = st.session_state.get("post_dynamics")
composition = st.session_state.get("composition_features")

features = eng.build_engagement_features(
    corpus, sentiment=sent_df, dominant_topic=topic_map,
    post_dynamics=post_dynamics, composition=composition)

TARGETS = {"rel_log_likes": "Likes vs. the brand's typical post",
           "log1p_likes": "Raw likes (log)"}
LABELS = {
    "sent_score": "Caption sentiment", "caption_length": "Caption length",
    "word_count": "Word count", "hashtag_count": "Hashtags", "mention_count": "Mentions",
    "alignment_score": "Caption–image match", "brand_identity_alignment": "On-brand look",
    "post_to_post_similarity": "Similarity to previous post", "img_brightness": "Brightness",
    "img_contrast": "Contrast", "img_saturation": "Saturation",
    "img_colorfulness": "Colourfulness", "img_symmetry": "Symmetry",
    "dominant_topic": "Topic", "post_type": "Post type",
    "is_paid_partnership": "Paid partnership", "entity": "Brand", "entity_role": "Brand role",
}

available = []
for col in eng.NUMERIC_PREDICTORS:
    if col in features.columns and features[col].notna().sum() >= eng.MIN_OBS \
            and features[col].nunique(dropna=True) > 1:
        available.append(col)
for col in eng.CATEGORICAL_PREDICTORS:
    if col in features.columns and features[col].astype(str).replace(
            {"nan": "", "None": ""}).str.len().gt(0).sum() >= eng.MIN_OBS \
            and features[col].astype(str).nunique() > 1:
        available.append(col)

with st.sidebar:
    st.markdown("**Model**")
    target = st.radio("Outcome", list(TARGETS), format_func=TARGETS.get,
                      help="Relative likes remove audience size (Sabyasachi's typical post "
                           "gets ~8x Ritu Kumar's), so results describe content, not which "
                           "brand posted.")
    brand_cols = {"entity", "entity_role"}
    default = [c for c in available if not (target == "rel_log_likes" and c in brand_cols)]
    chosen = st.multiselect("Predictors", available, default=default,
                            format_func=lambda c: LABELS.get(c, c))
    standardize = st.checkbox("Standardise numeric predictors", True)
    imp_kind = st.radio("Rank predictors by", ["abs_t", "abs_coef"], horizontal=True,
                        format_func={"abs_t": "confidence", "abs_coef": "effect size"}.get)

missing = []
if topic_map is None:
    missing.append("topics (run Analysis → Topics with Voice = Brand)")
if post_dynamics is None:
    missing.append("on-brand look (Embedding Space → Post consistency)")
if composition is None:
    missing.append("image composition (Embedding Space → Advanced)")
st.caption(f"{int(features[target].notna().sum()):,} posts. "
           + ("Optional predictors not included yet: " + "; ".join(missing) + "."
              if missing else ""))

if st.button("Fit model", type="primary"):
    try:
        result = eng.fit_engagement_model(features, target=target,
                                          predictors=chosen or None, standardize=standardize)
    except (ValueError, KeyError) as exc:
        st.error(str(exc))
        st.stop()
    st.session_state.engagement_result = result
    st.session_state.engagement_config = {
        "predictors": chosen or list(available), "standardize": standardize,
        "importance_metric": imp_kind, "target": target, "sources": list(eng.POST_SOURCES)}

result = st.session_state.get("engagement_result")
if result is None:
    st.info("Choose predictors in the sidebar and fit the model.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("R²", f"{result.r2:.3f}")
m2.metric("Adjusted R²", f"{result.adj_r2:.3f}")
m3.metric("Model p-value", f"{result.f_pvalue:.3g}")
m4.metric("Posts", f"{result.n_obs:,}")
if result.target == "rel_log_likes":
    st.caption("A coefficient of 0.10 means roughly 10% more likes than the brand's typical post.")

left, right = st.columns(2)
left.plotly_chart(eng.plot_coefficients(result), width="stretch")
imp = eng.feature_importance(result, kind=imp_kind)
right.plotly_chart(eng.plot_feature_importance(imp), width="stretch")
with st.expander("Coefficients"):
    st.dataframe(result.coef_table.round(4), width="stretch")
if result.reference_levels:
    st.caption("Compared against: " + ", ".join(
        f"{LABELS.get(k, k)} = {v}" for k, v in result.reference_levels.items()))
if result.dropped:
    st.caption("Dropped (no variation or too few values): "
               + ", ".join(LABELS.get(c, c) for c in result.dropped))
for note in result.notes:
    st.caption(note)
