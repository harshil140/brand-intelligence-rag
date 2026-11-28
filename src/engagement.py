"""Engagement modelling — what drives Instagram likes?

Pure functions, no Streamlit. Regresses ``log1p(likes)`` on content and context
features (sentiment score, dominant topic, caption length, hashtag count, post
type, paid-partnership flag, entity) with OLS, and reports coefficients,
p-values and a feature-importance ranking.

Inference (standard errors, t, p, F) is computed directly with numpy + scipy,
so no extra dependency is needed. If you want a richer summary in a notebook,
the same design matrix can be handed to ``statsmodels.OLS``.

If the corpus has no usable ``likes`` column, :func:`has_engagement_data`
returns ``(False, reason)`` and the caller should skip — nothing here raises on
missing engagement columns.

Notebook use::

    from src.engagement import build_engagement_features, fit_engagement_model, feature_importance
    feats = build_engagement_features(corpus, sentiment=scored, dominant_topic=topic_map)
    res = fit_engagement_model(feats)
    res.coef_table            # coef / std_err / t / p_value / ci_low / ci_high
    feature_importance(res)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIN_OBS = 12

NUMERIC_PREDICTORS: tuple[str, ...] = (
    "sent_score", "caption_length", "word_count", "hashtag_count", "mention_count",
    "alignment_score", "brand_identity_alignment", "post_to_post_similarity",
    "img_brightness", "img_contrast", "img_saturation", "img_colorfulness",
    "img_symmetry",
)
CATEGORICAL_PREDICTORS: tuple[str, ...] = (
    "dominant_topic", "post_type", "is_paid_partnership", "entity", "entity_role",
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _meta_get(meta_json, *keys):
    """Case-insensitive lookup inside a ``meta_json`` string."""
    try:
        obj = json.loads(meta_json) if isinstance(meta_json, str) and meta_json.strip() else {}
    except (ValueError, TypeError):
        obj = {}
    low = {str(k).lower(): v for k, v in obj.items()}
    for key in keys:
        if key.lower() in low:
            return low[key.lower()]
    return None


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y", "t"}:
        return True
    if s in {"false", "0", "no", "n", "f", ""}:
        return False
    return np.nan


def _paid_partnership_flag(meta_json):
    """``isPaidPartnership`` when present; otherwise a populated
    ``sponsors/0/id`` or ``sponsors/0/username`` (real Apify Instagram
    exports carry sponsorship this way instead)."""
    direct = _as_bool(_meta_get(meta_json, "isPaidPartnership",
                                "is_paid_partnership", "paidPartnership"))
    if isinstance(direct, bool):
        return direct
    sponsor = _meta_get(meta_json, "sponsors/0/id", "sponsors/0/username")
    if sponsor is not None and str(sponsor).strip():
        return True
    return direct


POST_SOURCES: tuple[str, ...] = ("instagram_post",)


def _posts_only(df: pd.DataFrame, sources) -> pd.DataFrame:
    if sources and "source" in df.columns:
        return df[df["source"].isin(sources)]
    return df


def has_engagement_data(df: pd.DataFrame, min_obs: int = MIN_OBS,
                        sources=POST_SOURCES) -> tuple[bool, str]:
    """Return ``(ok, reason)``. Engagement modelling needs a ``likes`` column
    with enough non-null, non-constant values on the brand's own posts
    (comment likes are a different scale and are excluded)."""
    df = _posts_only(df, sources)
    if "likes" not in df.columns:
        return False, "No `likes` column in the corpus — engagement modelling skipped."
    likes = pd.to_numeric(df["likes"], errors="coerce")
    n = int(likes.notna().sum())
    if n < min_obs:
        return False, (f"Only {n} rows have a numeric `likes` value "
                       f"(need ≥ {min_obs}) — engagement modelling skipped.")
    if likes.dropna().nunique() < 3:
        return False, "`likes` has no variation to model — engagement modelling skipped."
    return True, f"{n} posts with engagement data."


# --------------------------------------------------------------------------- #
# feature construction
# --------------------------------------------------------------------------- #
def build_engagement_features(df: pd.DataFrame, sentiment: pd.DataFrame | None = None,
                              dominant_topic=None, text_col: str = "text",
                              post_dynamics: pd.DataFrame | None = None,
                              composition: pd.DataFrame | None = None,
                              sources=POST_SOURCES) -> pd.DataFrame:
    """Assemble the modelling table from a corpus frame.

    Only rows whose ``source`` is in ``sources`` are used (default: the
    brand's own Instagram posts — comment likes are a different scale and
    would make the model mostly learn "post vs comment"). Pass
    ``sources=None`` to use every row.

    Targets: ``log1p_likes`` (raw) and ``rel_log_likes`` = ``log1p(likes)``
    minus the brand's median ``log1p(likes)``, i.e. how a post did relative
    to that brand's typical post. The relative target removes audience size
    (e.g. Sabyasachi's median post gets ~8x Ritu Kumar's), so coefficients
    describe content, not which brand posted it.

    Parameters
    ----------
    df : corpus DataFrame (needs at least ``likes``; uses ``text``, ``meta_json``,
        ``modality``, ``entity``, ``entity_role`` when present). If ``df``
        already carries an ``alignment_score`` column (from
        :func:`src.vision.enrich_corpus_captions`), it is read straight
        through.
    sentiment : optional frame with ``id`` + ``sent_score`` (e.g. the output of
        :func:`src.sentiment.score_sentiment`), joined on ``id``.
    dominant_topic : optional ``id -> topic label`` mapping / Series.
    post_dynamics : optional frame with ``id`` + ``brand_identity_alignment``
        / ``post_to_post_similarity`` (from
        :func:`src.embeddings.post_dynamics_features`), joined on ``id``.
    composition : optional frame with ``id`` + ``img_*`` columns (from
        :func:`src.vision.corpus_composition_features`), joined on ``id``.
    """
    df = _posts_only(df, sources)
    out = pd.DataFrame(index=df.index)
    out["id"] = df["id"].values if "id" in df.columns else df.index
    likes = pd.to_numeric(df.get("likes"), errors="coerce")
    out["likes"] = likes
    out["log1p_likes"] = np.log1p(likes.clip(lower=0))
    brand = df.get("entity", pd.Series("unknown", index=df.index)).astype(str)
    out["rel_log_likes"] = out["log1p_likes"] - out["log1p_likes"].groupby(brand).transform("median")
    out["comments"] = pd.to_numeric(df.get("comments"), errors="coerce")

    text = df.get(text_col, pd.Series("", index=df.index)).fillna("").astype(str)
    out["caption_length"] = text.str.len()
    out["word_count"] = text.str.split().apply(len)
    out["hashtag_count"] = text.str.count(r"#\w+")
    out["mention_count"] = text.str.count(r"@\w+")

    meta = df.get("meta_json", pd.Series("{}", index=df.index)).fillna("{}")
    ptype = meta.apply(lambda m: _meta_get(m, "type", "productType"))
    modality = df.get("modality", pd.Series("unknown", index=df.index))
    out["post_type"] = (ptype.where(ptype.notna(), modality)
                        .astype(str).str.lower()
                        .replace({"none": "unknown", "": "unknown", "nan": "unknown"}))
    out["is_paid_partnership"] = meta.apply(_paid_partnership_flag)

    out["entity"] = df.get("entity", pd.Series("unknown", index=df.index)).astype(str)
    out["entity_role"] = df.get("entity_role", pd.Series("unknown", index=df.index)).astype(str)

    if (sentiment is not None and "id" in sentiment.columns
            and "sent_score" in sentiment.columns):
        out["sent_score"] = out["id"].map(sentiment.set_index("id")["sent_score"])
    if dominant_topic is not None:
        dmap = dominant_topic if isinstance(dominant_topic, dict) else dict(dominant_topic)
        out["dominant_topic"] = out["id"].map(dmap)
    if "alignment_score" in df.columns:
        out["alignment_score"] = pd.to_numeric(df["alignment_score"], errors="coerce").values

    for extra, cols in ((post_dynamics, ("brand_identity_alignment", "post_to_post_similarity")),
                       (composition, ("img_brightness", "img_contrast", "img_saturation",
                                      "img_colorfulness", "img_symmetry"))):
        if extra is not None and "id" in extra.columns:
            indexed = extra.set_index("id")
            for col in cols:
                if col in indexed.columns:
                    out[col] = out["id"].map(indexed[col])

    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# OLS
# --------------------------------------------------------------------------- #
@dataclass
class EngagementResult:
    """Fitted engagement model + inference."""
    coef_table: pd.DataFrame            # index=term; coef/std_err/t/p_value/ci_low/ci_high
    r2: float
    adj_r2: float
    f_stat: float
    f_pvalue: float
    n_obs: int
    df_model: int
    df_resid: int
    target: str
    standardized: bool
    reference_levels: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    fitted: np.ndarray | None = None
    residuals: np.ndarray | None = None


def _ols(X: np.ndarray, y: np.ndarray) -> dict:
    from scipy import stats

    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    dof = max(n - k, 1)
    sigma2 = float(resid @ resid) / dof
    se = np.sqrt(np.maximum(np.diag(sigma2 * XtX_inv), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    p = 2 * stats.t.sf(np.abs(t), dof)
    ci = stats.t.ppf(0.975, dof) * se

    ss_tot = float(((y - y.mean()) ** 2).sum())
    ss_res = float((resid ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    adj_r2 = 1 - (1 - r2) * (n - 1) / dof if ss_tot > 0 else float("nan")
    df_model = max(k - 1, 1)
    f_stat = (((ss_tot - ss_res) / df_model) / (ss_res / dof)
              if ss_res > 0 and ss_tot > 0 else float("nan"))
    f_p = float(stats.f.sf(f_stat, df_model, dof)) if np.isfinite(f_stat) else float("nan")
    return dict(beta=beta, se=se, t=t, p=p, ci=ci, resid=resid, fitted=X @ beta,
                r2=r2, adj_r2=adj_r2, f=f_stat, f_p=f_p, df_model=df_model, df_resid=dof)


def fit_engagement_model(features: pd.DataFrame, target: str = "log1p_likes",
                         predictors: list[str] | None = None,
                         standardize: bool = True) -> EngagementResult:
    """OLS of *target* on the chosen predictors.

    Numeric predictors are median-imputed and (by default) z-scored so their
    coefficients are comparable; categoricals are one-hot encoded with the first
    level (alphabetical) as the reference. Constant / all-missing predictors are
    dropped and recorded in ``result.dropped``.
    """
    if target not in features.columns:
        raise KeyError(f"target {target!r} not in features")
    data = features.copy()
    notes: list[str] = []
    dropped: list[str] = []

    want = list(predictors) if predictors else list(NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS)
    avail_num = [c for c in want if c in NUMERIC_PREDICTORS and c in data.columns]
    avail_cat = [c for c in want if c in CATEGORICAL_PREDICTORS and c in data.columns]

    y_full = pd.to_numeric(data[target], errors="coerce")
    mask = y_full.notna()

    num_used: list[str] = []
    for c in avail_num:
        col = pd.to_numeric(data[c], errors="coerce")
        data[c] = col
        sub = col[mask]
        if sub.notna().sum() == 0:
            dropped.append(f"{c} (all missing)")
            continue
        if sub.isna().any():
            med = float(sub.median())
            data.loc[mask & col.isna(), c] = med
            notes.append(f"{c}: {int(sub.isna().sum())} missing filled with median {med:.3g}")
        if data.loc[mask, c].nunique() < 2:
            dropped.append(f"{c} (constant)")
            continue
        num_used.append(c)

    cat_used: list[str] = []
    cat_clean: dict[str, pd.Series] = {}
    for c in avail_cat:
        col = (data.loc[mask, c].astype(str)
               .replace({"nan": "unknown", "None": "unknown", "": "unknown"}))
        if col.nunique() < 2:
            dropped.append(f"{c} (single level)")
            continue
        cat_used.append(c)
        cat_clean[c] = col

    y = y_full[mask].to_numpy(dtype=float)
    if len(y) < MIN_OBS:
        raise ValueError(f"Only {len(y)} usable rows after cleaning (need ≥ {MIN_OBS}).")

    frame = data.loc[mask, num_used].copy()
    for c in cat_used:
        frame[c] = cat_clean[c]
    if standardize and num_used:
        std = frame[num_used].std(ddof=0).replace(0, 1.0)
        frame[num_used] = (frame[num_used] - frame[num_used].mean()) / std

    design = pd.DataFrame(index=frame.index)
    for c in num_used:
        design[c] = frame[c].astype(float)
    ref_levels: dict = {}
    for c in cat_used:
        ref_levels[c] = sorted(frame[c].astype(str).unique())[0]
        design = pd.concat(
            [design, pd.get_dummies(frame[c], prefix=c, drop_first=True, dtype=float)],
            axis=1)

    if design.shape[1] == 0:
        raise ValueError("No usable predictors after cleaning — nothing to regress on.")

    X = np.column_stack([np.ones(len(design)), design.to_numpy(dtype=float)])
    terms = ["(intercept)"] + list(design.columns)
    if X.shape[0] <= X.shape[1]:
        notes.append(f"⚠️ n_obs ({X.shape[0]}) ≤ n_params ({X.shape[1]}); estimates "
                     "are unstable — drop some predictors (e.g. entity fixed effects).")

    res = _ols(X, y)
    coef_table = pd.DataFrame({
        "coef": res["beta"], "std_err": res["se"], "t": res["t"],
        "p_value": res["p"],
        "ci_low": res["beta"] - res["ci"], "ci_high": res["beta"] + res["ci"],
    }, index=terms)

    return EngagementResult(
        coef_table=coef_table, r2=res["r2"], adj_r2=res["adj_r2"], f_stat=res["f"],
        f_pvalue=res["f_p"], n_obs=int(X.shape[0]), df_model=res["df_model"],
        df_resid=res["df_resid"], target=target,
        standardized=bool(standardize and num_used), reference_levels=ref_levels,
        dropped=dropped, notes=notes, fitted=res["fitted"], residuals=res["resid"])


def feature_importance(result: EngagementResult, kind: str = "abs_t") -> pd.DataFrame:
    """Rank predictors (intercept excluded). ``kind`` = ``abs_t`` (default) or
    ``abs_coef`` (interpretable when the model was standardised)."""
    tbl = result.coef_table.drop(index="(intercept)", errors="ignore")
    metric = tbl["t"].abs() if kind == "abs_t" else tbl["coef"].abs()
    out = pd.DataFrame({
        "term": tbl.index,
        "importance": metric.to_numpy(),
        "coef": tbl["coef"].to_numpy(),
        "direction": np.where(tbl["coef"].to_numpy() >= 0, "increases likes",
                              "decreases likes"),
        "p_value": tbl["p_value"].to_numpy(),
        "significant_5pct": tbl["p_value"].to_numpy() < 0.05,
    })
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# figures (plotly)
# --------------------------------------------------------------------------- #
def plot_coefficients(result: EngagementResult, alpha: float = 0.05):
    """Horizontal coefficient plot with 95% CIs, coloured by significance."""
    import plotly.graph_objects as go

    tbl = result.coef_table.drop(index="(intercept)", errors="ignore")
    sig = (tbl["p_value"] < alpha).to_numpy()
    fig = go.Figure(go.Bar(
        y=list(tbl.index), x=tbl["coef"].to_numpy(), orientation="h",
        marker_color=np.where(sig, "#1f77b4", "#c7c7c7"),
        error_x=dict(type="data", symmetric=False,
                     array=(tbl["ci_high"] - tbl["coef"]).to_numpy(),
                     arrayminus=(tbl["coef"] - tbl["ci_low"]).to_numpy()),
        hovertext=[f"p={p:.3g}" for p in tbl["p_value"]]))
    fig.add_vline(x=0, line_dash="dot", line_color="black")
    fig.update_layout(
        title=f"OLS coefficients on {result.target} "
              f"({'standardised numeric' if result.standardized else 'raw'})",
        xaxis_title="coefficient (Δ log1p likes)",
        margin=dict(l=10, r=10, t=40, b=10))
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15):
    """Horizontal bar of |t| (or |coef|) importance, coloured by direction."""
    import plotly.express as px

    d = importance_df.head(top_n).iloc[::-1]
    fig = px.bar(d, x="importance", y="term", orientation="h", color="direction",
                 color_discrete_map={"increases likes": "#2ca02c",
                                     "decreases likes": "#d62728"},
                 title="Feature importance (|t-statistic|)")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), yaxis_title="")
    return fig
