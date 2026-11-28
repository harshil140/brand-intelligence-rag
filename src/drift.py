"""Drift / anomaly detection over time.

No Streamlit code. Two independent methods:

**Primary — embedding drift.** Average content embedding per group per period
(weekly by default), cosine similarity between consecutive periods. A period
is flagged when its similarity is unusually low for that group's own history
(:func:`flag_unusual`), then checked against the other groups in the same
period (:func:`diagnose_against_peers`) — brand-specific vs. category-wide.

**Secondary — scalar metric drift.** A cheaper rolling z-score over a plain
numeric column (``likes``, ``comments``, ``sent_score``) — no embeddings
required.

Notebook use::

    from src.drift import (daily_avg_embeddings, consecutive_drift, flag_unusual,
                           diagnose_against_peers)
    weekly = daily_avg_embeddings(vecs, df, group_col="entity", freq="W")
    dd = flag_unusual(consecutive_drift(weekly, group_col="entity"))
    diagnosed = diagnose_against_peers(dd, dd[dd["is_anomaly"]])
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import embeddings as emb

DEFAULT_SIMILARITY_THRESHOLD = 0.5
DEFAULT_Z_THRESHOLD = 2.0


# --------------------------------------------------------------------------- #
# primary: embedding drift
# --------------------------------------------------------------------------- #
def daily_avg_embeddings(vecs: np.ndarray, df: pd.DataFrame, *, date_col: str = "date",
                         group_col: str = "entity", freq: str = "D") -> pd.DataFrame:
    """Average embedding per ``(group_col, period)`` bucket, L2-renormalised
    (same renormalise pattern as :func:`src.embeddings.compute_centroids`).

    ``vecs`` must be row-aligned with ``df`` (e.g. ``result.minilm[result.ok]``
    paired with ``result.df[result.ok]``). Returns one row per non-empty
    bucket: ``group_col``, ``period`` (bucket start timestamp), ``n_posts``,
    ``embedding`` (the averaged vector).
    """
    d = df[[group_col, date_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d["_row"] = np.arange(len(df))
    d = d.dropna(subset=[date_col])
    if d.empty:
        return pd.DataFrame(columns=[group_col, "period", "n_posts", "embedding"])
    d["period"] = d[date_col].dt.to_period(freq).dt.to_timestamp()

    vecs = np.asarray(vecs)
    rows = []
    for (g, p), sub in d.groupby([group_col, "period"]):
        idxs = sub["_row"].to_numpy()
        avg = emb._l2(np.mean(vecs[idxs], axis=0))[0]
        rows.append({group_col: g, "period": p, "n_posts": len(idxs), "embedding": avg})
    return pd.DataFrame(rows)


def consecutive_drift(daily_df: pd.DataFrame, *, group_col: str = "entity",
                      threshold: float = DEFAULT_SIMILARITY_THRESHOLD) -> pd.DataFrame:
    """Cosine similarity between each period's average embedding and the
    previous *populated* period's, per group. ``is_anomaly = similarity <
    threshold``. A group's first period has no prior — ``NaN``, never
    flagged."""
    out = daily_df.sort_values([group_col, "period"]).reset_index(drop=True)
    out["prev_period"] = pd.NaT
    out["similarity"] = np.nan
    for _, idx in out.groupby(group_col).groups.items():
        idx = list(idx)
        for pos in range(1, len(idx)):
            i, prev_i = idx[pos], idx[pos - 1]
            out.at[i, "similarity"] = float(np.dot(out.at[prev_i, "embedding"],
                                                    out.at[i, "embedding"]))
            out.at[i, "prev_period"] = out.at[prev_i, "period"]
    out["is_anomaly"] = (out["similarity"] < threshold).fillna(False)
    return out


def flag_unusual(drift_df: pd.DataFrame, *, group_col: str = "entity",
                 z_thresh: float = DEFAULT_Z_THRESHOLD, min_periods: int = 6,
                 min_posts: int = 2) -> pd.DataFrame:
    """Re-flag a :func:`consecutive_drift` table relative to each group's own
    history: a period is anomalous when its similarity sits ``z_thresh``
    robust standard deviations (median / MAD) below that group's usual
    period-to-period similarity. A fixed threshold can't fit every brand —
    some naturally vary more week to week than others. Groups with fewer than
    ``min_periods`` periods are never flagged, and neither are periods with
    fewer than ``min_posts`` posts: a one-post week just reflects that single
    post, not a change in the brand's content. Adds ``z_score``."""
    out = drift_df.copy()

    def _robust_z(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        return (s - med) / mad if mad and mad > 0 else s * 0.0

    out["z_score"] = out.groupby(group_col)["similarity"].transform(_robust_z)
    n = out.groupby(group_col)["similarity"].transform("count")
    enough = out["n_posts"] >= min_posts if "n_posts" in out.columns else True
    out["is_anomaly"] = ((out["z_score"] <= -z_thresh) & (n >= min_periods) & enough).fillna(False)
    return out


def diagnose_against_peers(drift_df: pd.DataFrame, flagged: pd.DataFrame, *,
                           group_col: str = "entity") -> pd.DataFrame:
    """For each flagged ``(group, period)``, check whether the *other* groups
    also shifted in that same period. Adds ``peers_flagged``, ``peers_total``
    and a plain-English ``diagnosis``: brand-specific vs. category-wide (a
    season, a festival, a news event affecting everyone)."""
    out = flagged.copy()
    if out.empty:
        for col, dtype in (("peers_flagged", int), ("peers_total", int), ("diagnosis", str)):
            out[col] = pd.Series(dtype=dtype)
        return out
    peers_flagged, peers_total, diagnosis = [], [], []
    for _, row in out.iterrows():
        same = drift_df[(drift_df["period"] == row["period"])
                        & (drift_df[group_col] != row[group_col])
                        & drift_df["similarity"].notna()]
        k, n = int(same["is_anomaly"].sum()), len(same)
        peers_flagged.append(k)
        peers_total.append(n)
        name = row[group_col]
        if n and k / n >= 0.5:
            diagnosis.append(f"{k} of {n} other brands also shifted that period — looks "
                             "category-wide (a season, festival or shared news event).")
        elif k:
            diagnosis.append(f"{name} shifted; {k} of {n} other brands did too — partly shared.")
        else:
            diagnosis.append(f"Only {name} shifted that period — brand-specific "
                             "(a new campaign, collection or change of direction).")
    out["peers_flagged"], out["peers_total"], out["diagnosis"] = (
        peers_flagged, peers_total, diagnosis)
    return out


def plot_drift(daily_df: pd.DataFrame, *, group_col: str = "entity",
              title: str = "Content drift (consecutive-period embedding similarity)"):
    """Plotly line of consecutive-period similarity per group, flagged points
    marked."""
    import plotly.express as px
    import plotly.graph_objects as go

    fig = px.line(daily_df, x="period", y="similarity", color=group_col, markers=True,
                 title=title, labels={group_col: "brand" if group_col == "entity" else group_col})
    anomalies = daily_df[daily_df.get("is_anomaly", False) == True]  # noqa: E712
    if len(anomalies):
        fig.add_trace(go.Scatter(x=anomalies["period"], y=anomalies["similarity"],
                                 mode="markers", marker=dict(size=14, color="red", symbol="x"),
                                 name="flagged"))
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10),
                      yaxis_title="cosine similarity vs. previous period")
    return fig


def anomaly_table(flagged: pd.DataFrame, *, group_col: str = "entity") -> pd.DataFrame:
    """Flagged rows (optionally three-level-diagnosed), sorted by lowest
    similarity first."""
    cols = [c for c in (group_col, "period", "n_posts", "similarity", "focal_similarity",
                        "industry_similarity", "diagnosis") if c in flagged.columns]
    out = flagged[cols]
    return out.sort_values("similarity") if "similarity" in out.columns else out


def drilldown_posts(df: pd.DataFrame, flagged: pd.DataFrame, *, group_col: str = "entity",
                    date_col: str = "date", freq: str = "D") -> pd.DataFrame:
    """Corpus rows falling on a flagged ``(group_col, period)``."""
    if flagged.empty:
        return df.iloc[0:0]
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d["period"] = d[date_col].dt.to_period(freq).dt.to_timestamp()
    keys = set(zip(flagged[group_col], flagged["period"]))
    mask = [(r[group_col], r["period"]) in keys for _, r in d.iterrows()]
    return d[mask]


# --------------------------------------------------------------------------- #
# secondary: scalar metric drift (cheap, no embeddings needed)
# --------------------------------------------------------------------------- #
def compute_timeseries(df: pd.DataFrame, *, date_col: str = "date",
                       group_by: str = "entity", freq: str = "D",
                       value_col: str = "likes", agg: str = "mean") -> pd.DataFrame:
    """Resample ``value_col`` per ``(group_by, period)``. Undated rows are
    dropped; the count dropped is on ``result.attrs["n_dropped"]``."""
    d = df[[group_by, date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    n_dropped = int(d[date_col].isna().sum())
    d = d.dropna(subset=[date_col])
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d["period"] = d[date_col].dt.to_period(freq).dt.to_timestamp()
    out = d.groupby([group_by, "period"], as_index=False)[value_col].agg(agg)
    out.attrs["n_dropped"] = n_dropped
    return out


def detect_scalar_anomalies(ts_df: pd.DataFrame, *, group_col: str = "entity",
                            value_col: str = "likes", window: int = 7,
                            z_thresh: float = DEFAULT_Z_THRESHOLD,
                            min_periods: int = 3) -> pd.DataFrame:
    """Trailing rolling mean/std per group (shifted so a point never scores
    against itself); ``is_anomaly = |z_score| >= z_thresh``. Divide-by-zero
    guarded to ``NaN``/not-flagged rather than raising."""
    out = ts_df.sort_values([group_col, "period"]).reset_index(drop=True)
    grp = out.groupby(group_col)[value_col]
    out["rolling_mean"] = grp.transform(
        lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean())
    out["rolling_std"] = grp.transform(
        lambda s: s.shift(1).rolling(window, min_periods=min_periods).std())
    with np.errstate(divide="ignore", invalid="ignore"):
        out["z_score"] = ((out[value_col] - out["rolling_mean"])
                          / out["rolling_std"].replace(0, np.nan))
    out["is_anomaly"] = (out["z_score"].abs() >= z_thresh).fillna(False)
    return out


def plot_scalar_drift(ts_df: pd.DataFrame, *, group_col: str = "entity",
                      value_col: str = "likes", title: str | None = None):
    """Plotly line of ``value_col`` over time per group, flagged points
    marked."""
    import plotly.express as px
    import plotly.graph_objects as go

    fig = px.line(ts_df, x="period", y=value_col, color=group_col, markers=True,
                 title=title or f"{value_col} over time")
    anomalies = ts_df[ts_df.get("is_anomaly", False) == True]  # noqa: E712
    if len(anomalies):
        fig.add_trace(go.Scatter(x=anomalies["period"], y=anomalies[value_col],
                                 mode="markers", marker=dict(size=14, color="red", symbol="x"),
                                 name="flagged"))
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig
