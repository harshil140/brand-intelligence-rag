"""Small helpers shared by the notebooks: project setup and matplotlib charts.

The analysis itself always comes from the project's own ``src`` package; this
file only draws results. Charts use matplotlib so they are stored inside the
notebook and show even when it is opened offline.
"""
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ACCENT = "#9d174d"
BRAND_COLORS = {"Anita Dongre": "#9d174d", "Sabyasachi": "#2563eb", "Raw Mango": "#d97706",
                "Ritu Kumar": "#059669", "House of Masaba": "#7c3aed"}


def setup():
    """Make the project importable no matter where Jupyter was started."""
    warnings.filterwarnings("ignore")
    here = os.getcwd()
    root = here if os.path.isdir(os.path.join(here, "src")) else os.path.abspath(os.path.join(here, ".."))
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
    pd.set_option("display.max_colwidth", 90, "display.width", 140)
    return root


def _c(name):
    return BRAND_COLORS.get(name, "#6b7280")


def bar(series, title, xlabel="", ylabel="", horizontal=False, color=ACCENT, fmt=None, figsize=(8, 3.6)):
    """Bar chart of a pandas Series (index = categories)."""
    fig, ax = plt.subplots(figsize=figsize)
    cols = [_c(i) if i in BRAND_COLORS else color for i in series.index]
    (ax.barh if horizontal else ax.bar)(series.index.astype(str), series.values, color=cols)
    if fmt:
        for i, v in enumerate(series.values):
            if horizontal:
                ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9)
            else:
                ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    plt.xticks(rotation=0 if horizontal else 20, ha="right" if not horizontal else "center")
    plt.tight_layout(); plt.show()


def stacked(df, title, figsize=(8, 3.8)):
    """Stacked bars from a crosstab (rows = bars, columns = segments)."""
    ax = df.plot(kind="bar", stacked=True, figsize=figsize, colormap="RdPu", width=0.7)
    ax.set_title(title, loc="left", fontweight="bold"); ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right"); ax.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.show()


def lines(df, title, ylabel="", figsize=(9, 3.6)):
    """Line chart, one line per column, brand colours."""
    fig, ax = plt.subplots(figsize=figsize)
    for col in df.columns:
        ax.plot(df.index, df[col], label=col, color=_c(col), lw=1.8)
    ax.set_title(title, loc="left", fontweight="bold"); ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8, ncol=3); plt.tight_layout(); plt.show()


def boxes(data, title, ylabel="", log=False, figsize=(8, 3.8)):
    """Box plot; ``data`` is a dict {label: values}."""
    fig, ax = plt.subplots(figsize=figsize)
    labels = list(data)
    bp = ax.boxplot([data[k] for k in labels], patch_artist=True, showfliers=False)
    for patch, k in zip(bp["boxes"], labels):
        patch.set_facecolor(_c(k)); patch.set_alpha(0.55)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    if log:
        ax.set_yscale("log")
    ax.set_title(title, loc="left", fontweight="bold"); ax.set_ylabel(ylabel)
    plt.tight_layout(); plt.show()


def heat(df, title, fmt="{:.2f}", cmap="Reds", vmin=None, vmax=None, figsize=(6.4, 4.6)):
    """Annotated heatmap of a DataFrame."""
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(df.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns, rotation=30, ha="right")
    ax.set_yticks(range(df.shape[0])); ax.set_yticklabels(df.index)
    ax.grid(False)
    mid = (np.nanmax(df.values) + np.nanmin(df.values)) / 2
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                    color="white" if v > mid else "#1f2937")
    ax.set_title(title, loc="left", fontweight="bold"); fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout(); plt.show()


def coef_plot(coef_table, title, top=None):
    """Horizontal coefficient chart with 95% confidence intervals."""
    t = coef_table.drop(index=[i for i in coef_table.index if str(i).lower() in ("const", "intercept")],
                        errors="ignore").copy()
    t = t.reindex(t["coef"].abs().sort_values().index)
    if top:
        t = t.tail(top)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.42 * len(t) + 1)))
    colors = np.where(t["p_value"] < 0.05, ACCENT, "#9ca3af")
    ax.barh(t.index.astype(str), t["coef"], color=colors, xerr=[t["coef"] - t["ci_low"], t["ci_high"] - t["coef"]],
            error_kw={"ecolor": "#374151", "lw": 1})
    ax.axvline(0, color="#374151", lw=0.8)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("effect on relative log-likes (dark = significant at 5%)")
    plt.tight_layout(); plt.show()


def drift_plot(dd, title, figsize=(10, 3.8)):
    """Consecutive-period similarity per brand, flagged periods marked with x."""
    fig, ax = plt.subplots(figsize=figsize)
    for brand, sub in dd.groupby("entity"):
        sub = sub.sort_values("period")
        ax.plot(sub["period"], sub["similarity"], color=_c(brand), lw=1.4, alpha=0.9, label=brand)
    fl = dd[dd["is_anomaly"]]
    ax.scatter(fl["period"], fl["similarity"], marker="x", s=70, color="#dc2626", zorder=5, label="flagged")
    ax.set_ylabel("similarity to previous week"); ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=3); plt.tight_layout(); plt.show()


def scatter2d(coords, labels, title, figsize=(7.5, 5.2)):
    """2-D map of embeddings coloured by brand, with a star at each brand's centre."""
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=figsize)
    for b in pd.unique(labels):
        m = labels == b
        ax.scatter(coords[m, 0], coords[m, 1], s=12, alpha=0.6, color=_c(b), label=b)
    for b in pd.unique(labels):
        m = labels == b
        ax.scatter(*coords[m].mean(axis=0), marker="*", s=260, color=_c(b), edgecolor="black", zorder=5)
    ax.set_title(title, loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([]); plt.tight_layout(); plt.show()


def image_grid(paths, titles, ncols=5, size=2.3):
    """Grid of local images."""
    n = len(paths); nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.45))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, p, t in zip(np.atleast_1d(axes).ravel(), paths, titles):
        ax.imshow(Image.open(p).convert("RGB")); ax.set_title(t, fontsize=8)
    plt.tight_layout(); plt.show()
