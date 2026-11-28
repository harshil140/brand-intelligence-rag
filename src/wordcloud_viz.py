"""Word-frequency tables and word-cloud figures (matplotlib). No Streamlit code.

Notebook use::

    from src.wordcloud_viz import token_frequencies, generate_wordcloud
    fig = generate_wordcloud(token_frequencies(clean, tokens_col="clean_text_tokens"))
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

WORDCLOUD_HINT = "The `wordcloud` package is required: `pip install wordcloud`."


def token_frequencies(df: pd.DataFrame, text_col: str = "clean_text",
                      tokens_col: str | None = None,
                      top_n: int | None = None) -> dict[str, int]:
    """Count token frequencies over a corpus slice.

    Prefers a pre-tokenised list column (``tokens_col``); otherwise
    whitespace-splits ``text_col``.
    """
    counter: Counter = Counter()
    if tokens_col and tokens_col in df.columns:
        for toks in df[tokens_col].dropna():
            counter.update(toks)
    else:
        for txt in df[text_col].fillna("").astype(str):
            counter.update(txt.split())
    counter.pop("", None)
    if top_n:
        return dict(counter.most_common(top_n))
    return dict(counter)


def generate_wordcloud(freqs, *, width: int = 800, height: int = 400,
                       background_color: str = "white", colormap: str = "viridis",
                       max_words: int = 200):
    """Return a matplotlib ``Figure`` with a word cloud built from a
    ``{term: weight}`` mapping or a raw text string."""
    try:
        from wordcloud import WordCloud
    except ImportError as exc:
        raise ImportError(WORDCLOUD_HINT) from exc
    import matplotlib.pyplot as plt

    wc = WordCloud(width=width, height=height, background_color=background_color,
                   colormap=colormap, max_words=max_words)
    if isinstance(freqs, str):
        wc = wc.generate(freqs or "empty")
    else:
        wc = wc.generate_from_frequencies(dict(freqs) or {"empty": 1})

    fig, ax = plt.subplots(figsize=(width / 100, height / 100))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)
    return fig


def wordclouds_by_group(df: pd.DataFrame, group_col: str,
                        text_col: str = "clean_text", tokens_col: str | None = None,
                        **wc_kwargs) -> dict[str, object]:
    """One word-cloud ``Figure`` per group, plus an ``"__aggregate__"`` entry."""
    figs: dict[str, object] = {}
    for grp, sub in df.groupby(group_col):
        figs[str(grp)] = generate_wordcloud(
            token_frequencies(sub, text_col, tokens_col), **wc_kwargs)
    figs["__aggregate__"] = generate_wordcloud(
        token_frequencies(df, text_col, tokens_col), **wc_kwargs)
    return figs


def top_terms_by_group(df: pd.DataFrame, group_col: str,
                       text_col: str = "clean_text", tokens_col: str | None = None,
                       top_n: int = 15) -> pd.DataFrame:
    """Long-format table of the ``top_n`` terms per group (for tables / bars)."""
    rows: list[dict] = []
    for grp, sub in df.groupby(group_col):
        for term, cnt in token_frequencies(sub, text_col, tokens_col, top_n).items():
            rows.append({group_col: str(grp), "term": term, "count": cnt})
    return pd.DataFrame(rows)
