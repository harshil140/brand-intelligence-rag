"""Sentiment scoring (VADER / TextBlob / transformer) and grouped summaries.

No Streamlit code. Notebook use::

    from src.sentiment import score_sentiment, sentiment_summary
    scored = score_sentiment(corpus, method="vader")
    sentiment_summary(scored, group_by="entity")
"""
from __future__ import annotations

import json

import pandas as pd

TEXTBLOB_HINT = "TextBlob is required: `pip install textblob`."
TRANSFORMER_HINT = (
    "transformers + torch are required for the transformer model. Install with "
    "`pip install transformers torch` (first run downloads the model)."
)
TRANSFORMER_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
MULTILINGUAL_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# Romanised Hindi/Hinglish words VADER doesn't know (VADER scale: -4..+4).
# Indian audience comments mix these freely with English.
HINGLISH_LEXICON: dict[str, float] = {
    # negative
    "ghatiya": -3.0, "ghatia": -3.0, "bekar": -2.5, "bekaar": -2.5, "bakwas": -2.5,
    "bakwaas": -2.5, "barbaad": -2.5, "barbad": -2.5, "bura": -2.0, "buri": -2.0,
    "bure": -2.0, "kharab": -2.5, "kharaab": -2.5, "faltu": -2.0, "fuzool": -2.0,
    "dhokha": -3.0, "dhoka": -3.0, "dhokebaaz": -3.0, "chor": -2.5, "chori": -2.0,
    "wahiyat": -3.0, "ganda": -2.0, "gandi": -2.0, "nakli": -2.5, "nakal": -1.5,
    "mehenga": -1.0, "mehnga": -1.0, "mehngi": -1.0, "loot": -2.5, "lootna": -2.5,
    "sharam": -2.0, "sharmnaak": -3.0, "besharam": -2.5, "ghamand": -1.5,
    "pareshan": -2.0, "pareshaan": -2.0, "dukh": -2.0, "dukhi": -2.0, "gussa": -2.0,
    "tatti": -3.0, "bekaar": -2.5, "sasta": -0.5, "fake": -2.0,
    # positive
    "accha": 2.0, "acha": 2.0, "achha": 2.0, "achchha": 2.0, "achi": 2.0, "acchi": 2.0,
    "badhiya": 2.5, "badiya": 2.5, "sundar": 2.5, "khoobsurat": 3.0, "khubsurat": 3.0,
    "mast": 2.0, "zabardast": 3.0, "jabardast": 3.0, "kamaal": 3.0, "pyaara": 2.5,
    "pyara": 2.5, "pyari": 2.5, "pyaari": 2.5, "shandaar": 3.0, "shandar": 3.0,
    "lajawab": 3.0, "lajawaab": 3.0, "behtareen": 3.0, "behtreen": 3.0, "umda": 2.5,
    "gazab": 2.5, "ghazab": 2.5, "waah": 2.0, "wah": 2.0, "shabash": 2.5,
    "shukriya": 1.5, "dhanyavad": 1.5, "sukoon": 2.0, "khush": 2.0, "khushi": 2.0,
    "pasand": 1.5, "divya": 1.5, "ekdum": 0.5, "kadak": 2.0,
}
HINGLISH_BOOSTERS = ("bahut", "bohot", "bohat", "bahot", "bahu", "ekdam", "kaafi", "kafi", "itna", "itni")

_POS_CUT = 0.05
_NEG_CUT = -0.05


def _label(score: float) -> str:
    if score > _POS_CUT:
        return "positive"
    if score < _NEG_CUT:
        return "negative"
    return "neutral"


def _vader_scores(texts: list[str]) -> list[tuple[float, dict]]:
    from src.preprocess import ensure_nltk

    ensure_nltk("vader_lexicon")
    from nltk.sentiment import SentimentIntensityAnalyzer

    sia = SentimentIntensityAnalyzer()
    sia.lexicon.update(HINGLISH_LEXICON)
    constants = getattr(sia, "constants", None)
    if constants is not None:
        boosters = getattr(constants, "BOOSTER_DICT", None)
        if isinstance(boosters, dict):
            incr = getattr(constants, "B_INCR", 0.293)
            boosters.update({w: incr for w in HINGLISH_BOOSTERS})
    out: list[tuple[float, dict]] = []
    for t in texts:
        scores = sia.polarity_scores(t or "")
        out.append((scores["compound"], scores))
    return out


def _textblob_scores(texts: list[str]) -> list[tuple[float, dict]]:
    try:
        from textblob import TextBlob
    except ImportError as exc:
        raise ImportError(TEXTBLOB_HINT) from exc
    out: list[tuple[float, dict]] = []
    for t in texts:
        s = TextBlob(t or "").sentiment
        out.append((float(s.polarity),
                    {"polarity": float(s.polarity),
                     "subjectivity": float(s.subjectivity)}))
    return out


def build_transformer_pipeline(model: str = TRANSFORMER_MODEL):
    """Create a HuggingFace sentiment pipeline, or raise with an install hint.

    Callers (e.g. the Streamlit page) should wrap this in their own cache.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(TRANSFORMER_HINT) from exc
    return pipeline("sentiment-analysis", model=model, truncation=True)


def _transformer_scores(texts: list[str], pipe, batch_size: int,
                        model: str = TRANSFORMER_MODEL) -> list[tuple[float, dict]]:
    """Signed score = P(positive) − P(negative); works for 2-class (SST-2)
    and 3-class (negative/neutral/positive) models."""
    if pipe is None:
        pipe = build_transformer_pipeline(model)
    clean = [t if isinstance(t, str) and t.strip() else "n/a" for t in texts]
    out: list[tuple[float, dict]] = []
    for i in range(0, len(clean), batch_size):
        for res in pipe(clean[i:i + batch_size], batch_size=batch_size, top_k=None):
            probs = {str(r["label"]).lower(): float(r["score"]) for r in res}
            pos = sum(v for k, v in probs.items() if k.startswith("pos") or k == "label_2")
            neg = sum(v for k, v in probs.items() if k.startswith("neg") or k == "label_0")
            out.append((pos - neg, probs))
    return out


def score_sentiment(df: pd.DataFrame, method: str = "vader",
                    text_col: str = "text", pipeline=None,
                    batch_size: int = 32) -> pd.DataFrame:
    """Add ``sent_method``, ``sent_score`` (-1..1), ``sent_label`` and
    ``sent_detail`` (JSON) columns.

    ``method`` is one of ``{"vader", "textblob", "transformer", "multilingual"}``.
    ``vader`` includes a Hinglish vocabulary (see :data:`HINGLISH_LEXICON`);
    ``multilingual`` uses an XLM-RoBERTa model trained on tweets in 8
    languages including Hindi (first run downloads ~1 GB). The input frame is
    copied; all existing columns are preserved.
    """
    if text_col not in df.columns:
        raise KeyError(f"text_col {text_col!r} not in {list(df.columns)}")
    texts = df[text_col].fillna("").astype(str).tolist()

    if method == "vader":
        scored = _vader_scores(texts)
    elif method == "textblob":
        scored = _textblob_scores(texts)
    elif method == "transformer":
        scored = _transformer_scores(texts, pipeline, batch_size)
    elif method == "multilingual":
        scored = _transformer_scores(texts, pipeline, batch_size, model=MULTILINGUAL_MODEL)
    else:
        raise ValueError("method must be vader | textblob | transformer | multilingual")

    out = df.copy()
    out["sent_method"] = method
    out["sent_score"] = [s for s, _ in scored]
    out["sent_label"] = [_label(s) for s, _ in scored]
    out["sent_detail"] = [json.dumps(d, default=str) for _, d in scored]
    return out


def sentiment_summary(df: pd.DataFrame, group_by: str | None = None,
                      score_col: str = "sent_score",
                      label_col: str = "sent_label") -> pd.DataFrame:
    """Per-group mean score and positive/neutral/negative share, plus an
    ``__aggregate__`` row."""
    def _agg(sub: pd.DataFrame, name: str) -> dict:
        n = len(sub)
        return {
            "group": name, "n": n,
            "mean_score": round(float(sub[score_col].mean()), 4) if n else float("nan"),
            "pct_positive": round((sub[label_col] == "positive").mean() * 100, 1) if n else 0.0,
            "pct_neutral": round((sub[label_col] == "neutral").mean() * 100, 1) if n else 0.0,
            "pct_negative": round((sub[label_col] == "negative").mean() * 100, 1) if n else 0.0,
        }

    rows = [_agg(df, "__aggregate__")]
    if group_by and group_by in df.columns:
        for grp, sub in df.groupby(group_by):
            rows.append(_agg(sub, str(grp)))
    return pd.DataFrame(rows)


def _display(col: str) -> str:
    return {"entity": "brand", "_group": "month", "entity_role": "role"}.get(col, col)


def plot_sentiment_by_group(df: pd.DataFrame, group_by: str | None = None,
                            score_col: str = "sent_score"):
    """Plotly bar of mean sentiment per group (histogram if ungrouped)."""
    import plotly.express as px

    if group_by and group_by in df.columns:
        name = _display(group_by)
        agg = df.groupby(group_by)[score_col].mean().reset_index()
        fig = px.bar(agg, x=group_by, y=score_col, color=score_col,
                     color_continuous_scale="RdYlGn", range_color=(-1, 1),
                     labels={group_by: name, score_col: "mean sentiment"},
                     title=f"Mean sentiment by {name}")
    else:
        fig = px.histogram(df, x=score_col, nbins=30, title="Sentiment distribution")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def plot_label_breakdown(df: pd.DataFrame, group_by: str | None = None,
                         label_col: str = "sent_label"):
    """Plotly stacked bar of sentiment-label counts per group."""
    import plotly.express as px

    col = group_by if (group_by and group_by in df.columns) else "sent_method"
    ct = df.groupby([col, label_col]).size().reset_index(name="count")
    fig = px.bar(ct, x=col, y="count", color=label_col, barmode="stack",
                 category_orders={label_col: ["negative", "neutral", "positive"]},
                 color_discrete_map={"negative": "#d62728", "neutral": "#9e9e9e",
                                     "positive": "#2ca02c"},
                 labels={col: _display(col), label_col: "sentiment"},
                 title=f"Sentiment labels by {_display(col)}")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig
