"""Topic modelling (LDA / NMF / BERTopic) with competitor-benchmark outputs.

No Streamlit code. Notebook use::

    from src.topic_modeling import fit_topics, topic_share_by_group, plot_topic_heatmap
    res = fit_topics(clean, method="nmf", num_topics=6)
    share = topic_share_by_group(clean, res, group_by="entity")
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BERTOPIC_HINT = (
    "BERTopic is required for this method: `pip install bertopic` "
    "(it also pulls sentence-transformers, umap-learn and hdbscan)."
)

# Domain-seeded categories for D2C fashion brand content — used by
# ``method="guided_nmf"``. Covers the category-specific drivers this
# project's real findings have actually surfaced (fit/returns, greenwashing/
# authenticity controversy, bridal/festive, pricing, service, craft) rather
# than generic placeholders.
DEFAULT_SEED_TOPICS: dict[str, list[str]] = {
    "sizing_fit_returns": ["size", "fit", "return", "exchange", "small", "large",
                           "tight", "loose", "refund", "measurement", "uneven"],
    "sustainability_craft": ["sustainable", "handloom", "artisan", "craft",
                             "organic", "weave", "eco", "heritage", "traditional",
                             "weaver"],
    "bridal_festive": ["bridal", "wedding", "lehenga", "sherwani", "festive",
                       "couture", "groom", "bride", "celebration", "saree"],
    "pricing_value": ["price", "expensive", "worth", "cost", "affordable",
                      "value", "discount", "budget", "lakh"],
    "customer_service": ["service", "staff", "delivery", "shipping", "support",
                         "response", "complaint", "experience", "store"],
    "authenticity_controversy": ["copy", "plagiarism", "original", "inspired",
                                 "stolen", "controversy", "greenwash", "creative"],
}


@dataclass
class TopicResult:
    """Backend-agnostic container for a fitted topic model."""
    method: str
    doc_topic: np.ndarray                # (n_docs, n_topics), row-normalised
    topic_terms: list[list[str]]
    topic_labels: list[str]
    doc_ids: list
    coherence: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def n_topics(self) -> int:
        return len(self.topic_labels)


def _label(idx: int, terms: list[str]) -> str:
    return f"T{idx}: " + ", ".join(terms[:3])


def _sklearn_topics(docs, method, num_topics, n_top_words, max_features, random_state):
    from sklearn.decomposition import NMF, LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    Vectorizer = CountVectorizer if method == "lda" else TfidfVectorizer
    vec = Vectorizer(max_features=max_features, min_df=2, stop_words="english")
    X = vec.fit_transform(docs)
    if X.shape[1] == 0:
        vec = Vectorizer(max_features=max_features, min_df=1, stop_words="english")
        X = vec.fit_transform(docs)
    if X.shape[1] == 0:
        raise ValueError(
            "Vocabulary is empty after vectorising — run preprocessing first "
            "or relax the stopword / min token-length settings.")

    vocab = np.array(vec.get_feature_names_out())
    k = max(2, min(num_topics, X.shape[0]))
    if method == "lda":
        model = LatentDirichletAllocation(n_components=k, random_state=random_state,
                                          learning_method="batch")
    else:
        model = NMF(n_components=k, random_state=random_state, init="nndsvda",
                    max_iter=400)
    W = model.fit_transform(X)
    H = model.components_
    doc_topic = W / W.sum(axis=1, keepdims=True).clip(min=1e-12)
    topic_terms = [list(vocab[np.argsort(row)[::-1][:n_top_words]]) for row in H]
    return doc_topic, topic_terms, H, vocab, list(docs)


def _guided_nmf_topics(docs, seed_topics: dict[str, list[str]], n_top_words: int,
                       max_features: int, random_state: int, seed_weight: float,
                       n_iter: int = 200):
    """Seeded/guided NMF: each topic is anchored to a named business category
    by its seed words. A plain "seed the initial matrix, then run ordinary
    NMF to convergence" approach doesn't actually hold — over hundreds of
    unconstrained multiplicative-update iterations minimizing reconstruction
    error, the optimizer freely drifts away from the seeded values, so the
    guidance gets washed out by the time it converges (confirmed empirically
    while building this: results were identical with and without seeding).

    So this implements the multiplicative-update rule directly (the same
    update NMF itself uses for Frobenius loss:
    ``W *= (X Hᵀ) / (W H Hᵀ)``, ``H *= (Wᵀ X) / (Wᵀ W H)``) and **re-anchors
    every seeded (topic, word) cell to stay at least ``effective_weight``
    after every iteration** — the seed genuinely persists through
    convergence, which is what "guided" is supposed to mean, rather than
    just being a starting point.

    Unlike unseeded LDA/NMF, topic labels are the seed category names
    themselves (e.g. ``"sizing_fit_returns"``) rather than a top-3-words
    label — the model is being pointed at known business categories, not
    discovering unnamed clusters, so the label should say what it is.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(max_features=max_features, min_df=2, stop_words="english")
    X = vec.fit_transform(docs)
    if X.shape[1] == 0:
        vec = TfidfVectorizer(max_features=max_features, min_df=1, stop_words="english")
        X = vec.fit_transform(docs)
    if X.shape[1] == 0:
        raise ValueError(
            "Vocabulary is empty after vectorising — run preprocessing first "
            "or relax the stopword / min token-length settings.")

    vocab = np.array(vec.get_feature_names_out())
    vocab_index = {w: i for i, w in enumerate(vocab)}
    labels = list(seed_topics.keys())
    k = len(labels)
    Xd = np.asarray(X.todense(), dtype=float)
    n_docs, n_vocab = Xd.shape

    # TF-IDF magnitude varies a lot by corpus size/vocabulary, so a fixed
    # seed_weight would be dominant on one corpus and negligible on another.
    # Scale it relative to the actual data (the matrix's max entry) so the
    # seeded anchor is reliably strong regardless of corpus scale.
    x_scale = float(Xd.max()) if Xd.size else 1.0
    effective_weight = seed_weight * max(x_scale, 1e-6)

    rng = np.random.RandomState(random_state)
    H = rng.uniform(0.01, 0.1, size=(k, n_vocab)) * x_scale
    seed_mask = np.zeros((k, n_vocab), dtype=bool)
    for row, label in enumerate(labels):
        for word in seed_topics[label]:
            if word in vocab_index:
                seed_mask[row, vocab_index[word]] = True
    H[seed_mask] = effective_weight
    W = rng.uniform(0.01, 0.1, size=(n_docs, k))

    eps = 1e-10
    for _ in range(n_iter):
        W *= (Xd @ H.T) / (W @ H @ H.T + eps)
        H *= (W.T @ Xd) / (W.T @ W @ H + eps)
        H[seed_mask] = np.maximum(H[seed_mask], effective_weight)

    doc_topic = W / W.sum(axis=1, keepdims=True).clip(min=1e-12)
    topic_terms = [list(vocab[np.argsort(row)[::-1][:n_top_words]]) for row in H]
    return doc_topic, topic_terms, H, vocab, list(docs), labels


def _umass_coherence(topic_terms: list[list[str]], docs: list[str],
                     vocab: np.ndarray) -> float:
    """UMass coherence without gensim: mean over topics of
    ``sum_{i<j} log((D(w_i, w_j) + 1) / D(w_j))`` on a binary doc-term matrix."""
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(vocabulary=list(vocab))
    X = (cv.fit_transform(docs) > 0).astype(int).toarray()
    dfreq = X.sum(axis=0)
    index = {w: i for i, w in enumerate(vocab)}
    topic_scores: list[float] = []
    for terms in topic_terms:
        ids = [index[w] for w in terms if w in index]
        pair_scores: list[float] = []
        for a in range(1, len(ids)):
            for b in range(a):
                i, j = ids[a], ids[b]
                co = int(np.sum(X[:, i] & X[:, j]))
                denom = dfreq[j] if dfreq[j] else 1
                pair_scores.append(float(np.log((co + 1.0) / denom)))
        if pair_scores:
            topic_scores.append(float(np.mean(pair_scores)))
    return float(np.mean(topic_scores)) if topic_scores else float("nan")


def _bertopic_topics(docs, num_topics, min_topic_size, n_top_words, embedding_model):
    try:
        from bertopic import BERTopic
    except ImportError as exc:
        raise ImportError(BERTOPIC_HINT) from exc

    kwargs = dict(min_topic_size=max(2, min_topic_size),
                  calculate_probabilities=True, verbose=False)
    if embedding_model:
        kwargs["embedding_model"] = embedding_model
    if num_topics:
        kwargs["nr_topics"] = int(num_topics)

    model = BERTopic(**kwargs)
    topics, probs = model.fit_transform(list(docs))
    topic_ids = [t for t in sorted(model.get_topics()) if t != -1]
    topic_terms = [[w for w, _ in model.get_topic(t)][:n_top_words] for t in topic_ids]

    if (probs is not None and getattr(probs, "ndim", 1) == 2
            and probs.shape[1] == len(topic_ids)):
        doc_topic = np.asarray(probs, dtype=float)
    else:
        doc_topic = np.zeros((len(docs), max(1, len(topic_ids))))
        pos = {t: i for i, t in enumerate(topic_ids)}
        for r, t in enumerate(topics):
            if t in pos:
                doc_topic[r, pos[t]] = 1.0
    doc_topic = doc_topic / doc_topic.sum(axis=1, keepdims=True).clip(min=1e-12)
    return doc_topic, topic_terms, model, topic_ids


def fit_topics(df: pd.DataFrame, method: str = "lda", text_col: str = "clean_text",
               num_topics: int = 6, min_topic_size: int = 10, n_top_words: int = 10,
               max_features: int = 1000, random_state: int = 42,
               embedding_model=None, seed_topics: dict[str, list[str]] | None = None,
               seed_weight: float = 10.0) -> TopicResult:
    """Fit a topic model and return a :class:`TopicResult`.

    ``method`` is ``"lda"``, ``"nmf"``, ``"guided_nmf"`` or ``"bertopic"``.
    ``num_topics`` maps to ``n_components`` (LDA/NMF) or ``nr_topics``
    (BERTopic); ``min_topic_size`` is BERTopic-only. UMass coherence is
    computed for LDA/NMF/guided_nmf.

    ``method="guided_nmf"`` is the domain-seeded counterpart to plain LDA/NMF
    (see :func:`_guided_nmf_topics`) — topics are anchored to named business
    categories via ``seed_topics`` (defaults to :data:`DEFAULT_SEED_TOPICS`,
    tailored to D2C fashion category drivers) instead of being purely
    data-driven, letting you compare "what the data clusters into on its
    own" against "how well the data organizes around categories we already
    care about" — exactly the plain-vs-guided comparison a domain expert
    would want to see side by side (see :func:`compare_topic_methods`).
    ``num_topics`` is ignored for ``guided_nmf`` — the topic count is fixed
    by ``len(seed_topics)``.
    """
    if text_col not in df.columns:
        raise KeyError(f"text_col {text_col!r} not in {list(df.columns)}")
    docs = df[text_col].fillna("").astype(str).tolist()
    doc_ids = df["id"].tolist() if "id" in df.columns else list(df.index)

    if method in ("lda", "nmf"):
        doc_topic, topic_terms, H, vocab, used_docs = _sklearn_topics(
            docs, method, num_topics, n_top_words, max_features, random_state)
        labels = [_label(i, terms) for i, terms in enumerate(topic_terms)]
        try:
            coherence = _umass_coherence(topic_terms, used_docs, vocab)
        except Exception:
            coherence = None
        sizes = np.bincount(doc_topic.argmax(axis=1), minlength=len(labels))
        extra = {
            "topic_term_matrix": H / H.sum(axis=1, keepdims=True).clip(min=1e-12),
            "topic_sizes": sizes,
        }
        return TopicResult(method, doc_topic, topic_terms, labels, doc_ids,
                           coherence, extra)

    if method == "guided_nmf":
        seed_topics = seed_topics or DEFAULT_SEED_TOPICS
        doc_topic, topic_terms, H, vocab, used_docs, labels = _guided_nmf_topics(
            docs, seed_topics, n_top_words, max_features, random_state, seed_weight)
        try:
            coherence = _umass_coherence(topic_terms, used_docs, vocab)
        except Exception:
            coherence = None
        sizes = np.bincount(doc_topic.argmax(axis=1), minlength=len(labels))
        extra = {
            "topic_term_matrix": H / H.sum(axis=1, keepdims=True).clip(min=1e-12),
            "topic_sizes": sizes, "seed_topics": seed_topics,
        }
        return TopicResult("guided_nmf", doc_topic, topic_terms, labels, doc_ids,
                           coherence, extra)

    if method == "bertopic":
        doc_topic, topic_terms, model, topic_ids = _bertopic_topics(
            docs, num_topics, min_topic_size, n_top_words, embedding_model)
        labels = [_label(t, terms) for t, terms in zip(topic_ids, topic_terms)]
        return TopicResult("bertopic", doc_topic, topic_terms, labels, doc_ids,
                           None, {"model": model, "topic_ids": topic_ids})

    raise ValueError("method must be lda | nmf | guided_nmf | bertopic")


def compare_topic_methods(df: pd.DataFrame, *, methods: tuple[str, ...] = ("lda", "guided_nmf"),
                          text_col: str = "clean_text", num_topics: int = 6,
                          seed_topics: dict[str, list[str]] | None = None,
                          n_top_words: int = 10, max_features: int = 1000,
                          random_state: int = 42) -> pd.DataFrame:
    """Fit each method in ``methods`` and return one row per method —
    coherence and a topic preview, side by side. This is the plain-LDA-vs-
    guided-topic-modelling comparison: run both, put the results next to
    each other, and let the numbers (and the topic previews) speak for
    themselves rather than asserting one is better."""
    rows = []
    for m in methods:
        res = fit_topics(df, method=m, text_col=text_col, num_topics=num_topics,
                         n_top_words=n_top_words, max_features=max_features,
                         random_state=random_state, seed_topics=seed_topics)
        preview = "; ".join(f"{lab} [{', '.join(terms[:5])}]"
                            for lab, terms in zip(res.topic_labels, res.topic_terms))
        rows.append({"method": m, "n_topics": res.n_topics,
                    "coherence": res.coherence, "topics_preview": preview})
    return pd.DataFrame(rows)


def assign_dominant_topic(df: pd.DataFrame, result: TopicResult) -> pd.DataFrame:
    """Add ``dominant_topic_id``, ``dominant_topic`` (label) and ``topic_prob``.

    Row order of *df* must match the order passed to :func:`fit_topics`.
    """
    if len(df) != len(result.doc_topic):
        raise ValueError("df length does not match the fitted document-topic matrix")
    out = df.copy()
    dom = result.doc_topic.argmax(axis=1)
    out["dominant_topic_id"] = dom
    out["dominant_topic"] = [result.topic_labels[i] for i in dom]
    out["topic_prob"] = result.doc_topic.max(axis=1)
    return out


def topic_share_by_group(df: pd.DataFrame, result: TopicResult,
                         group_by: str = "entity",
                         mode: str = "dominant") -> pd.DataFrame:
    """Topic-share matrix (rows = group, cols = topic) — the competitor
    benchmark output.

    ``mode="dominant"`` : fraction of a group's docs whose dominant topic is T.
    ``mode="weight"``   : mean topic weight within the group (row-normalised).
    """
    if group_by not in df.columns:
        raise KeyError(f"group_by {group_by!r} not in {list(df.columns)}")
    if mode == "weight":
        weights = pd.DataFrame(result.doc_topic, columns=result.topic_labels,
                               index=df.index).copy()
        weights[group_by] = df[group_by].values
        mat = weights.groupby(group_by).mean()
        return mat.div(mat.sum(axis=1).clip(lower=1e-12), axis=0)
    tmp = assign_dominant_topic(df, result)
    mat = pd.crosstab(tmp[group_by], tmp["dominant_topic"], normalize="index")
    return mat.reindex(columns=result.topic_labels, fill_value=0.0)


def plot_topic_heatmap(share_df: pd.DataFrame,
                       title: str = "Topic share by group"):
    """Plotly heatmap of a :func:`topic_share_by_group` matrix."""
    import plotly.express as px

    fig = px.imshow(share_df, text_auto=".2f", aspect="auto",
                    color_continuous_scale="Blues", title=title)
    fig.update_xaxes(tickangle=45)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def topic_table(result: TopicResult) -> pd.DataFrame:
    """One row per topic: id, label, document count, full top-term list."""
    counts = pd.Series(result.doc_topic.argmax(axis=1)).value_counts().to_dict()
    return pd.DataFrame([
        {"topic_id": i, "label": lab, "n_docs": int(counts.get(i, 0)),
         "top_terms": ", ".join(terms)}
        for i, (lab, terms) in enumerate(zip(result.topic_labels, result.topic_terms))
    ])


def plot_intertopic_distance(result: TopicResult):
    """Intertopic-distance map: BERTopic uses its native ``visualize_topics``;
    LDA/NMF get a 2-D PCA of the topic-term distributions (bubble size = topic
    size). Returns a Plotly figure or ``None`` if it cannot be built."""
    if result.method == "bertopic":
        model = result.extra.get("model")
        try:
            return model.visualize_topics()
        except Exception:
            return None

    T = result.extra.get("topic_term_matrix")
    if T is None or len(T) < 2:
        return None
    try:
        import plotly.express as px
        from sklearn.decomposition import PCA

        coords = PCA(n_components=2, random_state=0).fit_transform(np.asarray(T))
        sizes = np.asarray(result.extra.get("topic_sizes", np.ones(len(coords))),
                           dtype=float) + 1.0
        fig = px.scatter(x=coords[:, 0], y=coords[:, 1], size=sizes,
                         text=result.topic_labels,
                         title="Intertopic distance map (PCA of topic-term vectors)")
        fig.update_traces(textposition="top center")
        fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        return fig
    except Exception:
        return None
