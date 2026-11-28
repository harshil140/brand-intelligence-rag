"""Reproducible export bundle for the fashion workbench.

Pure functions, no Streamlit. From the current session this produces:

* ``corpus.csv``          — the unified corpus (plus ``preprocessed.csv`` if run)
* ``embeddings/``         — ``clip.npy`` + ``minilm.npy`` + ``embeddings_index.csv``
                            + ``embeddings_meta.json``
* ``figures/*.png``       — every figure the app can draw, at 300 dpi
                            (Plotly needs ``kaleido``; falls back to ``.html``)
* ``session_config.json`` — every parameter selected across pages 2-6

:func:`regenerate_figures` rebuilds the analysis figures from ``corpus`` +
``session_config.json`` alone. Sentiment / topic objects and the embedding
result are reused from the session when passed in, and recomputed from the
config otherwise (heavy methods — transformer sentiment, BERTopic, embeddings —
need their models and are skipped with a note if unavailable).

Notebook use::

    from src.export import collect_session_config, build_bundle
    cfg = collect_session_config({}, corpus)          # or pass a dict of params
    open("export.zip", "wb").write(build_bundle(corpus, cfg, embeddings=emb))
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone

import numpy as np


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def corpus_fingerprint(df) -> str:
    """SHA-1 over ``id`` + ``text`` — lets a reproduction verify the same corpus."""
    if df is None or len(df) == 0:
        return ""
    h = hashlib.sha1()
    for cid, txt in zip(df["id"].astype(str), df["text"].astype(str)):
        h.update(cid.encode("utf-8"))
        h.update(b"\x1f")
        h.update(txt.encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def collect_session_config(session, corpus=None, *, random_seed: int = 42) -> dict:
    """Assemble ``session_config.json`` from a Streamlit ``session_state`` (or any
    object with ``.get``) plus the corpus fingerprint."""
    get = session.get
    corpus = corpus if corpus is not None else get("corpus")
    config = {
        "app": "d2c-fashion-workbench",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": random_seed,
        "corpus": None,
        "preprocess": get("preprocess_config"),
        "analysis": get("analysis_config"),
        "embeddings": get("embedding_config"),
        "engagement": get("engagement_config"),
        "rag": get("rag_config"),
    }
    if corpus is not None and len(corpus):
        config["corpus"] = {
            "rows": int(len(corpus)),
            "sha1": corpus_fingerprint(corpus),
            "columns": list(corpus.columns),
            "by_source": {str(k): int(v) for k, v in
                          corpus["source"].value_counts().items()},
            "by_entity_role": {str(k): int(v) for k, v in
                               corpus["entity_role"].value_counts().items()},
        }
    return config


# --------------------------------------------------------------------------- #
# embeddings
# --------------------------------------------------------------------------- #
def _npy_bytes(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr))
    return buf.getvalue()


def embeddings_files(result) -> dict[str, bytes]:
    """``{filename: bytes}`` for the embedding artefacts (empty if *result* None)."""
    if result is None:
        return {}
    idx = result.df[["id", "modality", "source", "entity", "entity_role",
                     "emb_ok", "emb_source"]].copy()
    idx.insert(0, "row", range(len(idx)))
    return {
        "clip.npy": _npy_bytes(result.clip),
        "minilm.npy": _npy_bytes(result.minilm),
        "embeddings_index.csv": idx.to_csv(index=False).encode("utf-8"),
        "embeddings_meta.json": json.dumps({
            "clip_model": result.clip_model, "text_model": result.text_model,
            "dim_clip": int(result.dim_clip), "dim_text": int(result.dim_text),
            "n_rows": int(len(result.df)),
            "n_embedded": int(result.df["emb_ok"].sum()),
            "clip_shape": list(np.asarray(result.clip).shape),
            "minilm_shape": list(np.asarray(result.minilm).shape),
            "row_order": "matches embeddings_index.csv",
        }, indent=2).encode("utf-8"),
    }


# --------------------------------------------------------------------------- #
# figure regeneration
# --------------------------------------------------------------------------- #
def _slug(text) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower() or "group"


def regenerate_figures(corpus, config, *, sentiment_df=None, topic_result=None,
                       embeddings=None) -> tuple[dict, list[str]]:
    """Rebuild every figure described by *config* from *corpus*. Returns
    ``(figures, notes)`` where ``figures`` maps name -> matplotlib/plotly figure
    and ``notes`` lists anything that had to be skipped."""
    from src import ingest

    figs: dict = {}
    notes: list[str] = []
    if corpus is None or not len(corpus):
        return figs, ["no corpus in session"]

    seed = int(config.get("random_seed", 42))
    work = corpus
    if config.get("preprocess"):
        try:
            from src.preprocess import config_from_dict, preprocess_corpus
            work = preprocess_corpus(corpus, config_from_dict(config["preprocess"]))
        except Exception as exc:  # noqa: BLE001
            notes.append(f"preprocess: {exc}")

    else:
        from src.preprocess import PreprocessConfig, preprocess_corpus
        work = preprocess_corpus(corpus, PreprocessConfig())
    text_col = "clean_text" if "clean_text" in work.columns else "text"
    tokens_col = "clean_text_tokens" if "clean_text_tokens" in work.columns else None
    analysis = config.get("analysis") or {}
    group_by = analysis.get("group_by", "entity")
    voice = analysis.get("voice")
    if voice and voice != "All" and "voice" in work.columns:
        work = work[work["voice"] == voice]
        if sentiment_df is not None and "voice" in sentiment_df.columns:
            sentiment_df = sentiment_df[sentiment_df["voice"] == voice]
    try:
        gdf, gcol = ingest.add_group_column(work, group_by)
    except Exception:  # noqa: BLE001
        gdf, gcol = work, "entity"

    wc_cfg = analysis.get("wordcloud")
    if wc_cfg:
        try:
            from src import wordcloud_viz as wcv
            per = wcv.wordclouds_by_group(
                gdf, gcol, text_col=text_col, tokens_col=tokens_col,
                colormap=wc_cfg.get("colormap", "viridis"),
                max_words=int(wc_cfg.get("max_words", 200)))
            figs["wordcloud_aggregate"] = per.pop("__aggregate__", None)
            for name, fig in per.items():
                figs[f"wordcloud_{_slug(name)}"] = fig
        except ImportError as exc:
            notes.append(f"wordcloud: {exc}")

    sent_cfg = analysis.get("sentiment")
    if sent_cfg:
        try:
            from src import sentiment as sent
            scored = sentiment_df
            if scored is None:
                scored = sent.score_sentiment(
                    work, method=sent_cfg.get("method", "vader"), text_col="text")
            sgdf, sgcol = ingest.add_group_column(scored, group_by)
            figs["sentiment_by_group"] = sent.plot_sentiment_by_group(sgdf, group_by=sgcol)
            figs["sentiment_labels"] = sent.plot_label_breakdown(sgdf, group_by=sgcol)
        except (ImportError, OSError, KeyError) as exc:
            notes.append(f"sentiment: {exc}")

    topic_cfg = analysis.get("topics")
    if topic_cfg:
        try:
            from src import topic_modeling as tm
            res = topic_result
            if res is None:
                res = tm.fit_topics(
                    gdf, method=topic_cfg.get("method", "lda"), text_col=text_col,
                    num_topics=int(topic_cfg.get("num_topics", 6)),
                    min_topic_size=int(topic_cfg.get("min_topic_size", 10)),
                    n_top_words=int(topic_cfg.get("n_top_words", 10)), random_state=seed)
            if len(res.doc_topic) == len(gdf):
                share = tm.topic_share_by_group(gdf, res, group_by=gcol)
                figs["topic_share_heatmap"] = tm.plot_topic_heatmap(
                    share, title=f"Topic share by {group_by}")
            else:
                notes.append("topics: doc/topic length mismatch — re-run page 3")
            idm = tm.plot_intertopic_distance(res)
            if idm is not None:
                figs["intertopic_distance"] = idm
        except (ImportError, ValueError) as exc:
            notes.append(f"topics: {exc}")

    emb_cfg = config.get("embeddings")
    if emb_cfg and embeddings is not None:
        try:
            from src import embeddings as emb
            ok = embeddings.ok
            if int(ok.sum()) >= 3:
                vecs = embeddings.clip[ok]
                edf = embeddings.df[ok].reset_index(drop=True)
                coords, _ = emb.reduce_2d(
                    vecs, method=emb_cfg.get("projection", "umap"),
                    n_neighbors=int(emb_cfg.get("n_neighbors", 15)),
                    min_dist=float(emb_cfg.get("min_dist", 0.1)), random_state=seed)
                figs["embedding_scatter"] = emb.plot_embedding_scatter(
                    coords, edf, color_col=emb_cfg.get("color_by", "entity_role"),
                    centroid_col="entity")
                grouping = emb_cfg.get("centroid_grouping", "entity")
                if grouping in edf.columns:
                    figs["centroid_cosine"] = emb.plot_centroid_heatmap(
                        emb.cosine_matrix(emb.compute_centroids(vecs, edf[grouping])),
                        title=f"Centroid cosine similarity by {grouping}")
                role_cen = emb.compute_centroids(vecs, edf["entity_role"])
                pairs = [tuple(p) for p in emb_cfg.get("gap_pairs", [])] or [
                    ("focal_brand", "user"), ("focal_brand", "industry"),
                    ("focal_brand", "influencer")]
                gap_df = emb.gap_analysis(role_cen, pairs)
                if len(gap_df):
                    figs["gap_analysis"] = emb.plot_gap_bars(gap_df)
            else:
                notes.append("embeddings: fewer than 3 embedded rows")
        except Exception as exc:  # noqa: BLE001
            notes.append(f"embeddings: {exc}")
    elif emb_cfg:
        notes.append("embeddings: figures need the in-session EmbeddingResult "
                     "(re-run page 4 before exporting)")

    eng_cfg = config.get("engagement")
    if eng_cfg:
        try:
            from src import engagement as eng
            topic_map = None
            if topic_result is not None:
                dom = np.asarray(topic_result.doc_topic).argmax(axis=1)
                topic_map = {topic_result.doc_ids[k]: topic_result.topic_labels[dom[k]]
                             for k in range(len(dom))}
            feats = eng.build_engagement_features(
                corpus, sentiment=sentiment_df, dominant_topic=topic_map)
            model = eng.fit_engagement_model(
                feats, predictors=eng_cfg.get("predictors"),
                standardize=bool(eng_cfg.get("standardize", True)))
            figs["engagement_coefficients"] = eng.plot_coefficients(model)
            figs["engagement_importance"] = eng.plot_feature_importance(
                eng.feature_importance(model, kind=eng_cfg.get("importance_metric", "abs_t")))
        except (ImportError, ValueError, KeyError) as exc:
            notes.append(f"engagement: {exc}")

    return {k: v for k, v in figs.items() if v is not None}, notes


# --------------------------------------------------------------------------- #
# figure -> image bytes
# --------------------------------------------------------------------------- #
def _fig_to_image(fig, dpi: int) -> tuple[bytes, str]:
    if hasattr(fig, "savefig"):  # matplotlib
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        return buf.getvalue(), "png"
    try:  # plotly via kaleido
        import plotly.io as pio
        return pio.to_image(fig, format="png", scale=max(1.0, dpi / 96.0)), "png"
    except Exception:  # noqa: BLE001 - kaleido missing or render error
        try:
            return fig.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8"), "html"
        except Exception as exc:  # noqa: BLE001
            return f"<!-- figure export failed: {exc} -->".encode("utf-8"), "html"


def figures_to_images(figs: dict, dpi: int = 300) -> tuple[dict[str, bytes], list[str]]:
    """Render each figure to PNG (300 dpi) bytes; Plotly figures fall back to
    standalone HTML when ``kaleido`` is unavailable. Returns ``(files, notes)``."""
    files: dict[str, bytes] = {}
    notes: list[str] = []
    for name, fig in figs.items():
        if fig is None:
            continue
        data, ext = _fig_to_image(fig, dpi)
        files[f"{name}.{ext}"] = data
        if ext == "html":
            notes.append(f"{name}: exported as HTML (install `kaleido` for PNG)")
    return files, notes


# --------------------------------------------------------------------------- #
# bundle
# --------------------------------------------------------------------------- #
def _bundle_readme(config: dict, notes: list[str]) -> str:
    lines = [
        "D2C Fashion Workbench — export bundle",
        f"generated_at: {config.get('generated_at')}",
        "",
        "contents",
        "  session_config.json     every parameter selected (pages 2-6)",
        "  corpus.csv              unified corpus (schema in README.md)",
        "  preprocessed.csv        cleaned corpus, if page 2 was run",
        "  embeddings/             clip.npy + minilm.npy + embeddings_index.csv",
        "  figures/                every figure at 300 dpi PNG (or .html fallback)",
        "",
        "reproduce",
        "  from src.export import regenerate_figures",
        "  import pandas as pd, json",
        "  corpus = pd.read_csv('corpus.csv')",
        "  config = json.load(open('session_config.json'))",
        "  figs, notes = regenerate_figures(corpus, config)",
        "  # verify same corpus: src.export.corpus_fingerprint(corpus) == config['corpus']['sha1']",
    ]
    if notes:
        lines += ["", "notes"]
        lines += [f"  - {n}" for n in notes]
    return "\n".join(lines) + "\n"


def build_bundle(corpus, config, *, preprocessed=None, embeddings=None,
                 sentiment_df=None, topic_result=None, rag_log=None, dpi: int = 300,
                 include_figures: bool = True) -> bytes:
    """Zip corpus + embeddings + regenerated figures + ``session_config.json``.

    ``rag_log`` (optional) is a DataFrame of this session's RAG interactions
    (question, grounded/refused, similarity, citation count, answer — see
    page 7) written as ``rag_interaction_log.csv``, for traceability and as
    the seed of a real evaluation dataset over time."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("session_config.json", json.dumps(config, indent=2, default=str))
        if corpus is not None and len(corpus):
            z.writestr("corpus.csv", corpus.to_csv(index=False))
        if preprocessed is not None and len(preprocessed):
            drop = [c for c in preprocessed.columns if c.endswith("_tokens")]
            z.writestr("preprocessed.csv",
                       preprocessed.drop(columns=drop).to_csv(index=False))
        if rag_log is not None and len(rag_log):
            z.writestr("rag_interaction_log.csv", rag_log.to_csv(index=False))
        for fname, data in embeddings_files(embeddings).items():
            z.writestr(f"embeddings/{fname}", data)

        notes: list[str] = []
        if include_figures:
            figs, gen_notes = regenerate_figures(
                corpus, config, sentiment_df=sentiment_df,
                topic_result=topic_result, embeddings=embeddings)
            files, img_notes = figures_to_images(figs, dpi=dpi)
            for fname, data in files.items():
                z.writestr(f"figures/{fname}", data)
            notes = gen_notes + img_notes
        z.writestr("README.txt", _bundle_readme(config, notes))
    return buf.getvalue()
