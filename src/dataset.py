"""The preloaded dataset: load, enrich and fingerprint it in one call.

No Streamlit code. Notebook use::

    from src.dataset import load_preloaded
    corpus, warnings = load_preloaded("data/real/anita_dongre")
"""
from __future__ import annotations

import glob
import hashlib
from pathlib import Path

import pandas as pd

from src import ingest

# Whose words a row carries — mixing them skews every brand-level number
# (a brand's own marketing is always upbeat).
VOICE_BY_SOURCE: dict[str, str] = {
    "instagram_post": "Brand",
    "instagram_comment": "Audience",
    "instagram_hashtag": "Audience",
    "reddit": "Audience",
    "review": "Audience",
    "support_ticket": "Audience",
    "news": "Press",
    "youtube": "Press",
    "reference_doc": "Reference",
}
VOICES: tuple[str, ...] = ("Audience", "Brand", "Press", "Reference")

SOURCE_LABELS: dict[str, str] = {
    "instagram_post": "Instagram post", "instagram_comment": "Instagram comment",
    "instagram_hashtag": "Instagram hashtag", "reddit": "Reddit", "news": "News",
    "review": "Review", "youtube": "YouTube", "support_ticket": "Support ticket",
    "reference_doc": "Document",
}


def add_voice(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["voice"] = out["source"].map(VOICE_BY_SOURCE).fillna("Audience")
    return out


def add_search_text(df: pd.DataFrame) -> pd.DataFrame:
    """``search_text`` = what retrieval should match on. For image posts that
    is the brand's caption plus the description of what the image shows;
    every other row (including video, deliberately) uses ``text_enriched``
    if present, else ``text``."""
    out = df.copy()
    base = (out["text_enriched"] if "text_enriched" in out.columns else out["text"])
    base = base.fillna("").astype(str)
    desc = (out["vision_caption"].fillna("").astype(str).str.strip()
            if "vision_caption" in out.columns else pd.Series("", index=out.index))
    is_img = out["modality"].eq("image") & desc.ne("")
    out["search_text"] = base
    out.loc[is_img, "search_text"] = (out.loc[is_img, "text"].fillna("").astype(str).str.strip()
                                      + "\n\nImage: " + desc[is_img]).str.strip()
    return out


def attach_image_descriptions(directory, corpus: pd.DataFrame) -> pd.DataFrame:
    """Merge every ``captions_external_*.csv`` (pre-generated image/video
    descriptions) onto *corpus*, combined into one mapping first — applying
    file by file would overwrite earlier files' descriptions."""
    files = sorted(glob.glob(str(Path(directory) / "captions_external_*.csv")))
    if not files:
        return corpus
    from src import vision
    combined: dict[str, str] = {}
    for f in files:
        caps = vision.load_precomputed_captions_csv(f)
        combined.update({str(k): str(v) for k, v in
                         zip(caps["media_url"], caps["vision_caption"])})
    return vision.apply_precomputed_captions(corpus, combined, compute_alignment=False)


def mark_hidden_likes(df: pd.DataFrame) -> pd.DataFrame:
    """Instagram reports a hidden like count as ``-1``. Treat it as *missing*
    (``NA``), not as zero likes — a hidden count says nothing about how the
    post performed, and zero would make those posts look like flops. Adds
    ``likes_hidden`` so the information is kept."""
    out = df.copy()
    likes = pd.to_numeric(out["likes"], errors="coerce")
    hidden = likes < 0
    out["likes_hidden"] = hidden.fillna(False).astype(bool)
    out["likes"] = likes.mask(hidden).astype("Int64")
    return out


def enrich(corpus: pd.DataFrame, directory=None) -> pd.DataFrame:
    """Everything the app adds on top of raw loader output. Safe to re-run on
    a corpus that mixes preloaded and uploaded rows."""
    out = mark_hidden_likes(corpus)
    if directory is not None:
        out = attach_image_descriptions(directory, out)
        from src import media_store  # after descriptions: they key on the CDN link
        out = media_store.attach_local_media(out, Path(directory) / "media")
    return add_search_text(add_voice(out))


def load_preloaded(directory) -> tuple[pd.DataFrame, list[str]]:
    parts, warns = ingest.load_sample_corpus(directory)
    return enrich(ingest.combine_corpus(parts), directory), warns


def fingerprint(df: pd.DataFrame) -> str:
    """Stable identity of a corpus's rows and their searchable text — used to
    decide whether stored embeddings / the search index still match it."""
    text = df["search_text"] if "search_text" in df.columns else df["text"]
    h = hashlib.sha1()
    for rid, t in zip(df["id"].astype(str), text.fillna("").astype(str)):
        h.update(rid.encode("utf-8"))
        h.update(hashlib.md5(t.encode("utf-8")).digest())
    return h.hexdigest()[:16]
