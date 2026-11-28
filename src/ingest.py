"""Unified corpus ingestion for the fashion-brand analysis workbench.

Every external source is normalised into a single tidy DataFrame with the
schema below, so downstream analysis never has to care where a row came from.

Schema
------
================  =========================================================
column            meaning
================  =========================================================
``id``            stable unique row id
``text``          the analysable text (caption / transcript chunk / review …)
``modality``      one of :data:`MODALITIES` -- ``text`` | ``image`` | ``video``
``source``        one of :data:`SOURCES`
``entity``        the brand / account / person the row is about
``entity_role``   one of :data:`ENTITY_ROLES`
``date``          ``datetime64[ns]`` (nullable, tz-naive UTC)
``likes``         ``Int64`` (nullable)
``comments``      ``Int64`` (nullable)
``media_url``     str (may be empty)
``meta_json``     JSON object of source-native fields not mapped above
================  =========================================================

This module contains **no Streamlit code**; it is safe to import from a
notebook, e.g. ``from src.ingest import load_reviews_csv, combine_corpus``.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Iterable, Sequence

import pandas as pd

SCHEMA_COLUMNS: tuple[str, ...] = (
    "id", "text", "modality", "source", "entity", "entity_role",
    "date", "likes", "comments", "media_url", "meta_json",
)

MODALITIES: tuple[str, ...] = ("text", "image", "video")

SOURCES: tuple[str, ...] = (
    "instagram_post", "instagram_hashtag", "instagram_comment", "reddit", "news",
    "youtube", "review", "support_ticket", "reference_doc",
)

ENTITY_ROLES: tuple[str, ...] = (
    "focal_brand", "competitor", "influencer", "user", "industry",
)

PYMUPDF_HINT = (
    "PyMuPDF is required for PDF ingestion. Install it with `pip install PyMuPDF`."
)


# --------------------------------------------------------------------------- #
# schema helpers
# --------------------------------------------------------------------------- #
def empty_corpus() -> pd.DataFrame:
    """Return an empty DataFrame carrying the canonical schema and dtypes."""
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in SCHEMA_COLUMNS})
    return _coerce_schema(df)


def _coerce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure *df* has exactly the schema columns, ordered, with sane dtypes."""
    out = df.copy()
    for col in SCHEMA_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[list(SCHEMA_COLUMNS)]
    out["text"] = out["text"].fillna("").astype(str)
    out["media_url"] = out["media_url"].fillna("").astype(str)
    out["meta_json"] = out["meta_json"].fillna("{}").astype(str)
    for col in ("modality", "source", "entity", "entity_role"):
        out[col] = out[col].fillna("").astype(str)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for col in ("likes", "comments"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# low-level utilities
# --------------------------------------------------------------------------- #
def _read_csv(src) -> pd.DataFrame:
    return src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src)


def _read_json(src):
    if isinstance(src, (dict, list)):
        return src
    if hasattr(src, "read"):
        data = src.read()
        if isinstance(data, bytes):
            data = data.decode("utf-8", "replace")
        return json.loads(data)
    with open(src, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _cname(df: pd.DataFrame, *names: str) -> str | None:
    """Case-insensitive column lookup; returns the actual column name or None."""
    lut = {str(c).lower().strip(): c for c in df.columns}
    for n in names:
        if n.lower() in lut:
            return lut[n.lower()]
    return None


def _cser(df: pd.DataFrame, *names: str) -> pd.Series | None:
    col = _cname(df, *names)
    return df[col] if col is not None else None


def _to_dt(series: pd.Series | None, unit: str | None = None) -> pd.Series | None:
    if series is None:
        return None
    s = pd.to_datetime(series, errors="coerce", utc=True, unit=unit)
    try:
        s = s.dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    return s


def _flex_dt(series: pd.Series | None) -> pd.Series | None:
    """Parse a date column that may be epoch seconds *or* an ISO string."""
    if series is None:
        return None
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.5:
        return _to_dt(numeric, unit="s")
    return _to_dt(series)


def _mk_id(source: str, entity: str, idx: int, text: str) -> str:
    raw = f"{source}|{entity}|{idx}|{text[:96]}"
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]
    prefix = re.sub(r"[^a-z]", "", source.lower())[:3] or "row"
    return f"{prefix}-{digest}"


def _meta_from_frame(df: pd.DataFrame, exclude: Iterable[str]) -> list[str]:
    """JSON-dump every column not in *exclude*, one object per row."""
    exclude = {c for c in exclude if c}
    keep = [c for c in df.columns if c not in exclude]
    records = df[keep].to_dict("records") if keep else [{} for _ in range(len(df))]
    out: list[str] = []
    for rec in records:
        clean = {k: v for k, v in rec.items() if pd.notna(v)}
        out.append(json.dumps(clean, default=str, ensure_ascii=False))
    return out


def _assemble(
    n: int,
    *,
    text: Sequence[str],
    source: str,
    entity: str,
    entity_role: str,
    modality="text",
    date: pd.Series | None = None,
    likes: pd.Series | None = None,
    comments: pd.Series | None = None,
    media_url: pd.Series | None = None,
    meta: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build a schema-conformant DataFrame from already-mapped columns."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if entity_role not in ENTITY_ROLES:
        raise ValueError(
            f"entity_role must be one of {ENTITY_ROLES}, got {entity_role!r}")

    text = [("" if t is None else str(t)) for t in text]
    ids = [_mk_id(source, entity, i, t) for i, t in enumerate(text)]
    modality = list(modality) if isinstance(modality, (list, pd.Series)) else [modality] * n

    df = pd.DataFrame({
        "id": ids,
        "text": text,
        "modality": modality,
        "source": source,
        "entity": entity,
        "entity_role": entity_role,
        "date": date.values if date is not None else [pd.NaT] * n,
        "likes": likes.values if likes is not None else [pd.NA] * n,
        "comments": comments.values if comments is not None else [pd.NA] * n,
        "media_url": media_url.values if media_url is not None else [""] * n,
        "meta_json": list(meta) if meta is not None else ["{}"] * n,
    })
    return _coerce_schema(df)


# --------------------------------------------------------------------------- #
# source loaders -- each maps a native layout onto the schema
# --------------------------------------------------------------------------- #
def load_apify_instagram_csv(src, entity: str, entity_role: str,
                             source: str = "instagram_post") -> pd.DataFrame:
    """Load an Apify Instagram *Basic* schema CSV into the corpus schema.

    Recognised native columns include ``caption``, ``likesCount``,
    ``commentsCount``, ``mediaUrl``, ``type``, ``isPaidPartnership``,
    ``videoDuration`` and ``videoViewCount``; anything unmapped is kept in
    ``meta_json`` (including the paid-partnership flag, used later by the
    engagement model).

    Parameters
    ----------
    src : path, file-like or DataFrame
    entity, entity_role : str
        Assigned to every row from this file.
    source : str
        ``"instagram_post"`` (default) or ``"instagram_hashtag"``.
    """
    df = _read_csv(src)
    n = len(df)
    if n == 0:
        return empty_corpus()

    caption = _cser(df, "caption", "text", "title")
    text = (caption if caption is not None else pd.Series([""] * n)).fillna("").astype(str)
    likes = _cser(df, "likesCount", "likes", "likeCount")
    comments = _cser(df, "commentsCount", "comments", "commentCount")
    display = _cser(df, "mediaUrl", "displayUrl", "imageUrl", "media_url")
    video_url = _cser(df, "videoUrl")
    typ = _cser(df, "type", "productType")
    date = _cser(df, "timestamp", "date", "takenAt", "taken_at", "publishedAt")

    # Real Apify exports carry a thumbnail (`displayUrl`) on every row and a
    # separate `videoUrl` only on video posts — pick per row so a video's
    # `media_url` is the actual video, not its thumbnail image.
    modality = _infer_ig_modality(typ, display if display is not None else video_url, n)
    media = pd.Series([""] * n, dtype=object)
    for i in range(n):
        vid = video_url.iloc[i] if video_url is not None else None
        disp = display.iloc[i] if display is not None else None
        if modality[i] == "video" and pd.notna(vid) and str(vid).strip():
            media.iloc[i] = vid
        elif pd.notna(disp) and str(disp).strip():
            media.iloc[i] = disp
        elif pd.notna(vid) and str(vid).strip():
            media.iloc[i] = vid

    mapped = {
        _cname(df, "caption", "text", "title"),
        _cname(df, "likesCount", "likes", "likeCount"),
        _cname(df, "commentsCount", "comments", "commentCount"),
        _cname(df, "mediaUrl", "displayUrl", "imageUrl", "media_url"),
        _cname(df, "videoUrl"),
        _cname(df, "timestamp", "date", "takenAt", "taken_at", "publishedAt"),
    }
    return _assemble(
        n, text=text.tolist(), source=source, entity=entity, entity_role=entity_role,
        modality=modality, date=_to_dt(date), likes=likes, comments=comments,
        media_url=media, meta=_meta_from_frame(df, mapped),
    )


def load_apify_hashtag_csv(src, entity: str, entity_role: str,
                           source: str = "instagram_hashtag") -> pd.DataFrame:
    """Load an Apify Instagram *hashtag* CSV (same native layout as posts)."""
    return load_apify_instagram_csv(src, entity, entity_role, source=source)


def _infer_ig_modality(typ: pd.Series | None, media: pd.Series | None,
                       n: int) -> list[str]:
    out: list[str] = []
    for i in range(n):
        t = str(typ.iloc[i]).lower() if typ is not None else ""
        m = media.iloc[i] if media is not None else None
        if "video" in t or "reel" in t or "igtv" in t:
            out.append("video")
        elif t in {"image", "sidecar", "photo", "carousel",
                   "graphimage", "graphsidecar"}:
            out.append("image")
        elif m is not None and pd.notna(m) and str(m).strip():
            out.append("image")
        else:
            out.append("text")
    return out


def load_reddit_json(src, entity: str, entity_role: str,
                     source: str = "reddit") -> pd.DataFrame:
    """Load a Reddit JSON dump into the corpus schema.

    Accepts a list of items or a listing object with ``data.children``.  Title
    and body are concatenated into ``text``; ``score`` -> ``likes``;
    ``num_comments`` -> ``comments``; ``created_utc`` -> ``date``.
    """
    obj = _read_json(src)
    if (isinstance(obj, dict) and isinstance(obj.get("data"), dict)
            and "children" in obj["data"]):
        items = [c.get("data", c) for c in obj["data"]["children"]]
    elif isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        items = [obj]
    else:
        items = []
    if not items:
        return empty_corpus()

    flat = pd.json_normalize(items)
    n = len(flat)
    title = _cser(flat, "title")
    body = _cser(flat, "selftext", "body", "text")
    parts: list[str] = []
    for i in range(n):
        a = str(title.iloc[i]).strip() if title is not None and pd.notna(title.iloc[i]) else ""
        b = str(body.iloc[i]).strip() if body is not None and pd.notna(body.iloc[i]) else ""
        parts.append(f"{a}\n{b}".strip())

    likes = _cser(flat, "score", "ups", "upvotes")
    comments = _cser(flat, "num_comments", "numComments", "comments")
    created = _cser(flat, "created_utc", "created", "createdUtc")
    media = _cser(flat, "url", "permalink", "full_link")
    mapped = {
        _cname(flat, "title"), _cname(flat, "selftext", "body", "text"),
        _cname(flat, "score", "ups", "upvotes"),
        _cname(flat, "num_comments", "numComments", "comments"),
        _cname(flat, "created_utc", "created", "createdUtc"),
        _cname(flat, "url", "permalink", "full_link"),
    }
    return _assemble(
        n, text=parts, source=source, entity=entity, entity_role=entity_role,
        modality="text", date=_flex_dt(created), likes=likes, comments=comments,
        media_url=media, meta=_meta_from_frame(flat, mapped),
    )


def load_reddit_comments_xlsx(src, entity: str, entity_role: str,
                              source: str = "reddit",
                              sheet_name: str | int = 0) -> pd.DataFrame:
    """Load a real, per-comment Reddit export (xlsx) into the corpus schema.

    These files (collected via a comment-search tool, not the Reddit API)
    carry a title row and a blurb before the real header, so the header is
    read from row 7 (``header=6``, 0-indexed) rather than row 1. Columns:
    ``Comment text`` or ``Raw comment text`` (two real export variants seen
    so far), ``Reddit user``, ``Discussion`` (the parent post's title),
    ``Date (UTC)``, ``Subreddit``, ``Comment link``. Each row is one real
    Reddit comment — richer than a title+selftext post-level dump, so
    ``text`` is the comment body alone (``Discussion`` is kept in
    ``meta_json`` for context, not concatenated in, since it repeats across
    every comment on the same thread and would dominate topic/word-cloud
    signal otherwise). ``sheet_name`` selects the sheet for multi-sheet
    workbooks (e.g. a combined ``Coverage``/``Reviews``/``Reddit comments``
    export) — defaults to the first sheet for single-sheet files.
    """
    if isinstance(src, pd.DataFrame):
        df = src.copy()
    else:
        df = pd.read_excel(src, sheet_name=sheet_name, header=6)

    text_col = _cname(df, "Comment text", "Raw comment text")
    if text_col is None:
        return empty_corpus()
    keep = df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")
    df = df[keep].reset_index(drop=True)
    n = len(df)
    if n == 0:
        return empty_corpus()

    text = df[text_col]
    likes = pd.Series([pd.NA] * n)
    comments = pd.Series([pd.NA] * n)
    created = _cser(df, "Date (UTC)")
    media = _cser(df, "Comment link")
    mapped = {text_col, _cname(df, "Date (UTC)"), _cname(df, "Comment link")}
    return _assemble(
        n, text=text, source=source, entity=entity, entity_role=entity_role,
        modality="text", date=_to_dt(created), likes=likes, comments=comments,
        media_url=media, meta=_meta_from_frame(df, mapped),
    )


def load_reviews_xlsx(src, entity: str, entity_role: str,
                      source: str = "review",
                      sheet_name: str | int = 0) -> pd.DataFrame:
    """Load a real public-review export (xlsx) into the corpus schema.

    Same collection pattern as :func:`load_reddit_comments_xlsx` — a title/
    blurb precede the real header, so it's read from row 7 (``header=6``).
    Columns: ``Platform``, ``Reviewer``, ``Rating (5)``, ``Date / age
    shown``, ``Review title``, ``Raw review text``, ``Source URL``,
    ``Relevance note``. ``Rating (5)`` and ``Platform``/``Reviewer`` stay in
    ``meta_json`` (no canonical rating column in this schema, consistent
    with :func:`load_reviews_csv`). ``Date / age shown`` is often a relative
    age string (``"42 months ago"``) rather than an absolute date — those
    rows parse to ``NaT``, same as any other unparseable date elsewhere in
    this project; the review text/rating themselves are still fully usable.
    ``sheet_name`` selects the sheet for multi-sheet workbooks (e.g. a
    combined ``Coverage``/``Reviews``/``Reddit comments`` export) — defaults
    to the first sheet for single-sheet files.
    """
    if isinstance(src, pd.DataFrame):
        df = src.copy()
    else:
        df = pd.read_excel(src, sheet_name=sheet_name, header=6)

    body_col = _cname(df, "Raw review text", "review_text", "review")
    if body_col is None:
        return empty_corpus()
    keep = df[body_col].notna() & (df[body_col].astype(str).str.strip() != "")
    df = df[keep].reset_index(drop=True)
    n = len(df)
    if n == 0:
        return empty_corpus()

    title = _cser(df, "Review title")
    body = df[body_col]
    parts: list[str] = []
    for i in range(n):
        a = str(title.iloc[i]).strip() if title is not None and pd.notna(title.iloc[i]) else ""
        b = str(body.iloc[i]).strip() if pd.notna(body.iloc[i]) else ""
        parts.append(f"{a}. {b}".strip(". ").strip() or b or a)

    created = _cser(df, "Date / age shown")
    media = _cser(df, "Source URL")
    mapped = {body_col, _cname(df, "Review title"),
              _cname(df, "Date / age shown"), _cname(df, "Source URL")}
    return _assemble(
        n, text=parts, source=source, entity=entity, entity_role=entity_role,
        modality="text", date=_to_dt(created), media_url=media,
        meta=_meta_from_frame(df, mapped),
    )


def load_instagram_comments_json(src, entity: str, entity_role: str,
                                 source: str = "instagram_comment") -> pd.DataFrame:
    """Load an Apify Instagram Comment Scraper JSON export into the corpus
    schema. Each comment becomes one row (``modality="text"``) — real,
    unfiltered audience voice tied to a specific post, distinct from
    ``instagram_post`` (the brand's own captions) and ``review``
    (marketplace reviews). ``postUrl`` (the originating post's permalink)
    is kept as ``media_url`` so a comment can be traced back to its post;
    ``ownerUsername`` and comment ``id`` are kept in ``meta_json``. Rows
    with empty/whitespace-only ``text`` (sticker/emoji-only comments the
    scraper couldn't extract as text) are dropped, not kept as noise.
    """
    obj = _read_json(src)
    items = obj if isinstance(obj, list) else [obj]
    if not items:
        return empty_corpus()

    flat = pd.json_normalize(items)
    text_col = _cname(flat, "text")
    if text_col is None:
        return empty_corpus()
    keep = flat[text_col].notna() & (flat[text_col].astype(str).str.strip() != "")
    flat = flat[keep].reset_index(drop=True)
    n = len(flat)
    if n == 0:
        return empty_corpus()

    likes = _cser(flat, "likesCount")
    date = _cser(flat, "timestamp")
    post_url = _cser(flat, "postUrl")
    mapped = {c for c in flat.columns if c.startswith("owner.")}
    mapped |= {text_col, _cname(flat, "likesCount"), _cname(flat, "timestamp"),
              _cname(flat, "postUrl"), _cname(flat, "ownerProfilePicUrl"),
              _cname(flat, "replies"), _cname(flat, "repliesCount")}
    mapped = {m for m in mapped if m}
    return _assemble(
        n, text=flat[text_col].astype(str).tolist(), source=source, entity=entity,
        entity_role=entity_role, modality="text", date=_to_dt(date), likes=likes,
        media_url=post_url, meta=_meta_from_frame(flat, mapped),
    )


def load_news_csv(src, entity: str, entity_role: str,
                  source: str = "news") -> pd.DataFrame:
    """Load a news CSV: title + body/description + date + url."""
    df = _read_csv(src)
    n = len(df)
    if n == 0:
        return empty_corpus()
    title = _cser(df, "title", "headline")
    body = _cser(df, "content", "text", "body", "description", "summary", "article")
    parts: list[str] = []
    for i in range(n):
        a = str(title.iloc[i]).strip() if title is not None and pd.notna(title.iloc[i]) else ""
        b = str(body.iloc[i]).strip() if body is not None and pd.notna(body.iloc[i]) else ""
        parts.append(f"{a}. {b}".strip(". ").strip() or a or b)
    date = _cser(df, "publishedAt", "published_at", "date", "published", "pubDate", "time")
    media = _cser(df, "url", "link", "webUrl")
    mapped = {
        _cname(df, "title", "headline"),
        _cname(df, "content", "text", "body", "description", "summary", "article"),
        _cname(df, "publishedAt", "published_at", "date", "published", "pubDate", "time"),
        _cname(df, "url", "link", "webUrl"),
    }
    return _assemble(
        n, text=parts, source=source, entity=entity, entity_role=entity_role,
        modality="text", date=_to_dt(date), media_url=media,
        meta=_meta_from_frame(df, mapped),
    )


def load_reviews_csv(src, entity: str, entity_role: str,
                     source: str = "review") -> pd.DataFrame:
    """Load a generic product-review CSV: review text (+ optional title),
    rating and date.  Rating is preserved in ``meta_json``."""
    df = _read_csv(src)
    n = len(df)
    if n == 0:
        return empty_corpus()
    body = _cser(df, "review_text", "reviewText", "review", "text", "body",
                 "content", "comment", "feedback")
    title = _cser(df, "review_title", "title", "summary")
    parts: list[str] = []
    for i in range(n):
        a = str(title.iloc[i]).strip() if title is not None and pd.notna(title.iloc[i]) else ""
        b = str(body.iloc[i]).strip() if body is not None and pd.notna(body.iloc[i]) else ""
        parts.append(f"{a}. {b}".strip(". ").strip() or b or a)
    date = _cser(df, "date", "review_date", "reviewDate", "time", "created_at")
    likes = _cser(df, "helpful_count", "helpfulVotes", "helpful", "upvotes")
    mapped = {
        _cname(df, "review_text", "reviewText", "review", "text", "body",
               "content", "comment", "feedback"),
        _cname(df, "review_title", "title", "summary"),
        _cname(df, "date", "review_date", "reviewDate", "time", "created_at"),
        _cname(df, "helpful_count", "helpfulVotes", "helpful", "upvotes"),
    }
    return _assemble(
        n, text=parts, source=source, entity=entity, entity_role=entity_role,
        modality="text", date=_to_dt(date), likes=likes,
        meta=_meta_from_frame(df, mapped),
    )


def load_support_tickets_csv(src, entity: str, entity_role: str,
                             source: str = "support_ticket") -> pd.DataFrame:
    """Load a customer-support ticket CSV: subject + body + created date."""
    df = _read_csv(src)
    n = len(df)
    if n == 0:
        return empty_corpus()
    subj = _cser(df, "subject", "title", "summary")
    body = _cser(df, "body", "description", "message", "text", "content", "ticket_text")
    parts: list[str] = []
    for i in range(n):
        a = str(subj.iloc[i]).strip() if subj is not None and pd.notna(subj.iloc[i]) else ""
        b = str(body.iloc[i]).strip() if body is not None and pd.notna(body.iloc[i]) else ""
        parts.append(f"{a}. {b}".strip(". ").strip() or b or a)
    date = _cser(df, "created_at", "createdAt", "date", "opened_at", "open_date")
    mapped = {
        _cname(df, "subject", "title", "summary"),
        _cname(df, "body", "description", "message", "text", "content", "ticket_text"),
        _cname(df, "created_at", "createdAt", "date", "opened_at", "open_date"),
    }
    return _assemble(
        n, text=parts, source=source, entity=entity, entity_role=entity_role,
        modality="text", date=_to_dt(date), meta=_meta_from_frame(df, mapped),
    )


def load_youtube_transcript(src, entity: str, entity_role: str,
                            source: str = "youtube", chunk_chars: int = 800,
                            video_url: str = "") -> pd.DataFrame:
    """Load a YouTube transcript as ``video``-modality rows.

    Accepts ``.json`` (list of ``{text, start, duration}``), ``.srt`` / ``.vtt``
    or plain ``.txt``.  Segments are merged into ~``chunk_chars`` passages;
    start/end timestamps are stored in ``meta_json``.
    """
    name = str(getattr(src, "name", src)).lower()
    raw = src.read() if hasattr(src, "read") else open(src, "rb").read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")

    if name.endswith(".json") or raw.lstrip()[:1] == "[":
        segs = _parse_transcript_json(raw)
    elif name.endswith((".srt", ".vtt")) or "-->" in raw[:2000]:
        segs = _parse_srt_vtt(raw)
    else:
        segs = [{"text": raw, "start": None, "end": None}]

    chunks = _chunk_segments(segs, chunk_chars)
    n = len(chunks)
    if n == 0:
        return empty_corpus()
    meta = [json.dumps({"start": c["start"], "end": c["end"],
                        "video_url": video_url}, default=str) for c in chunks]
    return _assemble(
        n, text=[c["text"] for c in chunks], source=source, entity=entity,
        entity_role=entity_role, modality="video",
        media_url=pd.Series([video_url] * n), meta=meta,
    )


def _parse_transcript_json(raw: str) -> list[dict]:
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("transcript") or data.get("events") or []
    segs: list[dict] = []
    for d in data:
        if not isinstance(d, dict):
            continue
        text = d.get("text") or d.get("content") or ""
        start = d.get("start", d.get("offset"))
        dur = d.get("duration", d.get("dur"))
        end = (start + dur) if (isinstance(start, (int, float))
                                and isinstance(dur, (int, float))) else None
        segs.append({"text": str(text).strip(), "start": start, "end": end})
    return [s for s in segs if s["text"]]


_TS_RE = re.compile(r"(\d\d):(\d\d):(\d\d)[.,](\d{1,3})")


def _parse_srt_vtt(raw: str) -> list[dict]:
    segs: list[dict] = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_line = next((ln for ln in lines if "-->" in ln), None)
        text_lines = [ln for ln in lines if "-->" not in ln
                      and not ln.strip().isdigit()
                      and not ln.strip().upper().startswith("WEBVTT")]
        if not text_lines:
            continue
        start = end = None
        if ts_line:
            stamps = _TS_RE.findall(ts_line)
            if len(stamps) >= 2:
                start, end = _hms(stamps[0]), _hms(stamps[1])
        segs.append({"text": " ".join(text_lines).strip(), "start": start, "end": end})
    return [s for s in segs if s["text"]]


def _hms(stamp: tuple[str, str, str, str]) -> float:
    h, m, s, ms = stamp
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _chunk_segments(segs: list[dict], chunk_chars: int) -> list[dict]:
    chunks: list[dict] = []
    buf, start, end = "", None, None
    for seg in segs:
        if start is None:
            start = seg["start"]
        buf = f"{buf} {seg['text']}".strip()
        if seg["end"] is not None:
            end = seg["end"]
        if len(buf) >= chunk_chars:
            chunks.append({"text": buf, "start": start, "end": end})
            buf, start, end = "", None, None
    if buf.strip():
        chunks.append({"text": buf, "start": start, "end": end})
    return chunks


def load_reference_pdf(src, entity: str = "industry",
                       entity_role: str = "industry",
                       source: str = "reference_doc", chunk_chars: int = 1000,
                       overlap: int = 200, title: str | None = None) -> pd.DataFrame:
    """Extract text from a PDF with PyMuPDF and emit one row per ~``chunk_chars``
    passage (``overlap`` characters carried between chunks).  Page number and
    chunk index are stored in ``meta_json``."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - env dependent
        raise ImportError(PYMUPDF_HINT) from exc

    if hasattr(src, "read"):
        doc = fitz.open(stream=src.read(), filetype="pdf")
        title = title or getattr(src, "name", None)
    else:
        doc = fitz.open(src)
        title = title or str(src)

    rows: list[dict] = []
    for page_no in range(doc.page_count):
        page_text = doc.load_page(page_no).get_text("text")
        for ci, chunk in enumerate(_chunk_text(page_text, chunk_chars, overlap)):
            rows.append({"text": chunk,
                         "meta": {"title": title, "page": page_no + 1, "chunk": ci}})
    doc.close()
    if not rows:
        return empty_corpus()
    meta = [json.dumps(r["meta"], default=str) for r in rows]
    return _assemble(
        len(rows), text=[r["text"] for r in rows], source=source, entity=entity,
        entity_role=entity_role, modality="text", meta=meta,
    )


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    return [text[i:i + size].strip() for i in range(0, len(text), step)
            if text[i:i + size].strip()]


def load_schema_csv(src) -> pd.DataFrame:
    """Load a CSV that's already in the canonical corpus schema (produced by
    an earlier ``dispatch_loader`` call and saved back out, e.g. after a
    date-range filter) — just coerces dtypes, no re-mapping. ``id`` and
    ``meta_json`` are taken as-is if present so a filtered/derived file
    round-trips exactly rather than getting new ids or double-JSON-encoded
    metadata on reload."""
    df = _read_csv(src)
    return _coerce_schema(df)


def load_generic_csv(src, *, text_column: str, source: str, entity: str,
                     entity_role: str, modality: str = "text",
                     date_column: str | None = None, likes_column: str | None = None,
                     comments_column: str | None = None,
                     media_column: str | None = None) -> pd.DataFrame:
    """Fallback loader: map an arbitrary CSV to the schema by explicit column
    names.  Every column other than the ones named is preserved in ``meta_json``."""
    df = _read_csv(src)
    n = len(df)
    if n == 0:
        return empty_corpus()
    if text_column not in df.columns:
        raise KeyError(f"text_column {text_column!r} not in {list(df.columns)}")
    mapped = {text_column, date_column, likes_column, comments_column, media_column}
    return _assemble(
        n, text=df[text_column].fillna("").astype(str).tolist(), source=source,
        entity=entity, entity_role=entity_role, modality=modality,
        date=_to_dt(df[date_column]) if date_column else None,
        likes=df[likes_column] if likes_column else None,
        comments=df[comments_column] if comments_column else None,
        media_url=df[media_column] if media_column else None,
        meta=_meta_from_frame(df, mapped),
    )


# --------------------------------------------------------------------------- #
# combining / summarising / grouping
# --------------------------------------------------------------------------- #
def combine_corpus(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate loader outputs into one corpus, de-duplicating row ids."""
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return empty_corpus()
    df = pd.concat(frames, ignore_index=True)
    dup = df["id"].duplicated(keep=False)
    if dup.any():
        df.loc[dup, "id"] = (
            df.loc[dup, "id"] + "-" + df.groupby("id").cumcount().astype(str)
        )
    return _coerce_schema(df)


def corpus_summary(df: pd.DataFrame, index: str = "source",
                   columns: str = "entity_role") -> pd.DataFrame:
    """Row-count crosstab of the corpus, with row/column totals."""
    if df is None or df.empty:
        return pd.DataFrame()
    return pd.crosstab(df[index], df[columns], margins=True, margins_name="Total")


def add_group_column(df: pd.DataFrame,
                     group_by: str = "entity") -> tuple[pd.DataFrame, str]:
    """Return ``(df_copy, column_name)`` for a global ``group_by`` selector.

    ``group_by`` is one of ``{"entity", "entity_role", "source", "month", "voice"}``.
    For ``"month"`` a ``_group`` column is derived from ``date``.
    """
    valid = {"entity", "entity_role", "source", "month", "voice"}
    if group_by not in valid:
        raise ValueError(f"group_by must be one of {sorted(valid)}")
    out = df.copy()
    if group_by == "month":
        months = pd.to_datetime(out["date"], errors="coerce").dt.to_period("M").astype(str)
        out["_group"] = months.where(months != "NaT", "unknown")
        return out, "_group"
    return out, group_by


def guess_source(filename: str) -> str:
    """Best-effort source guess from a file name (used to pre-fill the UI)."""
    n = (filename or "").lower()
    if n.endswith(".pdf"):
        return "reference_doc"
    if n.endswith((".srt", ".vtt")):
        return "youtube"
    if "hashtag" in n:
        return "instagram_hashtag"
    if "reddit" in n and "comment" in n and n.endswith((".xlsx", ".xls")):
        return "reddit_comments_xlsx"
    if "comment" in n:
        return "instagram_comment"
    if n.endswith(".json") or "reddit" in n:
        return "reddit"
    for key, val in (("news", "news"), ("youtube", "youtube"),
                     ("transcript", "youtube"), ("review", "review"),
                     ("ticket", "support_ticket"), ("support", "support_ticket")):
        if key in n:
            return val
    return "instagram_post"


def dispatch_loader(src, source: str, entity: str, entity_role: str) -> pd.DataFrame:
    """Route ``(src, source)`` to the matching loader.  Shared by the Corpus
    Builder page and :func:`load_sample_corpus`."""
    table = {
        "instagram_post": lambda: load_apify_instagram_csv(src, entity, entity_role),
        "instagram_hashtag": lambda: load_apify_hashtag_csv(src, entity, entity_role),
        "instagram_comment": lambda: load_instagram_comments_json(src, entity, entity_role),
        "reddit": lambda: load_reddit_json(src, entity, entity_role),
        "reddit_snippets": lambda: load_generic_csv(
            src, text_column="text", source="reddit", entity=entity, entity_role=entity_role),
        "reddit_comments_xlsx": lambda: load_reddit_comments_xlsx(src, entity, entity_role),
        "reddit_comments_xlsx_sheet": lambda: load_reddit_comments_xlsx(
            src, entity, entity_role, sheet_name="Reddit comments"),
        "news": lambda: load_news_csv(src, entity, entity_role),
        "youtube": lambda: load_youtube_transcript(src, entity, entity_role),
        "review": lambda: load_reviews_csv(src, entity, entity_role),
        "reviews_xlsx_sheet": lambda: load_reviews_xlsx(
            src, entity, entity_role, sheet_name="Reviews"),
        "support_ticket": lambda: load_support_tickets_csv(src, entity, entity_role),
        "reference_doc": lambda: load_reference_pdf(src, entity, entity_role),
        "schema_csv": lambda: load_schema_csv(src),
    }
    if source not in table:
        raise ValueError(f"Unknown source {source!r}")
    return table[source]()


def load_sample_corpus(sample_dir) -> tuple[list[pd.DataFrame], list[str]]:
    """Load the bundled synthetic dataset from *sample_dir*.

    Reads ``manifest.json`` (``[{file, source, entity, entity_role}, …]``) if
    present, otherwise guesses per file.  Returns ``(parts, warnings)`` — one
    entry in *warnings* per file that could not be loaded (e.g. a PDF when
    PyMuPDF is not installed); the rest of the corpus still loads.  Raises
    ``FileNotFoundError`` only when no sample files exist at all.
    """
    from pathlib import Path

    root = Path(sample_dir)
    exts = {".csv", ".json", ".pdf", ".txt", ".srt", ".vtt"}
    files = [p for p in root.glob("**/*") if p.suffix.lower() in exts] if root.exists() else []
    if not files:
        raise FileNotFoundError(
            f"No sample data in {root} — run `python data/sample/generate_sample.py`.")

    manifest = root / "manifest.json"
    if manifest.exists():
        plan = [(root / it["file"], it["source"], it["entity"], it["entity_role"])
                for it in json.loads(manifest.read_text(encoding="utf-8"))]
    else:
        plan = [(fp, guess_source(fp.name), fp.stem, "industry") for fp in files]

    parts: list[pd.DataFrame] = []
    warnings: list[str] = []
    for path, source, entity, role in plan:
        try:
            parts.append(dispatch_loader(str(path), source, entity, role))
        except Exception as exc:  # noqa: BLE001 - one bad file shouldn't sink the load
            warnings.append(f"{path.name}: {exc}")
    if not parts:
        raise RuntimeError("Every sample file failed to load:\n- "
                           + "\n- ".join(warnings))
    return parts, warnings
