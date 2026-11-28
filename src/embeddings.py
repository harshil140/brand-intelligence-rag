"""Multimodal embeddings + shared-space analysis for the fashion workbench.

The shared analysis space is **CLIP** (``clip-ViT-B-32`` via sentence-transformers):
images, video keyframes and text all land in the same 512-d space, which is what
makes visual brand alignment measurable. A separate ``all-MiniLM-L6-v2`` text
embedding is also produced for high-quality text-only retrieval (used by the RAG
page).

Nothing here imports Streamlit. Heavy libraries (torch / sentence-transformers /
OpenCV / Whisper / ChromaDB / UMAP) are lazy-imported inside the functions that
need them; if one is missing an ``ImportError`` with an install hint is raised
(or, where it makes sense, that row is skipped with a note).

Notebook use::

    from src.embeddings import embed_corpus, compute_centroids, cosine_matrix, gap_analysis
    emb = embed_corpus(corpus, image_root="data/images", video_root="data/videos")
    cen = compute_centroids(emb.clip[emb.ok], emb.df[emb.ok]["entity_role"])
    cosine_matrix(cen)
    gap_analysis(cen, [("focal_brand", "user"), ("focal_brand", "industry")])
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence
from urllib.parse import urlparse

import numpy as np
import pandas as pd

ST_HINT = "sentence-transformers is required: `pip install sentence-transformers torch`."
OPENCV_HINT = ("OpenCV is required for video keyframes: "
               "`pip install opencv-python-headless`.")
WHISPER_HINT = ("openai-whisper is required for transcription: "
                "`pip install openai-whisper` (also needs ffmpeg on PATH).")
CHROMA_HINT = "chromadb is required: `pip install chromadb`."
UMAP_HINT = "umap-learn is required for UMAP (PCA fallback used otherwise): `pip install umap-learn`."

TEXT_MODEL = "all-MiniLM-L6-v2"
CLIP_MODEL = "clip-ViT-B-32"

_IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")
_VID_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")

ProgressFn = Callable[[int, int, str], None]


# --------------------------------------------------------------------------- #
# model loaders (wrap in @st.cache_resource on the Streamlit side)
# --------------------------------------------------------------------------- #
def get_text_encoder(model_name: str = TEXT_MODEL):
    """Load the sentence-transformers text encoder, or raise with a hint."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(ST_HINT) from exc
    return SentenceTransformer(model_name)


def get_clip_encoder(model_name: str = CLIP_MODEL):
    """Load the sentence-transformers CLIP encoder (shared image+text space)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(ST_HINT) from exc
    return SentenceTransformer(model_name)


def get_whisper_model(model_name: str = "base"):
    """Load a Whisper model for video transcription, or raise with a hint."""
    try:
        import whisper
    except ImportError as exc:
        raise ImportError(WHISPER_HINT) from exc
    return whisper.load_model(model_name)


# --------------------------------------------------------------------------- #
# low-level encoders
# --------------------------------------------------------------------------- #
def _l2(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype="float32")
    if mat.ndim == 1:
        mat = mat[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def embed_texts(texts: Sequence[str], encoder=None, model_name: str = TEXT_MODEL,
                batch_size: int = 64) -> np.ndarray:
    """L2-normalised sentence-transformers embeddings for a list of strings."""
    encoder = encoder or get_text_encoder(model_name)
    vecs = encoder.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                          convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")


def embed_clip_text(texts: Sequence[str], encoder=None, model_name: str = CLIP_MODEL,
                    batch_size: int = 64, max_chars: int = 300) -> np.ndarray:
    """L2-normalised CLIP *text* embeddings (same space as :func:`embed_images`).

    CLIP's text context is short (77 tokens); inputs are trimmed to ``max_chars``.
    """
    encoder = encoder or get_clip_encoder(model_name)
    trimmed = [((t or "")[:max_chars]) for t in texts]
    vecs = encoder.encode(trimmed, batch_size=batch_size, show_progress_bar=False,
                          convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")


def embed_images(images: Iterable, encoder=None, model_name: str = CLIP_MODEL,
                 batch_size: int = 32) -> np.ndarray:
    """L2-normalised CLIP *image* embeddings for a list of PIL images."""
    encoder = encoder or get_clip_encoder(model_name)
    vecs = encoder.encode(list(images), batch_size=batch_size, show_progress_bar=False,
                          convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")


def sample_keyframes(video_path, n: int = 4) -> list:
    """Return up to *n* evenly-spaced keyframes as RGB PIL images (OpenCV)."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(OPENCV_HINT) from exc
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list = []
    if total > 0:
        targets = np.linspace(0, max(total - 1, 0), num=max(1, n), dtype=int)
        for idx in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    else:  # unknown length -> stride through the stream
        stride, count, grabbed = 15, 0, 0
        while grabbed < n:
            ok, frame = cap.read()
            if not ok:
                break
            if count % stride == 0 and frame is not None:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                grabbed += 1
            count += 1
    cap.release()
    return frames


def transcribe_video(video_path, model=None, model_name: str = "base") -> str:
    """Whisper transcript text for a video/audio file (empty string on failure)."""
    model = model or get_whisper_model(model_name)
    result = model.transcribe(str(video_path))
    return str(result.get("text", "")).strip()


# --------------------------------------------------------------------------- #
# media path resolution
# --------------------------------------------------------------------------- #
def _resolve_media_path(row: pd.Series, root, kind: str) -> Path | None:
    exts = _IMG_EXT if kind == "image" else _VID_EXT
    media = str(row.get("media_url") or "").strip()
    if media and not media.lower().startswith(("http://", "https://")):
        p = Path(media)
        if p.exists():
            return p
    if root:
        root = Path(root)
        for ext in exts:
            cand = root / f"{row['id']}{ext}"
            if cand.exists():
                return cand
        if media:
            cand = root / Path(media).name
            if cand.exists():
                return cand
    return None


_BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
_CONTENT_TYPE_EXT = {
    "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
    "image/gif": ".gif", "image/bmp": ".bmp",
    "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}


def fetch_remote_media(url: str, *, apify_token: str | None = None,
                       timeout: int = 20, cache_dir: str = ".media_cache",
                       max_downloads: int | None = None,
                       download_counter: list[int] | None = None) -> Path | None:
    """Download a remote image/video URL to a local on-disk cache.

    Returns the cached path, or ``None`` on any failure (bad URL, timeout,
    non-2xx, connection error) — this never raises, so callers keep the
    existing caption-fallback behaviour. Re-runs hit the cache instead of
    re-downloading (keyed by an MD5 of the URL) — a cache hit never counts
    against ``max_downloads``.

    ``max_downloads`` bounds how many *new* network fetches this run makes;
    pass a single-element ``download_counter`` list (shared across calls,
    e.g. one created per :func:`embed_corpus` run) to track it across many
    rows — once the cap is hit, further uncached URLs are skipped (``None``)
    rather than fetched. ``max_downloads=None`` (the default) is unlimited.

    Sends a browser ``User-Agent`` and an Instagram ``Referer`` — Instagram's
    CDN commonly 403s bare requests without them. ``apify_token`` is attached
    as a bearer token **only** for ``api.apify.com`` URLs (Apify-hosted
    key-value-store assets); it does **not** authenticate against
    Instagram's own CDN (``cdninstagram.com`` / ``fbcdn.net``), so for those
    links it is simply not sent — the headers above are what actually make
    the fetch succeed there.
    """
    if not url or not str(url).lower().startswith(("http://", "https://")):
        return None
    url = str(url)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(url.encode("utf-8")).hexdigest()
    existing = sorted(cache.glob(f"{digest}.*"))
    if existing:
        return existing[0]

    counter = None
    if max_downloads is not None:
        counter = download_counter if download_counter is not None else [0]
        if counter[0] >= max_downloads:
            return None
        counter[0] += 1  # count the attempt, success or not — it still spent a request

    host = urlparse(url).netloc.lower()
    headers = {"User-Agent": _BROWSER_UA, "Referer": "https://www.instagram.com/",
              "Accept": "*/*"}
    if apify_token and host.endswith("api.apify.com"):
        headers["Authorization"] = f"Bearer {apify_token}"

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            ctype = (resp.headers.get_content_type() or "").lower()
    except Exception:  # noqa: BLE001 - network is inherently flaky; never raise
        return None
    if not data:
        return None

    ext = _CONTENT_TYPE_EXT.get(ctype)
    if not ext:
        suffix = Path(urlparse(url).path).suffix.lower()
        ext = suffix if suffix in (_IMG_EXT + _VID_EXT) else ".bin"
    out = cache / f"{digest}{ext}"
    try:
        out.write_bytes(data)
    except OSError:
        return None
    return out


def _resolve_or_fetch_media_path(row: pd.Series, root, kind: str, *,
                                 download_remote: bool = False,
                                 apify_token: str | None = None,
                                 media_cache_dir: str = ".media_cache",
                                 max_downloads: int | None = None,
                                 download_counter: list | None = None) -> Path | None:
    """`_resolve_media_path`, then (if enabled) `fetch_remote_media` for a
    remote `media_url` that couldn't be resolved locally."""
    path = _resolve_media_path(row, root, kind)
    if path is not None or not download_remote:
        return path
    media = str(row.get("media_url") or "").strip()
    if not media.lower().startswith(("http://", "https://")):
        return None
    return fetch_remote_media(media, apify_token=apify_token, cache_dir=media_cache_dir,
                              max_downloads=max_downloads, download_counter=download_counter)


# --------------------------------------------------------------------------- #
# corpus-level embedding
# --------------------------------------------------------------------------- #
@dataclass
class EmbeddingResult:
    """Output of :func:`embed_corpus`.

    ``df`` is the input frame (row order preserved) plus ``emb_ok`` (bool),
    ``emb_note`` (str) and ``emb_source`` (str, e.g. ``clip-image`` /
    ``clip-video:4kf+whisper``). ``clip`` and ``minilm`` are row-aligned,
    L2-normalised float32 matrices; rows that failed / had no text are all-zero.
    """
    df: pd.DataFrame
    clip: np.ndarray
    minilm: np.ndarray
    clip_model: str
    text_model: str
    dim_clip: int
    dim_text: int

    @property
    def ok(self) -> np.ndarray:
        return self.df["emb_ok"].to_numpy(dtype=bool)

    def ok_frame(self) -> pd.DataFrame:
        return self.df[self.df["emb_ok"]].copy()


def embed_corpus(df: pd.DataFrame, *, text_encoder=None, clip_encoder=None,
                 whisper_model=None, n_keyframes: int = 4, image_root=None,
                 video_root=None, transcribe: bool = False,
                 download_remote: bool = False, apify_token: str | None = None,
                 media_cache_dir: str = ".media_cache", max_downloads: int | None = None,
                 text_model: str = TEXT_MODEL, clip_model: str = CLIP_MODEL,
                 text_col: str | None = None,
                 fuse_image_description: bool = True,
                 progress: ProgressFn | None = None) -> EmbeddingResult:
    """Embed every corpus row into the shared CLIP space (and text into MiniLM).

    Per modality:

    * ``text``  -> CLIP text encoder on ``text_col``
    * ``image`` -> CLIP image encoder on the resolved image (``media_url`` if
      it is a local path, else ``<image_root>/<id>.<ext>``; if
      ``download_remote=True`` a remote ``media_url`` is fetched via
      :func:`fetch_remote_media` and cached under ``media_cache_dir``)
    * ``video`` -> mean of ``n_keyframes`` CLIP image embeddings, optionally
      averaged with a CLIP-text embedding of the Whisper transcript
      (``transcribe=True``); same local/remote resolution as images

    Rows whose media cannot be resolved fall back to ``text_col`` (noted in
    ``emb_source``) or are marked ``emb_ok=False``.

    ``fuse_image_description`` (default on): an image row that has a
    ``vision_caption`` is embedded as the L2-normalised mean of its pixel
    embedding and the CLIP-text embedding of that description. Video rows
    are not affected.

    ``text_col`` defaults to ``"search_text"`` if present (see
    :func:`src.dataset.add_search_text`), else ``"text_enriched"`` if present
    on ``df`` (i.e. precomputed/live vision captions were already merged in
    via :func:`src.vision.apply_precomputed_captions` /
    ``enrich_corpus_captions``), else plain ``"text"``. This matters a lot in
    practice: once real vision captions exist, an image/video row whose
    remote media can't be resolved (dead link, expired signed CDN URL,
    no network) still gets embedded from a real description of what's in
    the image — not just the brand's own caption, and without needing
    ``download_remote``/an Apify token at all for that row. Pass an
    explicit ``text_col`` to override the auto-detection either way.

    ``max_downloads`` bounds how many *new* network fetches this call makes
    in total (a shared counter across every row) — cached files never count
    against it, so a second call on the same corpus costs nothing. ``None``
    is unlimited.
    """
    rows = df.reset_index(drop=True)
    n = len(rows)
    download_counter = [0]
    text_encoder = text_encoder or get_text_encoder(text_model)
    clip_encoder = clip_encoder or get_clip_encoder(clip_model)
    dim_text = int(text_encoder.get_sentence_embedding_dimension())

    notes = [""] * n
    source = [""] * n
    ok = [False] * n

    if text_col is None:
        text_col = next(c for c in ("search_text", "text_enriched", "text") if c in rows.columns)
    texts_all = rows[text_col].fillna("").astype(str).tolist()
    minilm = embed_texts(texts_all, encoder=text_encoder)
    empty_text = np.array([not t.strip() for t in texts_all])
    if empty_text.any():
        minilm[empty_text] = 0.0

    dim_clip = int(embed_clip_text(["probe"], encoder=clip_encoder).shape[1])
    clip = np.zeros((n, dim_clip), dtype="float32")

    modality = rows["modality"].astype(str).to_numpy()
    t_idx = np.where(modality == "text")[0]
    i_idx = np.where(modality == "image")[0]
    v_idx = np.where(modality == "video")[0]
    total = max(1, len(t_idx) + len(i_idx) + len(v_idx))
    done = 0

    # ---- text rows -------------------------------------------------------- #
    if len(t_idx):
        vecs = embed_clip_text([texts_all[i] for i in t_idx], encoder=clip_encoder)
        for k, i in enumerate(t_idx):
            clip[i] = vecs[k]
            ok[i] = True
            source[i] = "clip-text"
        done += len(t_idx)
        if progress:
            progress(done, total, f"Embedded {len(t_idx)} text rows")

    # ---- image rows ----------------------------------------------------- #
    if len(i_idx):
        from PIL import Image
        pil, keep = [], []
        for i in i_idx:
            path = _resolve_or_fetch_media_path(
                rows.iloc[i], image_root, "image", download_remote=download_remote,
                apify_token=apify_token, media_cache_dir=media_cache_dir,
                max_downloads=max_downloads, download_counter=download_counter)
            if path is None:
                media = str(rows.iloc[i].get("media_url") or "")
                is_remote = media.lower().startswith(("http://", "https://"))
                if is_remote and download_remote:
                    why = "remote media download failed"
                elif is_remote:
                    why = "remote url (not downloaded)"
                else:
                    why = "no local image found"
                if texts_all[i].strip():
                    clip[i] = embed_clip_text([texts_all[i]], encoder=clip_encoder)[0]
                    ok[i], source[i] = True, "clip-text (caption fallback)"
                    notes[i] = why
                else:
                    notes[i], source[i] = why, "failed"
                continue
            try:
                pil.append(Image.open(path).convert("RGB"))
                keep.append(i)
            except Exception as exc:  # noqa: BLE001
                notes[i], source[i] = f"image load failed: {exc}", "failed"
        if pil:
            vecs = embed_images(pil, encoder=clip_encoder)
            # Pixels carry the look; the image description carries the meaning
            # (occasion, garment). Averaged, they keep visual search while
            # separating brands almost as well as description-only vectors.
            desc = (rows["vision_caption"].fillna("").astype(str).str.strip().tolist()
                    if fuse_image_description and "vision_caption" in rows.columns
                    else [""] * n)
            fuse_rows = [k for k, i in enumerate(keep) if desc[i]]
            if fuse_rows:
                dvecs = embed_clip_text([desc[keep[k]] for k in fuse_rows], encoder=clip_encoder)
                for j, k in enumerate(fuse_rows):
                    vecs[k] = _l2(vecs[k] + dvecs[j])[0]
            fused = set(fuse_rows)
            for k, i in enumerate(keep):
                clip[i] = vecs[k]
                ok[i] = True
                source[i] = "clip-image+description" if k in fused else "clip-image"
        done += len(i_idx)
        if progress:
            progress(done, total, f"Embedded {len(keep)}/{len(i_idx)} image rows")

    # ---- video rows --------------------------------------------------- #
    if len(v_idx):
        try:
            import cv2  # noqa: F401
            have_cv2 = True
        except ImportError:
            have_cv2 = False
        for c, i in enumerate(v_idx):
            parts: list[np.ndarray] = []
            label: str | None = None
            path = _resolve_or_fetch_media_path(
                rows.iloc[i], video_root, "video", download_remote=download_remote,
                apify_token=apify_token, media_cache_dir=media_cache_dir,
                max_downloads=max_downloads, download_counter=download_counter)
            if path is not None and have_cv2:
                try:
                    frames = sample_keyframes(path, n=n_keyframes)
                    if frames:
                        parts.append(embed_images(frames, encoder=clip_encoder).mean(axis=0))
                        label = f"clip-video:{len(frames)}kf"
                except Exception as exc:  # noqa: BLE001
                    notes[i] = f"keyframe sampling failed: {exc}"
            elif path is not None and not have_cv2:
                notes[i] = OPENCV_HINT
            elif path is None:
                media = str(rows.iloc[i].get("media_url") or "")
                is_remote = media.lower().startswith(("http://", "https://"))
                if is_remote and download_remote:
                    notes[i] = "remote media download failed"
                elif is_remote:
                    notes[i] = "remote url (not downloaded)"
                else:
                    notes[i] = "no local video found"
            if transcribe and path is not None:
                try:
                    text = transcribe_video(path, model=whisper_model)
                    if text:
                        parts.append(embed_clip_text([text], encoder=clip_encoder)[0])
                        label = (f"{label}+whisper" if label else "clip-whisper")
                except Exception as exc:  # noqa: BLE001
                    notes[i] = (f"{notes[i]}; " if notes[i] else "") + f"whisper failed: {exc}"
            if not parts and texts_all[i].strip():
                parts.append(embed_clip_text([texts_all[i]], encoder=clip_encoder)[0])
                label = "clip-text (caption fallback)"
            if parts:
                clip[i] = _l2(np.mean(parts, axis=0))[0]
                ok[i] = True
                source[i] = label or "clip-video"
            else:
                source[i] = source[i] or "failed"
            done += 1
            if progress and (c % 2 == 0):
                progress(done, total, f"Video {c + 1}/{len(v_idx)}")

    out = rows.copy()
    out["emb_ok"] = ok
    out["emb_note"] = notes
    out["emb_source"] = source
    return EmbeddingResult(df=out, clip=clip, minilm=minilm.astype("float32"),
                           clip_model=clip_model, text_model=text_model,
                           dim_clip=dim_clip, dim_text=dim_text)


def embedding_overview(result: EmbeddingResult) -> pd.DataFrame:
    """Per-modality embedded / failed counts, plus a breakdown by ``emb_source``."""
    df = result.df
    rows = []
    for mod, sub in df.groupby("modality"):
        rows.append({"modality": mod, "rows": len(sub),
                     "embedded": int(sub["emb_ok"].sum()),
                     "failed_or_skipped": int((~sub["emb_ok"]).sum())})
    rows.append({"modality": "TOTAL", "rows": len(df),
                 "embedded": int(df["emb_ok"].sum()),
                 "failed_or_skipped": int((~df["emb_ok"]).sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# post dynamics: brand-identity alignment & post-to-post similarity
# --------------------------------------------------------------------------- #
def post_dynamics_features(result: EmbeddingResult, *, entity_col: str = "entity",
                           date_col: str = "date", window_days: int = 90,
                           min_history: int = 3, use_clip: bool = False) -> pd.DataFrame:
    """Per-post "three distances" features, computed purely from already-fitted
    embeddings (no new encoder calls):

    * ``brand_identity_alignment`` — cosine similarity between this post and
      the re-normalised mean embedding of that entity's *prior* posts within
      a trailing ``window_days`` window (``NaN`` below ``min_history`` such
      posts).
    * ``post_to_post_similarity`` — cosine similarity vs. the immediately
      preceding post by the same entity (``NaN`` for each entity's first
      post).
    * ``prev_post_high_engagement`` — was the immediately preceding post's
      ``likes`` above the median of that entity's posts *before* it
      (``None`` without at least two prior posts) — for the plain-English
      readout only, not a regression predictor.

    Uses the MiniLM matrix by default (``use_clip=True`` for CLIP instead);
    only rows with ``emb_ok`` and a parseable ``date`` are considered. Returns
    one row per embedded, dated ``id``.
    """
    df = result.df
    vecs = result.clip if use_clip else result.minilm
    ok = result.ok
    sub = df.loc[ok].copy()
    sub["_row"] = np.where(ok)[0]
    sub[date_col] = pd.to_datetime(sub[date_col], errors="coerce")
    sub = sub.dropna(subset=[date_col])
    if "likes" not in sub.columns:
        sub["likes"] = np.nan

    rows: list[dict] = []
    for entity_val, grp in sub.groupby(entity_col, sort=False):
        grp = grp.sort_values(date_col)
        row_idxs = grp["_row"].to_numpy()
        dates = grp[date_col].tolist()
        gids = grp["id"].tolist()
        likes_vals = pd.to_numeric(grp["likes"], errors="coerce").tolist()

        history: list[tuple] = []        # (date, vec) already processed, oldest first
        likes_history: list[float] = []  # likes already processed, same order
        prev_vec = None

        for k in range(len(row_idxs)):
            v = vecs[row_idxs[k]]
            d = dates[k]

            window_start = d - pd.Timedelta(days=window_days)
            prior_vecs = [hv for hd, hv in history if hd >= window_start]
            if len(prior_vecs) >= min_history:
                brand_vec = _l2(np.mean(prior_vecs, axis=0))[0]
                brand_align = float(np.dot(brand_vec, v))
            else:
                brand_align = float("nan")

            p2p = float(np.dot(prev_vec, v)) if prev_vec is not None else float("nan")

            prev_high = None
            if len(likes_history) >= 2:
                prev_likes = likes_history[-1]
                baseline = [x for x in likes_history[:-1] if not pd.isna(x)]
                if not pd.isna(prev_likes) and baseline:
                    prev_high = bool(prev_likes > float(np.median(baseline)))

            rows.append({"id": gids[k], entity_col: entity_val,
                        "brand_identity_alignment": brand_align,
                        "post_to_post_similarity": p2p,
                        "prev_post_high_engagement": prev_high})

            history.append((d, v))
            likes_history.append(likes_vals[k])
            prev_vec = v

    return pd.DataFrame(rows)


def convergence_readout(row) -> str:
    """Plain-English four-quadrant note combining ``brand_identity_alignment``
    and whether the previous post performed well
    (``prev_post_high_engagement``) — the converge-vs-diverge strategic call."""
    align = row.get("brand_identity_alignment")
    prev_high = row.get("prev_post_high_engagement")
    if align is None or (isinstance(align, float) and np.isnan(align)):
        return "Not enough posting history yet to assess brand-identity alignment."
    band = _band(1.0 - float(align))
    converged = band in ("very close", "aligned")
    if prev_high is None:
        state = "converged with" if converged else "diverged from"
        return f"This post {state} the brand's recent identity ({band})."
    if prev_high and converged:
        return ("Previous post performed well and this one stayed close to the "
                "brand's usual identity — a conservative, low-risk follow-through.")
    if prev_high and not converged:
        return ("Previous post performed well, yet this one diverged from the "
                "brand's usual identity — an experimental pivot away from a "
                "working direction; watch whether it pays off.")
    if not prev_high and converged:
        return ("Previous post underperformed and this one stayed close to the "
                "brand's usual identity — a conservative reversion rather than "
                "an experiment.")
    return ("Previous post underperformed and this one diverged sharply from the "
            "brand's usual identity — a deliberate experimental pivot away from "
            "what wasn't working.")


# --------------------------------------------------------------------------- #
# shared-space analysis
# --------------------------------------------------------------------------- #
def reduce_2d(vectors: np.ndarray, method: str = "umap", n_neighbors: int = 15,
              min_dist: float = 0.1, random_state: int = 42) -> tuple[np.ndarray, str]:
    """Project embeddings to 2-D. Returns ``(coords, method_used)``; falls back
    to PCA when ``umap-learn`` is unavailable or UMAP fails."""
    X = np.asarray(vectors, dtype="float32")
    if len(X) < 3:
        return np.zeros((len(X), 2), dtype="float32"), "none"
    if method == "umap":
        try:
            import umap
            nn = int(max(2, min(n_neighbors, len(X) - 1)))
            coords = umap.UMAP(n_components=2, n_neighbors=nn, min_dist=min_dist,
                               metric="cosine", random_state=random_state).fit_transform(X)
            return np.asarray(coords, dtype="float32"), "umap"
        except Exception:
            method = "pca"
    from sklearn.decomposition import PCA
    coords = PCA(n_components=2, random_state=random_state).fit_transform(X)
    return np.asarray(coords, dtype="float32"), "pca"


def compute_centroids(vectors: np.ndarray, labels: Sequence,
                      normalize: bool = True) -> pd.DataFrame:
    """Mean (optionally re-normalised) embedding per label. Index = label."""
    V = np.asarray(vectors, dtype="float32")
    labels = np.asarray(labels).astype(str)
    data: dict[str, np.ndarray] = {}
    for lab in pd.unique(labels):
        mat = V[labels == lab]
        if len(mat) == 0:
            continue
        cen = mat.mean(axis=0)
        if normalize:
            nrm = np.linalg.norm(cen)
            cen = cen / nrm if nrm else cen
        data[lab] = cen
    return pd.DataFrame.from_dict(data, orient="index")


def cosine_matrix(centroids: pd.DataFrame) -> pd.DataFrame:
    """Square cosine-similarity matrix between centroid rows."""
    V = _l2(centroids.to_numpy())
    return pd.DataFrame(V @ V.T, index=centroids.index, columns=centroids.index)


# --------------------------------------------------------------------------- #
# 70/30 retrieval-split evaluation
# --------------------------------------------------------------------------- #
@dataclass
class RetrievalSplitResult:
    """Output of :func:`retrieval_split_eval` — a brute-force, exact-cosine
    stand-in for querying a vector database: ``train_idx`` rows are the
    "database" being searched, ``test_idx`` rows are held-out queries fired
    against it. Mechanically identical to what a cosine-HNSW index (e.g.
    Chroma) does, just exact rather than approximate."""
    train_idx: np.ndarray
    test_idx: np.ndarray
    top1_idx: np.ndarray          # index into train_idx, per test row
    top1_similarity: np.ndarray   # cosine similarity to that neighbor
    same_group: np.ndarray        # bool: nearest neighbor shares group_col value
    space: str
    group_col: str
    test_frac: float
    seed: int

    def summary(self) -> dict:
        """Headline metrics: how well the 70% "database" explains the 30%
        held-out queries."""
        return {
            "n_train": int(len(self.train_idx)),
            "n_test": int(len(self.test_idx)),
            "mean_top1_similarity": float(np.mean(self.top1_similarity)) if len(self.top1_similarity) else float("nan"),
            "median_top1_similarity": float(np.median(self.top1_similarity)) if len(self.top1_similarity) else float("nan"),
            "same_group_accuracy": float(np.mean(self.same_group)) if len(self.same_group) else float("nan"),
            "space": self.space,
            "group_col": self.group_col,
            "test_frac": self.test_frac,
            "seed": self.seed,
        }


def retrieval_split_eval(result: EmbeddingResult, *, space: str = "clip",
                         group_col: str = "entity", test_frac: float = 0.3,
                         seed: int = 42) -> RetrievalSplitResult:
    """70/30 retrieval self-recall test: split the embedded, valid rows of
    ``result`` into a 70% "database" and a 30% held-out query set (stratified
    by ``group_col`` where possible), then for every held-out row retrieve
    its nearest neighbor from the 70% via cosine similarity (vectors are
    already L2-normalized, so a dot product **is** cosine similarity — same
    trick :func:`cosine_matrix` uses). ``same_group`` flags whether that
    nearest neighbor shares the query's ``group_col`` value (e.g. same
    ``entity``) — a quick, inspectable proxy for "did the embedding space
    place related content near each other."

    Pure in-memory numpy/pandas/sklearn — no vector-database round trip, so
    it works directly off the already-computed ``result`` with no need to
    persist a second Chroma index just to evaluate one.
    """
    from sklearn.model_selection import train_test_split

    df = result.ok_frame()
    vecs = (result.clip if space == "clip" else result.minilm)[result.ok]
    if len(df) < 4:
        raise ValueError(
            f"Need at least 4 embedded rows for a 70/30 split, have {len(df)}.")

    row_pos = np.arange(len(df))
    groups = df[group_col].astype(str).to_numpy()
    # stratify only if every group has >=2 members, else sklearn raises
    _, counts = np.unique(groups, return_counts=True)
    stratify = groups if counts.min() >= 2 else None
    train_pos, test_pos = train_test_split(
        row_pos, test_size=test_frac, random_state=seed, stratify=stratify)

    train_vecs = vecs[train_pos]
    test_vecs = vecs[test_pos]
    sims = test_vecs @ train_vecs.T  # (n_test, n_train) cosine similarities
    top1_idx = sims.argmax(axis=1)
    top1_similarity = sims[np.arange(len(test_pos)), top1_idx]
    same_group = groups[train_pos][top1_idx] == groups[test_pos]

    return RetrievalSplitResult(
        train_idx=train_pos, test_idx=test_pos, top1_idx=top1_idx,
        top1_similarity=top1_similarity, same_group=same_group,
        space=space, group_col=group_col, test_frac=test_frac, seed=seed)


def plot_retrieval_split(split: RetrievalSplitResult,
                         title: str = "70/30 retrieval split — top-1 similarity"):
    """Histogram of :attr:`RetrievalSplitResult.top1_similarity`, coloured by
    whether the nearest neighbor shared the query's ``group_col``."""
    import plotly.express as px

    d = pd.DataFrame({
        "top1_similarity": split.top1_similarity,
        "same_group": np.where(split.same_group, "same group", "different group"),
    })
    fig = px.histogram(d, x="top1_similarity", color="same_group", nbins=20,
                       barmode="overlay", opacity=0.75,
                       color_discrete_map={"same group": "#2ca02c",
                                           "different group": "#d62728"},
                       title=title)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title="cosine similarity to nearest neighbor in the 70% database",
                      yaxis_title="held-out (30%) rows")
    return fig


def _band(cosine_distance: float) -> str:
    if cosine_distance < 0.15:
        return "very close"
    if cosine_distance < 0.30:
        return "aligned"
    if cosine_distance < 0.45:
        return "moderate gap"
    return "large gap"


_GAP_TEMPLATES: dict[tuple[str, str], dict[str, str]] = {
    ("focal_brand", "user"): {
        "very close": "Brand-published imagery closely matches how customers actually "
                      "photograph and talk about the product. Expectations set by "
                      "marketing are being met on delivery — low expectation-gap and "
                      "return risk from this dimension.",
        "aligned": "Brand and customer visual/semantic worlds are broadly aligned; a "
                   "small stylistic distance is normal. Watch which sub-segments drive it.",
        "moderate gap": "A noticeable disconnect between the brand's presented aesthetic "
                        "and lived customer content — a classic driver of 'looks different "
                        "in person' returns. Review styling, lighting and model "
                        "representativeness.",
        "large gap": "Marketing imagery and real customer experience diverge sharply. High "
                     "risk of expectation-driven returns, review complaints and "
                     "greenwashing-style credibility loss. Prioritise closing this gap.",
    },
    ("focal_brand", "industry"): {
        "very close": "The brand's visual language is essentially the category norm — safe, "
                      "but weak differentiation. Make sure brand assets carry distinctive cues.",
        "aligned": "On-trend with the category while keeping some distinctiveness — a healthy "
                   "position.",
        "moderate gap": "The brand sits noticeably apart from the industry mainstream: "
                        "differentiation if intentional, drift if not. Validate against "
                        "target-customer taste.",
        "large gap": "The brand is a visual outlier versus the category. Strong "
                     "differentiation play — check it is not alienating mainstream luxury / "
                     "sustainable buyers.",
    },
    ("focal_brand", "influencer"): {
        "very close": "Influencer content is highly on-brand — partnerships are reinforcing "
                      "the brand aesthetic.",
        "aligned": "Influencer output is mostly consistent with the brand; some creative "
                   "latitude is expected and healthy.",
        "moderate gap": "Influencer content is drifting from the brand aesthetic. Tighten "
                        "briefs and asset kits, or paid reach builds an off-brand impression.",
        "large gap": "Influencer partnerships are visually off-brand. Spend may be generating "
                     "awareness that does not convert to brand equity — revisit creator "
                     "selection and guidelines.",
    },
    ("focal_brand", "competitor"): {
        "very close": "The brand and this competitor are near-indistinguishable in the shared "
                      "space — a positioning collision; compete on price/service or "
                      "re-differentiate.",
        "aligned": "The brand and competitor overlap substantially — expect direct "
                   "consideration-set competition.",
        "moderate gap": "Clear blue water between the brand and this competitor — a "
                        "defensible distinct position.",
        "large gap": "The brand and competitor occupy very different visual/semantic "
                     "territory — little head-to-head overlap on this dimension.",
    },
}


def _gap_readout(side_a: str, side_b: str, band: str) -> str:
    key = ((side_a, side_b) if (side_a, side_b) in _GAP_TEMPLATES
           else (side_b, side_a) if (side_b, side_a) in _GAP_TEMPLATES else None)
    if key is not None:
        return _GAP_TEMPLATES[key][band]
    generic = {
        "very close": f"'{side_a}' and '{side_b}' occupy almost the same region of the "
                      "shared multimodal space — near-identical positioning.",
        "aligned": f"'{side_a}' and '{side_b}' are close in the shared space — broadly "
                   "consistent positioning with minor differences.",
        "moderate gap": f"'{side_a}' and '{side_b}' sit a moderate distance apart — a real "
                        "difference in how each is represented.",
        "large gap": f"'{side_a}' and '{side_b}' are far apart — substantially different "
                     "visual/semantic worlds.",
    }
    return generic[band]


_RELATIVE_READOUT = {
    "closest": "Among the closest pairs in this set — the most direct overlap in look and "
               "messaging, so differentiation matters most here.",
    "typical": "A typical distance for this set of brands.",
    "most distinct": "Among the most distinct pairs in this set — the clearest difference in "
                     "look and messaging.",
}


def gap_analysis(centroids: pd.DataFrame,
                 pairs: Iterable[tuple[str, str]],
                 roles: dict[str, str] | None = None,
                 relative: bool = False) -> pd.DataFrame:
    """Distances between chosen centroid pairs with a plain-English strategic
    readout. Columns: ``side_a, side_b, cosine_similarity, cosine_distance,
    euclidean_distance, band, interpretation``.

    Centroids may be per role (``focal_brand``, ``competitor`` …) or per
    brand; for brand centroids pass ``roles`` (brand -> role) so the readout
    uses the matching role-pair wording (e.g. focal brand vs competitor).

    ``relative=True`` bands each pair against the distances between *all*
    centroids given (bottom quarter = closest, top quarter = most distinct).
    Use it for brand centroids: averages over hundreds of posts in the same
    category all sit close together, so fixed distance bands would call every
    pair "very close"."""
    roles = roles or {}
    cm = cosine_matrix(centroids)
    arr = centroids.to_numpy()
    order = {lab: k for k, lab in enumerate(centroids.index)}
    all_d = 1.0 - cm.to_numpy()[np.triu_indices(len(cm), k=1)]
    lo_cut, hi_cut = (np.quantile(all_d, [0.25, 0.75]) if len(all_d) else (0.0, 1.0))
    recs: list[dict] = []
    for a, b in pairs:
        if a not in order or b not in order:
            continue
        cs = float(cm.loc[a, b])
        cd = 1.0 - cs
        eu = float(np.linalg.norm(arr[order[a]] - arr[order[b]]))
        if relative:
            band = ("closest" if cd <= lo_cut else "most distinct" if cd >= hi_cut
                    else "typical")
        else:
            band = _band(cd)
        recs.append({
            "side_a": a, "side_b": b,
            "cosine_similarity": round(cs, 4),
            "cosine_distance": round(cd, 4),
            "euclidean_distance": round(eu, 4),
            "band": band,
            "interpretation": (_RELATIVE_READOUT[band] if relative
                               else _gap_readout(roles.get(a, a), roles.get(b, b), band)),
        })
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# figures (plotly)
# --------------------------------------------------------------------------- #
def plot_embedding_scatter(coords: np.ndarray, df: pd.DataFrame,
                           color_col: str = "entity_role",
                           centroid_col: str | None = "entity",
                           title: str = "Shared multimodal embedding space (2-D)"):
    """Scatter of the 2-D projection, coloured by ``color_col``; optional
    centroid stars per ``centroid_col``."""
    import plotly.express as px
    import plotly.graph_objects as go

    d = df.copy()
    d["x"], d["y"] = np.asarray(coords)[:, 0], np.asarray(coords)[:, 1]
    d["preview"] = d["text"].astype(str).str.slice(0, 140)
    if color_col in d.columns:
        d[color_col] = d[color_col].astype(str)
    fig = px.scatter(
        d, x="x", y="y", color=color_col if color_col in d.columns else None,
        opacity=0.75, title=title,
        hover_data={"id": True, "entity": True, "source": True, "modality": True,
                    "emb_source": True, "preview": True, "x": False, "y": False},
    )
    if centroid_col and centroid_col in d.columns:
        cen = d.groupby(centroid_col)[["x", "y"]].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=cen["x"], y=cen["y"], mode="markers+text", text=cen[centroid_col],
            textposition="top center", name=f"{centroid_col} centroid",
            marker=dict(symbol="star", size=16, color="black",
                        line=dict(width=1, color="white")),
            hoverinfo="text"))
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend_title=str(color_col))
    return fig


def plot_centroid_heatmap(cos_df: pd.DataFrame,
                          title: str = "Centroid cosine similarity"):
    """Heatmap of a :func:`cosine_matrix` result."""
    import plotly.express as px

    vals = cos_df.to_numpy()
    off = vals[~np.eye(len(vals), dtype=bool)] if len(vals) > 1 else vals.ravel()
    zmin = float(off.min()) if off.size else -1.0
    fig = px.imshow(cos_df, text_auto=".2f", aspect="auto", zmin=zmin, zmax=1,
                    color_continuous_scale="Reds", title=title)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def plot_gap_bars(gap_df: pd.DataFrame, title: str = "Gap analysis — cosine distance"):
    """Horizontal bar of cosine distance per centroid pair, coloured by band."""
    import plotly.express as px

    d = gap_df.copy()
    d["pair"] = d["side_a"] + "  ↔  " + d["side_b"]
    fig = px.bar(d, x="cosine_distance", y="pair", orientation="h", color="band",
                 category_orders={"band": ["very close", "aligned", "moderate gap",
                                           "large gap", "closest", "typical",
                                           "most distinct"]},
                 color_discrete_map={"very close": "#2ca02c", "aligned": "#98df8a",
                                     "moderate gap": "#ff7f0e", "large gap": "#d62728",
                                     "closest": "#9d174d", "typical": "#9ca3af",
                                     "most distinct": "#0f766e"},
                 labels={"cosine_distance": "distance", "band": ""},
                 title=title, range_x=[0, max(0.6, float(d["cosine_distance"].max() or 0) + 0.05)])
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), yaxis_title="")
    return fig


# --------------------------------------------------------------------------- #
# ChromaDB persistence
# --------------------------------------------------------------------------- #
_CDN_HOSTS = ("fbcdn.net", "cdninstagram.com")


def row_link(row) -> str:
    """Public link to the original item (Instagram post, Reddit comment,
    review page …), or ``""``. Never an expiring CDN media link."""
    try:
        meta = json.loads(row.get("meta_json") or "{}")
    except (TypeError, ValueError):
        meta = {}
    if row.get("source") == "instagram_post":
        if meta.get("url"):
            return str(meta["url"])
        if meta.get("shortCode"):
            return f"https://www.instagram.com/p/{meta['shortCode']}/"
    media = str(row.get("media_url") or "")
    if media.startswith("http") and not any(h in media for h in _CDN_HOSTS):
        return media
    return ""


def row_thumbnail(row) -> str:
    """Something displayable for a visual row: the stored local image, or —
    for video posts — the post's cover image served from its permalink."""
    media = str(row.get("media_url") or "")
    if row.get("modality") == "image" and media and not media.startswith("http"):
        return media
    if row.get("modality") in ("image", "video") and row.get("source") == "instagram_post":
        link = row_link(row)
        if link:
            return link.rstrip("/") + "/media/?size=l"
    return ""


def _row_to_metadata(row: pd.Series) -> dict:
    """Flatten a corpus row to Chroma-safe metadata (str / int / float / bool)."""
    meta: dict = {}
    from src import privacy
    for key in ("id", "modality", "source", "entity", "entity_role", "media_url",
                "meta_json", "emb_source", "voice"):
        meta[key] = str(row.get(key) or "")
    meta["meta_json"] = privacy.strip_identity(row.get("meta_json"))
    for key in ("likes", "comments"):
        val = row.get(key)
        meta[key] = int(val) if pd.notna(val) else -1
    dt = row.get("date")
    meta["date"] = "" if pd.isna(dt) else pd.Timestamp(dt).isoformat()
    meta["link"] = row_link(row)
    meta["thumbnail"] = row_thumbnail(row)
    return meta


def _documents(df: pd.DataFrame) -> list[str]:
    """Searchable text as stored in the index, with e-mails, phone numbers and
    (for audience sources) @handles masked — see :mod:`src.privacy`."""
    from src import privacy
    col = "search_text" if "search_text" in df.columns else "text"
    return [privacy.redact_text(t, src) for t, src in
            zip(df[col].fillna("").astype(str), df["source"].astype(str))]


def save_embeddings(result: EmbeddingResult, directory, fingerprint: str) -> None:
    """Store a computed :class:`EmbeddingResult` so it can be reloaded instantly
    for the same corpus (matched by *fingerprint*)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "clip.npy", result.clip.astype("float32"))
    np.save(d / "minilm.npy", result.minilm.astype("float32"))
    result.df[["id", "emb_ok", "emb_note", "emb_source"]].to_csv(d / "rows.csv", index=False)
    (d / "meta.json").write_text(json.dumps({
        "fingerprint": fingerprint, "clip_model": result.clip_model,
        "text_model": result.text_model, "dim_clip": result.dim_clip,
        "dim_text": result.dim_text, "n_rows": len(result.df)}, indent=2), encoding="utf-8")


def load_embeddings(directory, corpus: pd.DataFrame, fingerprint: str) -> EmbeddingResult | None:
    """Reload stored embeddings if they were built from exactly this corpus;
    ``None`` otherwise (missing, or the data has changed since)."""
    d = Path(directory)
    try:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if meta.get("fingerprint") != fingerprint:
        return None
    rows = pd.read_csv(d / "rows.csv", keep_default_na=False)
    if rows["id"].astype(str).tolist() != corpus["id"].astype(str).tolist():
        return None
    df = corpus.reset_index(drop=True).copy()
    df["emb_ok"] = rows["emb_ok"].astype(str).str.lower().eq("true").to_numpy()
    df["emb_note"] = rows["emb_note"].astype(str).to_numpy()
    df["emb_source"] = rows["emb_source"].astype(str).to_numpy()
    return EmbeddingResult(df=df, clip=np.load(d / "clip.npy"), minilm=np.load(d / "minilm.npy"),
                           clip_model=meta["clip_model"], text_model=meta["text_model"],
                           dim_clip=int(meta["dim_clip"]), dim_text=int(meta["dim_text"]))


INDEX_META = "index_meta.json"


def index_fingerprint(persist_dir: str = ".chroma") -> str | None:
    """Fingerprint of the corpus the search index at *persist_dir* was built
    from (written by :func:`persist_to_chroma`), or ``None``."""
    try:
        return json.loads((Path(persist_dir) / INDEX_META).read_text(encoding="utf-8")).get(
            "fingerprint")
    except (OSError, ValueError):
        return None


def persist_to_chroma(result: EmbeddingResult, persist_dir: str = ".chroma",
                      clip_collection: str = "corpus_clip",
                      text_collection: str = "corpus_text",
                      reset: bool = True, fingerprint: str | None = None) -> dict:
    """Persist embeddings to a local ChromaDB (cosine space), full schema as
    metadata. Writes two collections:

    * ``clip_collection``  — every successfully embedded row, CLIP space
      (visual retrieval uses its image/video rows)
    * ``text_collection``  — rows with text, MiniLM space

    ``reset`` (default on) rebuilds both collections from scratch so the index
    always mirrors exactly this result — additive writes leave rows from older
    data behind. ``fingerprint`` is recorded next to the index so the app can
    tell whether it matches the current data.

    Returns a summary dict (collection names, counts, dims, path).
    """
    try:
        import chromadb
    except ImportError as exc:
        raise ImportError(CHROMA_HINT) from exc

    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    if reset:
        for name in (clip_collection, text_collection):
            try:
                client.delete_collection(name)
            except Exception:  # noqa: BLE001
                pass

    summary: dict = {"persist_dir": str(Path(persist_dir).resolve())}

    ok = result.ok
    df_ok = result.df[ok]
    clip_col = client.get_or_create_collection(
        clip_collection, metadata={"hnsw:space": "cosine"})
    if len(df_ok):
        clip_col.upsert(
            ids=df_ok["id"].astype(str).tolist(),
            embeddings=result.clip[ok].tolist(),
            documents=_documents(df_ok),
            metadatas=[_row_to_metadata(r) for _, r in df_ok.iterrows()])
    summary["clip_collection"] = {"name": clip_collection, "count": clip_col.count(),
                                  "dim": result.dim_clip}

    text_mask = np.abs(result.minilm).sum(axis=1) > 0
    df_text = result.df[text_mask]
    text_col = client.get_or_create_collection(
        text_collection, metadata={"hnsw:space": "cosine"})
    if len(df_text):
        text_col.upsert(
            ids=df_text["id"].astype(str).tolist(),
            embeddings=result.minilm[text_mask].tolist(),
            documents=_documents(df_text),
            metadatas=[_row_to_metadata(r) for _, r in df_text.iterrows()])
    summary["text_collection"] = {"name": text_collection, "count": text_col.count(),
                                  "dim": result.dim_text}
    (Path(persist_dir) / INDEX_META).write_text(json.dumps({
        "fingerprint": fingerprint, "clip_count": summary["clip_collection"]["count"],
        "text_count": summary["text_collection"]["count"]}, indent=2), encoding="utf-8")
    summary["fingerprint"] = fingerprint
    return summary
