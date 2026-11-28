"""Turning post media into signal: Gemini-vision captions, caption-media
alignment, and classical pixel composition features.

No Streamlit code. Two independent, complementary techniques live here:

1. **Vision captioning** (needs a Gemini key): describe an image/video's
   *content* with an LLM, then score how closely the brand's own caption
   matches that description (``caption_media_alignment``) — the
   "Extract -> Understand -> Compare -> Explain" idea: a caption tells you
   what the brand *says*, the vision description tells you what the media
   *shows*, and the gap between them is itself a signal worth regressing on.
2. **Classical composition features** (no key, no network beyond media
   resolution): brightness/contrast/saturation/symmetry computed directly
   from pixels — cheap, deterministic, always available.

Both add new columns to a copy of the corpus and merge into
:func:`src.engagement.build_engagement_features` as ordinary predictors.

Notebook use::

    from src.vision import enrich_corpus_captions, corpus_composition_features
    enriched = enrich_corpus_captions(corpus, image_root="data/images")
    comp = corpus_composition_features(corpus, image_root="data/images")
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import embeddings
from src import rag

DEFAULT_IMAGE_PROMPT = (
    "Describe this social-media image factually in 1-2 sentences: the "
    "garment or product, setting, mood, and any visible text or branding. "
    "No speculation about brand intent or marketing strategy — just what is "
    "visibly there."
)
DEFAULT_VIDEO_PROMPT = (
    "These are sampled keyframes from one short video post, in order. "
    "Describe factually in 1-2 sentences what the video shows across the "
    "frames: subject, setting, action, and any visible text or branding. "
    "No speculation."
)
DEFAULT_MAX_TOKENS = 200
DEFAULT_OLLAMA_MODEL = "moondream"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_BLIP_MODEL = "Salesforce/blip-image-captioning-base"


# --------------------------------------------------------------------------- #
# Ollama vision (local, no key, no quota — stdlib only)
# --------------------------------------------------------------------------- #
DEFAULT_OLLAMA_TIMEOUT = 180  # cold model load can take 60-90s; a slow first real photo can add more
OLLAMA_MAX_SIDE = 768  # downscale before sending — full-res Instagram photos are needlessly slow on CPU


def _ollama_generate(prompt: str, images: list, *, model: str = DEFAULT_OLLAMA_MODEL,
                     host: str = DEFAULT_OLLAMA_HOST,
                     timeout: int = DEFAULT_OLLAMA_TIMEOUT) -> tuple[str, dict, bool, str]:
    """Multimodal generation against a local Ollama server's ``/api/generate``.

    Returns the same ``(text, usage, refused, reason)`` shape as
    :func:`rag._gemini_parse`, so callers don't need to care which provider
    answered. Raises ``RuntimeError`` (with the fix in the message) if Ollama
    isn't reachable — that's a setup problem, not a per-row failure.

    The **first** call to a given model is slow (Ollama has to load it into
    memory — 60-90s is normal even for a small model); subsequent calls
    while it stays loaded are much faster. ``timeout`` defaults high enough
    to survive that cold start. Images are downscaled so their longest side
    is at most ``OLLAMA_MAX_SIDE`` px before sending — full-resolution
    Instagram photos (1080p+) cost real minutes on CPU-only inference for no
    captioning benefit.
    """
    import base64
    import io
    import json as _json
    import urllib.error
    import urllib.request

    def _b64(img) -> str:
        img = img.convert("RGB")
        if max(img.size) > OLLAMA_MAX_SIDE:
            scale = OLLAMA_MAX_SIDE / max(img.size)
            img = img.resize((max(1, round(img.width * scale)),
                              max(1, round(img.height * scale))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    payload = {"model": model, "prompt": prompt,
              "images": [_b64(im) for im in images], "stream": False}
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=_json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read())
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Ollama not reachable at {host} — run `ollama serve`, and "
            f"`ollama pull {model}` if you haven't yet ({type(exc).__name__}: {exc}).") from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Ollama request failed: {exc}") from exc

    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(
            f"Ollama error: {data['error']} — is `{model}` pulled? "
            f"Try `ollama pull {model}`.")

    text = str((data or {}).get("response", "")).strip()
    usage = {"input_tokens": data.get("prompt_eval_count"),
             "output_tokens": data.get("eval_count")}
    if not text:
        return "", usage, True, "Ollama returned an empty response."
    return text, usage, False, ""


# --------------------------------------------------------------------------- #
# BLIP vision (local, no key, no server process — stdlib + transformers/torch)
# --------------------------------------------------------------------------- #
_BLIP_CACHE: dict[str, tuple] = {}


def _load_blip(model: str):
    """Lazy-load + cache a BLIP processor/model pair by name, so repeated
    calls in one run/session don't reload weights (mirrors how
    ``embeddings.py`` caches its sentence-transformers encoders)."""
    if model in _BLIP_CACHE:
        return _BLIP_CACHE[model]
    try:
        import torch  # noqa: F401
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except ImportError as exc:
        raise ImportError(
            "BLIP captioning needs `transformers` and `torch`: "
            "pip install transformers torch") from exc
    processor = BlipProcessor.from_pretrained(model)
    net = BlipForConditionalGeneration.from_pretrained(model)
    _BLIP_CACHE[model] = (processor, net)
    return processor, net


def _blip_generate(images: list, *, model: str = DEFAULT_BLIP_MODEL) -> tuple[str, dict, bool, str]:
    """Local BLIP captioning for one or more images (multi-frame video: each
    frame is captioned and the results joined with " / "). Returns the same
    ``(text, usage, refused, reason)`` shape as the other providers — no
    token usage to report, so ``usage`` values are ``None``. First call for
    a given ``model`` downloads and caches the weights via ``transformers``
    (~990MB for the default base model); subsequent calls reuse the
    in-process cache."""
    processor, net = _load_blip(model)
    captions = []
    for img in images:
        inputs = processor(img.convert("RGB"), return_tensors="pt")
        out_ids = net.generate(**inputs, max_new_tokens=40)
        captions.append(processor.decode(out_ids[0], skip_special_tokens=True).strip())
    text = " / ".join(c for c in captions if c)
    usage = {"input_tokens": None, "output_tokens": None}
    if not text:
        return "", usage, True, "BLIP returned an empty caption."
    return text, usage, False, ""


# --------------------------------------------------------------------------- #
# Gemini vision (reuses rag.py's dual-SDK adapter internals)
# --------------------------------------------------------------------------- #
def _gemini_vision_generate(contents: list, model: str, api_key: str | None,
                            max_tokens: int) -> tuple[str, dict, bool, str]:
    """Multimodal generation: `contents` is a list mixing prompt text and PIL
    images. Prefers `google-genai`, falls back to legacy
    `google-generativeai` — same SDK-selection and error-classification as
    `src.rag`, just with image content instead of a text-only prompt."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        genai = None

    if genai is not None:
        try:
            client = genai.Client(api_key=api_key) if api_key else genai.Client()
        except Exception as exc:  # noqa: BLE001
            raise PermissionError(
                "Gemini auth failed — set GEMINI_API_KEY / GOOGLE_API_KEY.") from exc
        try:
            resp = client.models.generate_content(
                model=model, contents=contents,
                config=types.GenerateContentConfig(
                    max_output_tokens=max_tokens, temperature=0.2))
        except Exception as exc:  # noqa: BLE001
            rag._raise_gemini(exc)
        return rag._gemini_parse(resp, model)

    try:
        import google.generativeai as ggenai
    except ImportError as exc:
        raise ImportError(rag.GEMINI_HINT) from exc
    try:
        if api_key:
            ggenai.configure(api_key=api_key)
        gmodel = ggenai.GenerativeModel(model)
        resp = gmodel.generate_content(
            contents, generation_config={"max_output_tokens": max_tokens,
                                         "temperature": 0.2})
    except Exception as exc:  # noqa: BLE001
        rag._raise_gemini(exc)
    return rag._gemini_parse(resp, model)


def caption_image(image, *, provider: str = "gemini", api_key: str | None = None,
                  model: str = rag.DEFAULT_MODEL, ollama_model: str = DEFAULT_OLLAMA_MODEL,
                  ollama_host: str = DEFAULT_OLLAMA_HOST,
                  ollama_timeout: int = DEFAULT_OLLAMA_TIMEOUT,
                  blip_model: str = DEFAULT_BLIP_MODEL, prompt: str | None = None,
                  max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
    """One-shot vision caption for a single PIL image.

    ``provider`` is ``"gemini"`` (needs ``api_key`` / ``GEMINI_API_KEY``),
    ``"ollama"`` (local, no key — needs `ollama serve` running and ``model``
    pulled; raises ``RuntimeError`` with the fix if it isn't reachable), or
    ``"blip"`` (local, no key, no server — needs `transformers`/`torch`;
    raises ``ImportError`` with the fix if missing). The first Ollama call
    for a given model is slow (cold load); ``ollama_timeout`` defaults high
    enough to survive that. Returns ``""`` on refusal/empty response rather
    than raising.
    """
    text_prompt = prompt or DEFAULT_IMAGE_PROMPT
    if provider == "ollama":
        text, _usage, refused, _reason = _ollama_generate(
            text_prompt, [image], model=ollama_model, host=ollama_host,
            timeout=ollama_timeout)
    elif provider == "blip":
        text, _usage, refused, _reason = _blip_generate([image], model=blip_model)
    else:
        text, _usage, refused, _reason = _gemini_vision_generate(
            [text_prompt, image], model, api_key, max_tokens)
    return "" if refused else text


def caption_video_keyframes(frames: list, *, provider: str = "gemini",
                            api_key: str | None = None, model: str = rag.DEFAULT_MODEL,
                            ollama_model: str = DEFAULT_OLLAMA_MODEL,
                            ollama_host: str = DEFAULT_OLLAMA_HOST,
                            ollama_timeout: int = DEFAULT_OLLAMA_TIMEOUT,
                            blip_model: str = DEFAULT_BLIP_MODEL,
                            prompt: str | None = None,
                            max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
    """One synthesized vision caption over a list of sampled PIL keyframes.
    Same ``provider`` choice as :func:`caption_image` (BLIP captions each
    frame independently and joins them with " / ", since BLIP has no notion
    of a multi-frame sequence the way Gemini/Ollama prompts do). Returns
    ``""`` on no frames / refusal / empty response."""
    if not frames:
        return ""
    text_prompt = prompt or DEFAULT_VIDEO_PROMPT
    if provider == "ollama":
        text, _usage, refused, _reason = _ollama_generate(
            text_prompt, frames, model=ollama_model, host=ollama_host,
            timeout=ollama_timeout)
    elif provider == "blip":
        text, _usage, refused, _reason = _blip_generate(frames, model=blip_model)
    else:
        text, _usage, refused, _reason = _gemini_vision_generate(
            [text_prompt, *frames], model, api_key, max_tokens)
    return "" if refused else text


# --------------------------------------------------------------------------- #
# caption <-> media alignment
# --------------------------------------------------------------------------- #
def caption_media_alignment(df: pd.DataFrame, *, text_col: str = "text",
                            vision_col: str = "vision_caption", encoder=None,
                            model_name: str = embeddings.TEXT_MODEL) -> pd.Series:
    """Cosine similarity between ``text_col`` and ``vision_col`` per row — the
    caption-media alignment score. ``NaN`` where either side is empty (no
    caption, or vision captioning was skipped/failed)."""
    a = df[text_col].fillna("").astype(str)
    b = (df[vision_col].fillna("").astype(str) if vision_col in df.columns
         else pd.Series([""] * len(df), index=df.index))
    both = (a.str.strip() != "") & (b.str.strip() != "")
    scores = pd.Series(np.nan, index=df.index, dtype="float64")
    if both.any():
        enc = encoder or embeddings.get_text_encoder(model_name)
        va = embeddings.embed_texts(a[both].tolist(), encoder=enc)
        vb = embeddings.embed_texts(b[both].tolist(), encoder=enc)
        scores.loc[both] = np.sum(va * vb, axis=1)  # both L2-normalised -> cosine
    return scores


def load_precomputed_captions_csv(src, *, key_col: str = "media_url",
                                  caption_col: str = "vision_caption") -> pd.DataFrame:
    """Read a CSV of externally-produced captions (e.g. pasted from a
    Claude/Gemini chat and saved by hand, or exported from any other tool).
    Just validates the two required columns exist — everything else is
    passed through untouched. ``src`` is a path or file-like object."""
    df = pd.read_csv(src)
    missing = [c for c in (key_col, caption_col) if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing column(s) {missing} in captions CSV — found {list(df.columns)}. "
            f"Expected at least '{key_col}' (matches corpus media_url/path) and "
            f"'{caption_col}' (the caption text).")
    return df


def apply_precomputed_captions(df: pd.DataFrame, captions, *, key_col: str = "media_url",
                               caption_col: str = "vision_caption", encoder=None,
                               model_name: str = embeddings.TEXT_MODEL,
                               compute_alignment: bool = True) -> pd.DataFrame:
    """Merge externally-produced captions into the corpus — **no API call, no
    key, no network**. Use this when captions were produced by hand (e.g.
    pasted from a Claude/Gemini chat) rather than by
    :func:`enrich_corpus_captions`.

    ``captions`` is either a ``{key -> caption}`` dict or a DataFrame with
    ``key_col``/``caption_col`` (e.g. from :func:`load_precomputed_captions_csv`).
    Matching tries an exact value in ``df[key_col]`` (default ``media_url``)
    first, then falls back to matching by filename only, so a captions file
    keyed by a bare filename still matches a corpus row whose ``media_url``
    is a full local path or URL.

    Adds the same **new** columns as :func:`enrich_corpus_captions`
    (``vision_caption``, ``vision_note``, ``text_enriched``,
    ``alignment_score``), computed identically, so downstream code (the
    engagement predictors, page 6) doesn't care which path produced them.
    Rows with no matching caption get an empty ``vision_caption`` and a
    ``vision_note`` explaining why, not a crash.

    ``compute_alignment=False`` skips ``alignment_score`` entirely (column
    is left absent) — useful to merge captions cheaply (pandas only) without
    pulling in a sentence-transformers text encoder, e.g. right after
    loading a corpus on a page that otherwise has no heavy ML dependencies.
    Call again later with ``compute_alignment=True`` (default) once an
    encoder is available to backfill it.
    """
    out = df.reset_index(drop=True).copy()
    if isinstance(captions, pd.DataFrame):
        cap_map = {str(k): str(v) for k, v in
                  zip(captions[key_col], captions[caption_col])}
    else:
        cap_map = {str(k): str(v) for k, v in captions.items()}
    by_basename = {Path(k).name: v for k, v in cap_map.items()}

    def _match(raw_key) -> str:
        key = str(raw_key)
        if key in cap_map:
            return cap_map[key]
        return by_basename.get(Path(key).name, "")

    matched = out[key_col].apply(_match)
    out["vision_caption"] = matched
    out["vision_note"] = np.where(matched.str.strip() == "",
                                  "no precomputed caption for this row", "")
    texts_all = out["text"].fillna("").astype(str).tolist()
    out["text_enriched"] = [t if t.strip() else v
                            for t, v in zip(texts_all, matched)]
    if compute_alignment:
        out["alignment_score"] = caption_media_alignment(
            out, text_col="text", vision_col="vision_caption", encoder=encoder,
            model_name=model_name)
    return out


def _media_cache_key(path: Path, *, provider: str = "gemini", model: str = "") -> str:
    """Cheap, stable cache key for a local media file (path + size + mtime —
    avoids reading multi-MB files just to hash their bytes), scoped to
    ``provider``/``model`` so switching providers never serves a caption from
    a different model."""
    st = path.stat()
    raw = f"{provider}:{model}:{path.resolve()}:{st.st_size}:{st.st_mtime_ns}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _load_vision_cache(cache_dir: str) -> dict:
    p = Path(cache_dir) / "captions.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}


def _save_vision_cache(cache_dir: str, cache: dict) -> None:
    p = Path(cache_dir)
    p.mkdir(parents=True, exist_ok=True)
    try:
        (p / "captions.json").write_text(json.dumps(cache), encoding="utf-8")
    except OSError:
        pass  # cache is a pure optimisation — never let it break the run


def _provider_model(provider: str, model: str, ollama_model: str, blip_model: str) -> str:
    """The model name that actually identifies a captioning run, for cache
    scoping — depends on which provider is active."""
    if provider == "ollama":
        return ollama_model
    if provider == "blip":
        return blip_model
    return model


def enrich_corpus_captions(df: pd.DataFrame, *, provider: str = "gemini",
                           api_key: str | None = None, model: str = rag.DEFAULT_MODEL,
                           ollama_model: str = DEFAULT_OLLAMA_MODEL,
                           ollama_host: str = DEFAULT_OLLAMA_HOST,
                           ollama_timeout: int = DEFAULT_OLLAMA_TIMEOUT,
                           blip_model: str = DEFAULT_BLIP_MODEL, image_root=None,
                           video_root=None, download_remote: bool = False,
                           apify_token: str | None = None,
                           media_cache_dir: str = ".media_cache",
                           vision_cache_dir: str = ".vision_cache",
                           n_keyframes: int = 4, max_items: int | None = None,
                           max_downloads: int | None = None,
                           text_encoder=None, progress=None) -> pd.DataFrame:
    """Caption every image/video row with resolvable media via vision, then
    score caption-media alignment.

    ``provider`` is ``"gemini"`` (cloud, needs ``api_key``), ``"ollama"``
    (local, free, no key — needs `ollama serve` running and ``ollama_model``
    pulled, e.g. ``ollama pull moondream``), or ``"blip"`` (local, free, no
    key, no server process — needs `transformers`/`torch`; first call
    downloads ``blip_model``'s weights).

    Adds four **new** columns (never mutates ``text``):

    * ``vision_caption``  — the model's description of the media ("" on skip/fail)
    * ``vision_note``     — why captioning was skipped/failed ("" on success)
    * ``text_enriched``   — ``text`` if non-empty, else ``vision_caption``
    * ``alignment_score`` — cosine(``text``, ``vision_caption``); ``NaN``
      unless both sides are non-empty

    **Quota control** — every caption is cached on disk under
    ``vision_cache_dir``, keyed by the resolved media file's path/size/mtime
    *and* by ``provider``/model, so re-running this on the same corpus (e.g.
    after changing an unrelated setting) costs **zero** additional calls for
    unchanged media, and switching provider/model never serves a stale
    caption from a different one. ``max_items`` caps how many *new*
    (uncached) calls this run makes; rows beyond the cap are left for a
    future run rather than spent now — pass ``None`` for no cap. Ollama has
    no metered quota, but the cap and cache still bound wall-clock time on a
    CPU-only laptop.

    A missing Gemini SDK, or an unreachable Ollama server, raises
    immediately (``ImportError`` / ``RuntimeError`` — same failure for every
    row, a setup problem); any other per-row error is caught and recorded in
    ``vision_note`` rather than aborting the batch.
    """
    out = df.reset_index(drop=True).copy()
    n = len(out)
    vision_caption = [""] * n
    vision_note = [""] * n
    texts_all = out["text"].fillna("").astype(str).tolist()
    modality = out["modality"].astype(str).to_numpy()
    idx = [i for i in range(n) if modality[i] in ("image", "video")]
    total = max(1, len(idx))
    cache = _load_vision_cache(vision_cache_dir)
    cache_dirty = False
    api_calls_made = 0
    download_counter = [0]

    for done, i in enumerate(idx, 1):
        row = out.iloc[i]
        try:
            if modality[i] == "image":
                path = embeddings._resolve_or_fetch_media_path(
                    row, image_root, "image", download_remote=download_remote,
                    apify_token=apify_token, media_cache_dir=media_cache_dir,
                    max_downloads=max_downloads, download_counter=download_counter)
                if path is None:
                    vision_note[i] = "no resolvable image"
                    continue
                key = _media_cache_key(
                    path, provider=provider,
                    model=_provider_model(provider, model, ollama_model, blip_model))
                if key in cache:
                    vision_caption[i] = cache[key]
                elif max_items is not None and api_calls_made >= max_items:
                    vision_note[i] = "skipped (max_items cap reached this run)"
                else:
                    from PIL import Image
                    cap = caption_image(Image.open(path).convert("RGB"), provider=provider,
                                        api_key=api_key, model=model, ollama_model=ollama_model,
                                        ollama_host=ollama_host, ollama_timeout=ollama_timeout,
                                        blip_model=blip_model)
                    api_calls_made += 1
                    if cap.strip():
                        vision_caption[i] = cap.strip()
                        cache[key] = cap.strip()
                        cache_dirty = True
                    else:
                        vision_note[i] = "empty/refused response"
            else:
                path = embeddings._resolve_or_fetch_media_path(
                    row, video_root, "video", download_remote=download_remote,
                    apify_token=apify_token, media_cache_dir=media_cache_dir,
                    max_downloads=max_downloads, download_counter=download_counter)
                if path is None:
                    vision_note[i] = "no resolvable video"
                    continue
                key = _media_cache_key(
                    path, provider=provider,
                    model=_provider_model(provider, model, ollama_model, blip_model))
                if key in cache:
                    vision_caption[i] = cache[key]
                elif max_items is not None and api_calls_made >= max_items:
                    vision_note[i] = "skipped (max_items cap reached this run)"
                else:
                    frames = embeddings.sample_keyframes(path, n=n_keyframes)
                    if not frames:
                        vision_note[i] = "no keyframes extracted"
                    else:
                        cap = caption_video_keyframes(
                            frames, provider=provider, api_key=api_key, model=model,
                            ollama_model=ollama_model, ollama_host=ollama_host,
                            ollama_timeout=ollama_timeout, blip_model=blip_model)
                        api_calls_made += 1
                        if cap.strip():
                            vision_caption[i] = cap.strip()
                            cache[key] = cap.strip()
                            cache_dirty = True
                        else:
                            vision_note[i] = "empty/refused response"
        except (ImportError, RuntimeError):
            raise  # setup problem (missing SDK / Ollama unreachable) — fail fast, not per-row
        except Exception as exc:  # noqa: BLE001 - never crash the batch
            vision_note[i] = f"{type(exc).__name__}: {exc}"
        if progress:
            progress(done, total, f"Vision caption {done}/{total} "
                                  f"({api_calls_made} API call(s) made)")

    if cache_dirty:
        _save_vision_cache(vision_cache_dir, cache)

    out["vision_caption"] = vision_caption
    out["vision_note"] = vision_note
    out["text_enriched"] = [t if t.strip() else v
                            for t, v in zip(texts_all, vision_caption)]
    out["alignment_score"] = caption_media_alignment(
        out, text_col="text", vision_col="vision_caption", encoder=text_encoder)
    return out


# --------------------------------------------------------------------------- #
# classical pixel composition features (no LLM, no key, no network)
# --------------------------------------------------------------------------- #
def image_composition_features(image) -> dict:
    """Brightness / contrast / saturation / colourfulness / symmetry computed
    directly from pixels (PIL + numpy only).

    Rule-of-thirds, diagonal-dominance and figure-ground are **not**
    implemented here — doing them properly needs an object/saliency
    detector, which is out of scope; a crude approximation would be
    misleading, so they're simply omitted rather than faked.
    """
    img = image.convert("RGB")
    arr = np.asarray(img, dtype="float64")
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    brightness = float(luminance.mean())
    contrast = float(luminance.std())

    hsv = np.asarray(img.convert("HSV"), dtype="float64")
    saturation = float(hsv[..., 1].mean())
    colorfulness = float(np.mean([r.std(), g.std(), b.std()]))

    # symmetry: downscale to a small grayscale thumbnail, compare the left
    # half to a horizontal mirror of the right half
    thumb = img.convert("L").resize((64, 64))
    garr = np.asarray(thumb, dtype="float64")
    half = garr.shape[1] // 2
    left, right = garr[:, :half], garr[:, -half:][:, ::-1]
    symmetry_score = float(max(0.0, 1.0 - np.abs(left - right).mean() / 255.0))

    return {"brightness": brightness, "contrast": contrast, "saturation": saturation,
           "colorfulness": colorfulness, "symmetry_score": symmetry_score}


_COMPOSITION_COLS = ("img_brightness", "img_contrast", "img_saturation",
                    "img_colorfulness", "img_symmetry")
_FEATURE_KEYS = ("brightness", "contrast", "saturation", "colorfulness", "symmetry_score")


def corpus_composition_features(df: pd.DataFrame, *, image_root=None, video_root=None,
                                download_remote: bool = False,
                                apify_token: str | None = None,
                                media_cache_dir: str = ".media_cache",
                                max_downloads: int | None = None,
                                n_keyframes: int = 4, progress=None) -> pd.DataFrame:
    """Per-row classical composition features for image/video rows with
    resolvable media (video rows average their sampled keyframes' features).
    No API key, no LLM call. Rows without resolvable media get ``NaN``
    columns, never raised. ``max_downloads`` bounds new network fetches for
    ``download_remote`` the same way as :func:`src.embeddings.embed_corpus`."""
    from PIL import Image

    out = df.reset_index(drop=True)
    n = len(out)
    modality = out["modality"].astype(str).to_numpy()
    idx = [i for i in range(n) if modality[i] in ("image", "video")]
    total = max(1, len(idx))
    row_feats: list[dict | None] = [None] * n
    download_counter = [0]

    for done, i in enumerate(idx, 1):
        row = out.iloc[i]
        try:
            if modality[i] == "image":
                path = embeddings._resolve_or_fetch_media_path(
                    row, image_root, "image", download_remote=download_remote,
                    apify_token=apify_token, media_cache_dir=media_cache_dir,
                    max_downloads=max_downloads, download_counter=download_counter)
                if path is not None:
                    row_feats[i] = image_composition_features(Image.open(path))
            else:
                path = embeddings._resolve_or_fetch_media_path(
                    row, video_root, "video", download_remote=download_remote,
                    apify_token=apify_token, media_cache_dir=media_cache_dir,
                    max_downloads=max_downloads, download_counter=download_counter)
                frames = embeddings.sample_keyframes(path, n=n_keyframes) if path else []
                if frames:
                    per_frame = [image_composition_features(f) for f in frames]
                    row_feats[i] = {k: float(np.mean([f[k] for f in per_frame]))
                                    for k in _FEATURE_KEYS}
        except Exception:  # noqa: BLE001 - never crash the batch
            row_feats[i] = None
        if progress:
            progress(done, total, f"Composition features {done}/{total}")

    data = {"id": out["id"].tolist()}
    for out_col, key in zip(_COMPOSITION_COLS, _FEATURE_KEYS):
        data[out_col] = [row_feats[i][key] if row_feats[i] else float("nan")
                         for i in range(n)]
    return pd.DataFrame(data)
