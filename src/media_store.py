"""Permanent local store for Instagram post images.

Apify's ``displayUrl`` CDN links are signed and expire within days, so they
can't be used to embed real pixels later. A post's permalink
(``instagram.com/p/<shortcode>/``) plus ``/media/?size=l`` returns the post's
image (for video posts: the cover frame) without login, so we download each
image once and keep it under ``<root>/<entity_slug>/<shortcode>.jpg``.

No Streamlit code. Notebook use::

    from src import media_store
    manifest = media_store.download_instagram_media(corpus, "data/real/anita_dongre/media")
    corpus = media_store.attach_local_media(corpus, "data/real/anita_dongre/media")
"""
from __future__ import annotations

import io
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
_SHORTCODE_RE = re.compile(r"/(?:p|reel|tv)/([^/?#]+)")
MANIFEST_NAME = "media_manifest.csv"


def entity_slug(entity: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(entity).lower()).strip("_")


def _meta(meta_json) -> dict:
    try:
        return json.loads(meta_json) if isinstance(meta_json, str) else {}
    except (ValueError, TypeError):
        return {}


def shortcode_of(row: pd.Series) -> str | None:
    """Instagram shortcode from ``meta_json`` (``shortCode`` or the permalink ``url``)."""
    m = _meta(row.get("meta_json"))
    for key in ("shortCode", "shortcode"):
        if m.get(key):
            return str(m[key])
    hit = _SHORTCODE_RE.search(str(m.get("url") or ""))
    return hit.group(1) if hit else None


def local_path(root, entity: str, shortcode: str) -> Path:
    return Path(root) / entity_slug(entity) / f"{shortcode}.jpg"


def _fetch_image(shortcode: str, timeout: int) -> bytes | None:
    from PIL import Image
    url = f"https://www.instagram.com/p/{shortcode}/media/?size=l"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        Image.open(io.BytesIO(data)).verify()
        return data
    except Exception:  # noqa: BLE001 - network is flaky; failures are recorded, not raised
        return None


def download_instagram_media(df: pd.DataFrame, root, *, delay: float = 0.5,
                             timeout: int = 20, progress=None) -> pd.DataFrame:
    """Download one image per ``instagram_post`` **image** row into ``root`` (skipping
    files already on disk) and write/refresh ``root/media_manifest.csv``.

    Returns the manifest: ``entity, shortcode, modality, permalink, path, status``
    where status is ``cached`` | ``downloaded`` | ``failed`` | ``no_shortcode``.
    """
    root = Path(root)
    posts = df[(df["source"] == "instagram_post") & (df["modality"] == "image")]
    records = []
    for n, (_, row) in enumerate(posts.iterrows(), 1):
        sc = shortcode_of(row)
        rec = {"entity": row["entity"], "shortcode": sc, "modality": row["modality"],
               "permalink": f"https://www.instagram.com/p/{sc}/" if sc else "",
               "path": "", "status": "no_shortcode"}
        if sc:
            path = local_path(root, row["entity"], sc)
            if path.exists():
                rec.update(path=str(path), status="cached")
            else:
                data = _fetch_image(sc, timeout)
                if data:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    rec.update(path=str(path), status="downloaded")
                else:
                    rec["status"] = "failed"
                time.sleep(delay)
        records.append(rec)
        if progress:
            progress(n, len(posts), rec["status"])
    manifest = pd.DataFrame(records)
    root.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(root / MANIFEST_NAME, index=False)
    return manifest


def attach_local_media(df: pd.DataFrame, root) -> pd.DataFrame:
    """Point ``media_url`` of every ``instagram_post`` **image** row at its
    stored local file (original CDN link is kept in ``meta_json`` under
    ``cdn_media_url``). Video rows are deliberately left untouched — they keep
    the pre-caption pipeline. Rows without a stored file are left as is."""
    out = df.copy()
    root = Path(root)
    if not root.exists():
        return out
    for idx, row in out[(out["source"] == "instagram_post") & (out["modality"] == "image")].iterrows():
        sc = shortcode_of(row)
        if not sc:
            continue
        path = local_path(root, row["entity"], sc)
        if path.exists():
            meta = _meta(row["meta_json"])
            meta["cdn_media_url"] = row["media_url"]
            out.at[idx, "meta_json"] = json.dumps(meta, ensure_ascii=False, default=str)
            out.at[idx, "media_url"] = str(path.resolve())
    return out
