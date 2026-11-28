"""Privacy guardrails for text and metadata that leave the raw data files.

No Streamlit code. The raw data files keep the original records (the scraped
public content, including account names). Everything derived from them for
search and for the language model goes through this module:

* ``redact_text``  masks e-mail addresses and phone numbers everywhere, and
  masks @handles in audience text (comments, Reddit, reviews) — people who
  did not choose to be part of a brand analysis. Brand-authored posts keep
  their @mentions (credits to photographers, stylists and partner brands are
  business information).
* ``strip_identity`` removes account identifiers (usernames, owner ids, full
  names) from a record's ``meta_json`` before it is stored in the search index.
"""
from __future__ import annotations

import json
import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Indian mobiles (optionally +91 / 0 prefix, with spaces or dashes) and other
# long digit runs that look like phone numbers
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
_HANDLE = re.compile(r"(?<![\w.])@[A-Za-z0-9_.]{3,30}")

AUDIENCE_SOURCES = {"instagram_comment", "instagram_hashtag", "reddit", "review",
                    "support_ticket"}

_IDENTITY_KEY_PARTS = ("username", "owner", "fullname", "reddit user", "reviewer",
                       "author", "userid", "user_id", "profilepic", "coauthor",
                       "taggedusers", "mentions")


def redact_text(text: str, source: str = "") -> str:
    """Mask e-mails and phone numbers; mask @handles in audience sources."""
    if not text:
        return text
    out = _EMAIL.sub("[email]", text)
    out = _PHONE.sub("[phone]", out)
    if source in AUDIENCE_SOURCES:
        out = _HANDLE.sub("@user", out)
    return out


def is_identity_key(key: str) -> bool:
    k = str(key).lower()
    return any(p in k for p in _IDENTITY_KEY_PARTS)


def strip_identity(meta_json) -> str:
    """``meta_json`` without any account-identifying fields."""
    try:
        meta = json.loads(meta_json) if isinstance(meta_json, str) and meta_json.strip() else {}
    except (TypeError, ValueError):
        return "{}"
    return json.dumps({k: v for k, v in meta.items() if not is_identity_key(k)},
                      ensure_ascii=False, default=str)
