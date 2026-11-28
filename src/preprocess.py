"""Configurable, notebook-importable text-preprocessing pipeline.

No Streamlit code lives here. Typical notebook use::

    from src.preprocess import PreprocessConfig, preprocess_corpus
    clean = preprocess_corpus(corpus, PreprocessConfig(lemmatize=True))

The cleaned text is written to a **new** column (default ``clean_text``); every
original column is preserved unchanged. A companion ``<out_col>_tokens`` column
holds the token list for downstream use.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Sequence

import pandas as pd

SPACY_HINT = (
    "spaCy + the English model are required for lemmatization / POS filtering. "
    "Install with `pip install spacy` then "
    "`python -m spacy download en_core_web_sm`."
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF\U0001F900-\U0001F9FF\U0000FE00-\U0000FE0F"
    "\U00002190-\U000021FF\U00002300-\U000023FF]+",
    flags=re.UNICODE,
)

_FALLBACK_STOPWORDS: frozenset[str] = frozenset("""
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can can't cannot could couldn't did didn't do
does doesn't doing don't down during each few for from further had hadn't has hasn't
have haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's whom
why why's will with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


@dataclass
class PreprocessConfig:
    """Every knob exposed by the Preprocessing page.

    Serialisable via :func:`config_to_dict` for the reproducibility manifest.
    """
    lowercase: bool = True
    strip_urls: bool = True
    strip_emojis: bool = True
    strip_special_chars: bool = True
    remove_stopwords: bool = True
    custom_stopwords: tuple[str, ...] = ()
    tokenize: str = "word"            # word | sentence | regex
    regex_pattern: str = r"\w+"
    stemmer: str | None = None        # porter | snowball | lancaster | None
    lemmatize: bool = False           # spaCy
    ngram_range: tuple[int, int] = (1, 1)
    pos_filter: bool = False
    keep_nouns: bool = True
    keep_verbs: bool = True
    keep_adjectives: bool = True
    keep_adverbs: bool = True
    keep_pronouns: bool = False
    language: str = "english"
    min_token_len: int = 2


def config_to_dict(cfg: PreprocessConfig) -> dict:
    """JSON-serialisable view of a config (tuples -> lists)."""
    data = asdict(cfg)
    data["custom_stopwords"] = list(cfg.custom_stopwords)
    data["ngram_range"] = list(cfg.ngram_range)
    return data


def config_from_dict(data: dict) -> PreprocessConfig:
    """Inverse of :func:`config_to_dict`."""
    data = dict(data)
    if "custom_stopwords" in data:
        data["custom_stopwords"] = tuple(data["custom_stopwords"])
    if "ngram_range" in data:
        data["ngram_range"] = tuple(data["ngram_range"])
    valid = set(PreprocessConfig.__dataclass_fields__)
    return PreprocessConfig(**{k: v for k, v in data.items() if k in valid})


# --------------------------------------------------------------------------- #
# resource loaders
# --------------------------------------------------------------------------- #
_NLTK_PATHS = {
    "vader_lexicon": "sentiment/vader_lexicon.zip",  # only ships zipped
    "stopwords": "corpora/stopwords",
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "wordnet": "corpora/wordnet",
}


def ensure_nltk(*resources: str) -> None:
    """Download NLTK data packages on first use; silently no-op if offline."""
    import nltk

    for res in resources:
        path = _NLTK_PATHS.get(res, res)
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(res, quiet=True)
            except Exception:  # pragma: no cover - network dependent
                pass


def get_spacy(model: str = "en_core_web_sm"):
    """Load a spaCy pipeline (parser/NER disabled) or raise with an install hint."""
    try:
        import spacy
    except ImportError as exc:
        raise ImportError(SPACY_HINT) from exc
    try:
        return spacy.load(model, disable=["parser", "ner"])
    except OSError as exc:
        raise OSError(SPACY_HINT) from exc


# --------------------------------------------------------------------------- #
# pure text helpers
# --------------------------------------------------------------------------- #
def clean_text(text: str, config: PreprocessConfig | None = None) -> str:
    """Apply the character-level cleaning steps enabled in *config*."""
    config = config or PreprocessConfig()
    t = "" if text is None else str(text)
    if config.strip_urls:
        t = _URL_RE.sub(" ", t)
    if config.strip_emojis:
        t = _EMOJI_RE.sub(" ", t)
    if config.lowercase:
        t = t.lower()
    if config.strip_special_chars:
        t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str, method: str = "word",
             regex_pattern: str = r"\w+") -> list[str]:
    """Tokenise *text* by ``word`` / ``sentence`` / ``regex``."""
    if method == "regex":
        return re.findall(regex_pattern, text)
    if method == "sentence":
        try:
            ensure_nltk("punkt", "punkt_tab")
            from nltk.tokenize import sent_tokenize
            return [s.strip() for s in sent_tokenize(text) if s.strip()]
        except Exception:
            return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    try:
        ensure_nltk("punkt", "punkt_tab")
        from nltk.tokenize import word_tokenize
        return word_tokenize(text)
    except Exception:
        return re.findall(r"\w+", text)


def get_stopwords(config: PreprocessConfig) -> set[str]:
    """Union of NLTK (or fallback) stopwords and the user's custom list."""
    words = set(_FALLBACK_STOPWORDS)
    try:
        ensure_nltk("stopwords")
        from nltk.corpus import stopwords
        words |= set(stopwords.words(config.language))
    except Exception:  # pragma: no cover - network dependent
        pass
    words |= {w.strip().lower() for w in config.custom_stopwords if w.strip()}
    return words


def build_ngrams(tokens: Sequence[str],
                 ngram_range: tuple[int, int] = (1, 1)) -> list[str]:
    """Expand a token list to include n-grams (joined with ``_``)."""
    lo, hi = ngram_range
    out: list[str] = []
    for n in range(max(1, lo), hi + 1):
        if n == 1:
            out.extend(tokens)
        else:
            out.extend("_".join(tokens[i:i + n])
                       for i in range(len(tokens) - n + 1))
    return out


def _get_stemmer(name: str):
    from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer

    return {
        "porter": PorterStemmer,
        "lancaster": LancasterStemmer,
        "snowball": lambda: SnowballStemmer("english"),
    }[name.lower()]()


_POS_MAP = {
    "keep_nouns": {"NOUN", "PROPN"}, "keep_verbs": {"VERB"},
    "keep_adjectives": {"ADJ"}, "keep_adverbs": {"ADV"}, "keep_pronouns": {"PRON"},
}


def _pos_allowed(config: PreprocessConfig) -> set[str]:
    allowed: set[str] = set()
    for flag, tags in _POS_MAP.items():
        if getattr(config, flag):
            allowed |= tags
    return allowed


def _spacy_process(token_lists: list[list[str]], nlp,
                   config: PreprocessConfig) -> list[list[str]]:
    allowed = _pos_allowed(config) if config.pos_filter else None
    texts = [" ".join(toks) for toks in token_lists]
    out: list[list[str]] = []
    for doc in nlp.pipe(texts, batch_size=64):
        row: list[str] = []
        for tok in doc:
            if tok.is_space or tok.is_punct:
                continue
            if allowed is not None and tok.pos_ not in allowed:
                continue
            row.append(tok.lemma_ if config.lemmatize else tok.text)
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
# pipeline entrypoint
# --------------------------------------------------------------------------- #
def preprocess_corpus(df: pd.DataFrame, config: PreprocessConfig | None = None,
                      text_col: str = "text", out_col: str = "clean_text",
                      nlp=None) -> pd.DataFrame:
    """Run the configured pipeline over ``df[text_col]``.

    Returns a **copy** of *df* with two new columns: ``out_col`` (space-joined
    cleaned text) and ``f"{out_col}_tokens"`` (the token list). All original
    columns are preserved unchanged.

    Pass a pre-loaded spaCy ``nlp`` to avoid reloading it on every call; if
    ``None`` and lemmatization / POS filtering is requested, it is loaded via
    :func:`get_spacy`.
    """
    config = config or PreprocessConfig()
    if text_col not in df.columns:
        raise KeyError(f"text_col {text_col!r} not found in {list(df.columns)}")

    out = df.copy()
    raw = out[text_col].fillna("").astype(str).tolist()
    cleaned = [clean_text(t, config) for t in raw]
    token_lists = [tokenize(c, config.tokenize, config.regex_pattern) for c in cleaned]

    if config.tokenize == "sentence":
        out[out_col] = [" ".join(sents) for sents in token_lists]
        out[f"{out_col}_tokens"] = token_lists
        return out

    if config.remove_stopwords:
        stops = get_stopwords(config)
        token_lists = [[w for w in toks if w.lower() not in stops]
                       for toks in token_lists]

    if config.lemmatize or config.pos_filter:
        nlp = nlp or get_spacy()
        token_lists = _spacy_process(token_lists, nlp, config)

    if config.stemmer:
        stemmer = _get_stemmer(config.stemmer)
        token_lists = [[stemmer.stem(w) for w in toks] for toks in token_lists]

    if config.min_token_len > 1:
        token_lists = [[w for w in toks if len(w) >= config.min_token_len]
                       for toks in token_lists]

    if tuple(config.ngram_range) != (1, 1):
        token_lists = [build_ngrams(toks, tuple(config.ngram_range))
                       for toks in token_lists]

    out[out_col] = [" ".join(toks) for toks in token_lists]
    out[f"{out_col}_tokens"] = token_lists
    return out
