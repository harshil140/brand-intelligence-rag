# Architecture & Design Rationale — Multimodal Analysis & RAG Workbench

**Project:** Anita Dongre — competitive analysis
against Sabyasachi, Raw Mango, Ritu Kumar, House of Masaba
**Stack:** Streamlit + a pure-function `src/` layer, ChromaDB, CLIP,
MiniLM, Gemini/Ollama/BLIP, scikit-learn, spaCy
**Last updated:** 2026-09-24

This document explains not just *what* was built, but *why* — the
reasoning behind every major architectural choice, so anyone picking up
this project (or grading it) understands the design intent, not just the
code.

---

## 1. The core design principle: `src/` vs `pages/`

Every analytical function lives in `src/*.py` as a **pure, typed,
docstringed function with zero Streamlit imports** — `DataFrame in,
DataFrame/figure out`. `pages/*.py` are thin UI wrappers that call these
functions and render widgets around the result.

**Why this split, specifically:** the lasting output of this kind of analysis
isn't the Streamlit app — it's the analysis notebook and the report.
If sentiment scoring, topic modeling, embeddings, drift detection, and
engagement modeling only existed as Streamlit callback code, none of it
could be imported into a Jupyter notebook to produce the report figures.
Because it's plain Python, any teammate can do:

```python
from src import ingest, embeddings, drift, engagement
corpus = ingest.combine_corpus(ingest.load_sample_corpus("data/real/anita_dongre")[0])
```

and get the exact same numbers the app shows, without running Streamlit at
all. This also made the app itself far easier to test and debug — pure
functions could be smoke-tested at the terminal instead of clicking through
the UI for every code change.

**Why lazy imports matter:** heavy dependencies (`torch`,
`sentence-transformers`, `chromadb`, `transformers`) are imported *inside*
the functions that need them, not at module load time. This means pages
1–3 (ingest, preprocessing, word cloud/sentiment/topics) run on a machine
with **zero** of those installed — only `streamlit`, `pandas`, `numpy`,
`scikit-learn`, `spacy`. Pages 4+ show a clear `pip install` hint instead
of crashing the whole app if a heavy dependency is missing. For a group
project where teammates may have very different machines/environments,
this dramatically lowers the "it doesn't run on my laptop" failure mode.

---

## 2. The unified corpus schema

Every source — Instagram posts, Instagram comments, Reddit comments, news,
reviews, PDFs — gets normalized into **one** schema before anything else
touches it:

| column | meaning |
|---|---|
| `id` | stable, deterministic row id (hash of source+entity+index+text) |
| `text` | the analysable text (caption / comment / review / chunk) |
| `modality` | `text` \| `image` \| `video` |
| `source` | `instagram_post`, `instagram_comment`, `reddit`, `news`, `review`, `reference_doc`, … |
| `entity` | which brand/account the row is about |
| `entity_role` | `focal_brand` \| `competitor` \| `influencer` \| `user` \| `industry` |
| `date` | nullable, tz-naive UTC datetime |
| `likes` / `comments` | nullable engagement counts |
| `media_url` | image/video URL if applicable |
| `meta_json` | everything source-native that didn't map to a column above |

**Why one schema for everything:** a word cloud, a sentiment score, or an
embedding doesn't care whether the text came from an Instagram caption or
a Reddit comment — it just needs `text` + `entity` + `date`. Normalizing at
the ingest boundary means every downstream page (analysis, embeddings,
drift, engagement, RAG) is written once and works identically regardless
of source. The alternative — special-casing "if source == reddit" logic
throughout the analysis layer — would have made every later feature
quadratically more complex as more sources were added (this project ended
up with 5 distinct real source types).

**Why `meta_json` as a catch-all:** real scraped data (Apify Instagram
exports, Reddit comment dumps) carries dozens of fields we don't need for
analysis (`ownerProfilePicUrl`, `dimensionsHeight`, etc.) but might want
later for a specific feature (e.g. `isPaidPartnership` for engagement
modeling, `shortCode` for joining captions back to posts). Rather than
permanently dropping this data or bloating the core schema with
rarely-used columns, every unmapped native field is preserved as JSON —
cheap to store, and `_meta_get()` helpers can pull a specific field back
out when a feature actually needs it (this is exactly how the engagement
model recovers the paid-partnership flag and how the caption pipeline
recovers Instagram's shortcode for joining).

---

## 3. Pipeline stage by stage

### Stage 1 — Corpus Builder (ingest)

Each raw format has a dedicated loader (`load_apify_instagram_csv`,
`load_instagram_comments_json`, `load_reddit_comments_xlsx`,
`load_reviews_xlsx`, `load_news_csv`, `load_reference_pdf`, …), all
converging on `_assemble()` → `_coerce_schema()`. A `dispatch_loader(src,
source, entity, entity_role)` function routes any `(file, source-key)`
pair to the right loader — used both by the manual upload UI and by
`load_sample_corpus()`, which reads a folder's `manifest.json` and loads
every file automatically. `guess_source(filename)` pre-fills the UI's
source dropdown from filename heuristics (`"comment" in name` →
`instagram_comment`, etc.) so a human still confirms it, rather than
silently trusting a guess.

**Why manifest-driven loading:** once real data collection stretched
across many sessions and file formats (CSV, JSON, XLSX with different
sheet layouts), re-uploading everything by hand every session became
untenable. `manifest.json` — a flat list of `{file, source, entity,
entity_role}` — lets the app reconstruct the entire 3,000-row real corpus
automatically on startup, and lets new
files be wired in by adding one JSON entry rather than touching code.

### Stage 2 — Preprocessing

spaCy-based cleaning: lowercasing, stopword removal, lemmatization,
tokenization → `clean_text` / `clean_text_tokens`. Sentiment and embedding
models are trained on huge, naturally-noisy web text, so they're robust to
raw text and are *not* run on the cleaned version — only word clouds and
topic models (which are bag-of-words-sensitive and stopword-dominated
without this step) consume `clean_text`.

### Stage 3 — Analysis

Three tools sharing one **global group-by selector**
(`entity`/`entity_role`/`source`/`month`) so every chart is directly
comparable across brands without re-configuring each tab separately:

- **Word Cloud** — fastest qualitative read of what each brand's content
  emphasizes.
- **Sentiment** — VADER (fast, lexicon-based), TextBlob (polarity/
  subjectivity), or a HuggingFace transformer
  (`distilbert-base-uncased-finetuned-sst-2-english`, cached via
  `st.cache_resource`) for a stronger but slower option. Three tiers exist
  because VADER/TextBlob need zero downloads and run instantly (good for
  iteration), while the transformer is more accurate on nuanced text —
  the group can pick the tradeoff per analysis.
- **Topic Modeling** — LDA, NMF, BERTopic, and a fourth option built
  specifically for this project: **`guided_nmf`**.

#### Why `guided_nmf` exists (and how it actually works)

The brief called for **domain-seeded** topics
instead of whatever LDA happens to discover — e.g. "sizing/returns" as a
named, trackable category, not "topic 3: fabric, color, look" that a human
then has to interpret after the fact. `DEFAULT_SEED_TOPICS` anchors 6
business categories (sizing/fit/returns, sustainability/craft,
bridal/festive, pricing/value, customer service, authenticity/
controversy), each with ~10 seed words.

The naive approach — `sklearn.decomposition.NMF(init="custom")` seeded
with the category words — **does not work**: empirically verified in this
project that after ~400 unconstrained multiplicative-update iterations,
the seeded values get fully overwritten by pure reconstruction-error
minimization, producing *identical* output whether seeded or not. The fix
implemented here is a **manual multiplicative-update NMF loop with
per-iteration re-anchoring**:

```python
for _ in range(n_iter):
    W *= (X @ H.T) / (W @ H @ H.T + eps)
    H *= (W.T @ X) / (W.T @ W @ H + eps)
    H[seed_mask] = np.maximum(H[seed_mask], effective_weight)   # <-- re-anchor every iteration
```

Re-applying the seed floor after every single update, not just at
initialization, is what actually keeps the seeded topics from drifting
away during convergence. Verified against the real corpus: `guided_nmf`
scored *higher* UMass coherence than plain LDA on the same data, and its
topic previews map directly onto named business questions instead of
requiring interpretation.

Also on this page: an **event/timeframe lock** — restrict every chart to a
date window (e.g. isolate the "Love All" plagiarism-controversy period)
instead of averaging a specific event into 7 months of unrelated content.
This exists because of posting-frequency
and seasonal confounds, a known risk when comparing brands or analyzing a
single campaign.

### Stage 4 — Embedding Space

**Two encoders, not one:**
- `all-MiniLM-L6-v2` (via `sentence-transformers`) — fast, text-only,
  384-dim. Used for the pure-text retrieval space.
- `clip-ViT-B-32` — a **shared** text+image+video embedding space, 512-dim.
  Text, images, and video keyframes all land in the *same* geometric
  space, so "how visually similar is this Anita Dongre photo to this
  Sabyasachi photo" and "how similar is this caption to this photo" are
  both just cosine similarity — no separate alignment step needed.

**Why CLIP specifically, and why it matters for this project:** a fashion
brand's *visual* identity (color palette, styling, composition) is at
least as important as its captions for a competitive-positioning
analysis. A text-only embedding space would be blind to that entirely.
CLIP's joint space is also what makes the **alignment score** possible —
cosine similarity between a post's own image embedding and its caption's
CLIP-text embedding measures whether the visual and the caption are
actually saying the same thing (useful for flagging generic/templated
captions vs. ones that genuinely describe the image).

**Handling image/video rows without live media access:** every row's
`text_enriched` column is `text` if non-empty, else the (pre-computed)
vision caption. `embed_corpus()` auto-detects and prefers `text_enriched`
over raw `text` when present — this was a real bug found and fixed
mid-project (see §6): originally the function hardcoded `text`, so real
vision captions never reached the embedding space unless the original
image was re-downloaded live via an Apify token. Preferring the
already-captioned text means the whole corpus embeds fully offline, with
zero API calls and zero dependency on CDN links staying alive.

**Images are embedded from real pixels, fused with their description.**
Instagram's CDN image links expire within days, but a post's permalink plus
`/media/?size=l` returns its image without login. `src/media_store.py`
downloads each image post once into `data/.../media/<brand>/<shortcode>.jpg`
(736 of 736 succeeded). An image post's CLIP vector is the normalised mean of
its pixel embedding and the CLIP-text embedding of its description: pixels
carry the look (colour, silhouette), the description carries the meaning
(occasion, garment). Measured on 711 image posts (same-brand nearest
neighbour, 70/30 split): brand caption 0.94 (inflated by handles and
hashtags), description only 0.90, pixels only 0.79, **pixels + description
0.90** — visual search is kept at almost no cost to brand separation.
**Video posts are unchanged by design**: they keep the pre-caption pipeline
(caption text), since the permalink route only gives a video's cover frame.

**Vision captioning — four providers, and why each exists:**

| Provider | What | Why it's here |
|---|---|---|
| **Gemini** (`gemini-2.5-flash-lite`) | Cloud vision-language model | Fast (1–3s/image), generous free tier — the default for a bulk run |
| **Ollama** (`moondream`, local) | Local vision-language model | Zero API key/quota/cost; tested live and found *too slow/inconsistent* for bulk captioning on CPU-only hardware (a single real photo ranged 17s–300s+ unpredictably) — kept as a free spot-check option, not the bulk default |
| **BLIP** (`Salesforce/blip-image-captioning-base`, local via `transformers`) | Local captioning model | Fourth provider; local, no key, ~990MB one-time download |
| **Precomputed CSV** | Pre-generated captions merged in, zero live calls | **The actual production workflow for this project** (see below) |

**Why the project pivoted to precomputed captions:** live captioning
(Ollama, then even Gemini at real scale — ~200 posts × multiple video
keyframes ≈ 484 images to caption) is a real time/quota/reliability cost
for very little benefit over doing it once and reusing the result. The
adopted workflow: raw scrapes get captioned once by an external AI chat
tool (outside this app, no API integration needed), the result is
shortcode-joined back onto the real `media_url` (external tools echoed
back the Instagram **post permalink**, not the CDN media URL the corpus
stores — a real key-mismatch bug found and fixed via a join on
`meta_json.shortCode`), and `app.py::_auto_apply_captions()` merges every
`captions_external_*.csv` in the data folder automatically on load. Zero
live API calls at runtime, fully reproducible, and captions never expire
even if the original CDN links do.

**Persistence:** `persist_to_chroma()` writes the embedded corpus into two
ChromaDB collections — `corpus_text` (MiniLM) and `corpus_clip` (CLIP) —
with row metadata (`entity`, `source`, `modality`, `date`, etc.) attached,
so retrieval can filter by metadata *and* rank by vector similarity in one
query.

### Stage 5 — Drift Detection

Two independent, complementary methods:

- **Primary — embedding drift.** Bucket rows by period (day/week/month),
  average their embeddings within each `(entity, period)` bucket
  (L2-renormalized), then measure cosine similarity between *consecutive*
  periods for the same entity. Defaults: **weekly** periods on each brand's
  **own posts** (most brands post about once a day, so daily periods mostly
  compare one post with the next; mixing in comments or Reddit would make
  "drift" track the source mix instead of the brand). A period is flagged
  when its similarity is unusually low **for that brand** — a robust z-score
  (median/MAD, default 2.0) against the brand's own history, because a single
  fixed threshold flagged 86 of 160 brand-weeks — and only if the week has at
  least 2 posts (a one-post week just reflects that post; 5 of the first 6
  flags were such weeks). This leaves 4 flagged brand-weeks; the strongest is
  Anita Dongre's week of 3 Aug 2026, when its posts switch to the "LOVE ALL •
  FW'26" campaign. Each flag is then checked against
  the **other brands in the same period**: if most of them shifted too it's
  category-wide (a season, a festival, shared news); if not, it's
  brand-specific. (The earlier focal-brand-wide / industry-wide baseline
  assumed one company with several sub-brands and misdiagnosed competitors.)
- **Secondary — scalar metric drift.** A cheaper rolling z-score over a
  plain numeric column (`likes`, `comments`, `sent_score`) — works even
  before embeddings have been computed, so this page isn't hard-gated
  behind Stage 4.

**Why this needed real, multi-month data:** the original placeholder
Instagram batch (4 rows for one handle) couldn't exercise this page
meaningfully at all — drift is fundamentally a time-series measurement.
Once the real Instagram scrapes landed with 5–7 month spans per brand,
this page became genuinely useful rather than a stub.

### Stage 6 — Engagement Modeling

**OLS regression** (via numpy + scipy, not a black-box ML model) on the
brands' **own Instagram posts only** — comment likes are a different scale
(median 0 vs. 768 for posts) and including them made the model mostly learn
"post vs. comment". The default outcome is **likes relative to that brand's
typical post** (`log1p(likes)` minus the brand's median): Sabyasachi's median
post gets ~6.5x Ritu Kumar's (2,530 vs. 391), so raw likes mostly measure
audience size. A coefficient of 0.10 means roughly 10% more likes than the
brand's usual. **Hidden likes** (Instagram reports -1; 54 posts) are treated
as missing, not zero: counting them as zero lowered R² from 0.146 to 0.106
and changed several coefficients. Predictors:

- Numeric: sentiment score, caption length, word count, hashtag/mention
  count, CLIP alignment score, brand-identity alignment, post-to-post
  similarity, image composition features (brightness/contrast/saturation/
  colorfulness/symmetry).
- Categorical: dominant topic, post type, paid-partnership flag, entity,
  entity_role.

**Why OLS instead of a fancier model:** the deliverable here is
*interpretability*, not predictive accuracy — a strategy report needs to
say "posts with a returns/complaint theme get X% fewer likes" or "paid
partnerships underperform organic content by Y%," with a p-value backing
the claim. A gradient-boosted model might fit better but wouldn't hand
back a clean coefficient table. `log1p(likes)` (not raw likes) is used
because engagement counts are heavily right-skewed — a handful of viral
posts would otherwise dominate the regression.

**Why the paid-partnership flag needed a fallback:** real Apify exports
don't always carry a clean `isPaidPartnership` boolean — sometimes
sponsorship only shows up as a populated `sponsors/0/id`/`username` field.
`_paid_partnership_flag()` checks both, because relying on just the first
would have silently mislabeled real sponsored posts as organic.

### Stage 7 — Ask the Corpus (RAG)

**Retrieval — "hybrid" by default.** Three modes: `"text"` (MiniLM over every
record's searchable text — image posts include their image description),
`"multimodal"` (CLIP over image rows embedded from **real pixels** only), and
`"hybrid"`: ranked by the text space, plus up to two reserved slots for
pixel-based image matches.

Why not merge the two lists by raw similarity (the first version did)?
Measured on this data, the scales are incompatible: CLIP text-to-image
similarity tops out around 0.30, while CLIP text-to-text similarity sits at
0.7–0.9 even for unrelated text, so images never ranked and every question
counted as "grounded". Rank fusion was tried next but double-counted image
posts (they appear in both lists). Rows embedded from caption text (videos,
by design) sit on the text-to-text scale, so they are excluded from visual
search and reach results through the text side instead.

- **Grounding** is judged in the text space: best MiniLM similarity ≥ 0.40.
  Calibrated on on-topic questions (0.54–0.71) vs. off-topic ones (0.23–0.34).
- **Image slots** require CLIP similarity ≥ 0.60 (on-topic visual questions
  scored 0.61–0.69, off-topic ≤ 0.59), limited to the brands the question
  names, if any.
- **Near-duplicates** (the same caption reposted several times) are collapsed.
- **Filters** (brands, sources, date window) from the sidebar apply to search.

**Why hybrid over text-only:** answers should show retrieved *images and
videos* alongside text evidence, not just captions. A text-only retrieval
space is structurally incapable of surfacing visual evidence — hybrid
fusion is what makes "show me examples of Anita Dongre's bridal content"
answerable at all.

**Other controls:**
- `max_per_entity` caps how many of the top-k chunks can come from one
  brand — without it, a handful of near-duplicate posts from one
  high-volume brand can crowd out every competitor's evidence for a
  comparative question.
- `conversation_history` is folded into the *embedding query* only (not
  the returned result) — so a follow-up like "how does it address bias"
  retrieves sensibly using the prior question's words, while the UI still
  shows the user's literal typed question.

**Generation:** `gemini-2.5-flash-lite`, given the retrieved evidence plus a
brand-level statistics block (median likes per post on posts only; average
customer sentiment on customer voice only), asked to answer with `[E#]`
citations and to say whether a claim comes from brand marketing, customers
or press. The index records the fingerprint of the data it was built from;
the page refuses to answer from an index that no longer matches the data.

**70/30 retrieval-split evaluation.** Rather than
standing up a second temporary Chroma index, this is implemented as
**pure in-memory numpy** on the already-computed, L2-normalized embedding
matrices — cosine similarity between any two rows is just a dot product,
so it's exact (brute-force), not an approximation of what Chroma's HNSW
index does. Split via `sklearn.train_test_split(stratify=group_col)` to
keep entity proportions similar on both sides; for each held-out (30%)
row, retrieve its nearest neighbor from the 70% "database" side and check
whether it shares the same `entity`/`group_col`. High same-group accuracy
is a sanity check that the embedding space is actually clustering related
content — not a black box that merely *looks* like it works.

### How the app runs (loading, precompute, filters)

- **Preloaded data loads automatically** on the first visit to any page
  (cached), so any page can be opened directly. `src/dataset.py` loads the
  manifest, merges image descriptions, points image posts at stored local
  images, and tags each record with a **voice**: Brand (own posts), Audience
  (comments, Reddit, reviews) or Press (news).
- **Precomputed embeddings and search index**: `python build_index.py`
  downloads any missing post images, embeds everything, saves the vectors
  next to the data and rebuilds the search index from scratch. The app
  loads them instantly if their fingerprint matches the data; after files
  are added in Data Sources it asks for a recompute instead.
- **Global filters** (brands, sources, dates) live in the sidebar and apply
  to every page, including search.
- **Derived results are cleared when the data changes**, so no page shows
  numbers computed from different data.
- **Sentiment** defaults to VADER extended with a Hinglish vocabulary
  ("ghatiya", "bekaar", "zabardast" …), and Analysis defaults to the
  Audience voice — the brands' own captions are uniformly upbeat and
  inflated brand-level scores (Anita Dongre: 0.45 on its own posts vs. 0.23
  from customers). A multilingual XLM-RoBERTa model is available as an option.
- **Gap analysis** compares brands directly and bands distances relative to
  the other brand pairs: brand averages in one category all sit close
  together, so fixed bands called every pair "very close".

### Stage 8 — Export

Bundles the figures/tables produced by earlier stages into report-ready
output (PNG via matplotlib, 300-dpi PNG for Plotly via `kaleido` if
installed, otherwise standalone HTML). Exists because the actual
end deliverable is a slide deck/report, not the running app itself
— this stage is the "get it out of Streamlit" step.

---

## 4. Data collection architecture (the real-data pull)

`data/real/anita_dongre/` mirrors the fictional `data/sample/` folder's
layout (one file per entity per source + a `manifest.json`), but every row
is real, collected across several sessions:

- **Instagram posts** — real Apify `instagram-post-scraper` exports, 5
  brands, 919 posts after dropping co-authored/collab rows (content
  posted by a *different* account, e.g. a magazine feature or a
  celebrity's own account) so each `entity`'s rows are only that brand's
  own content.
- **Instagram comments** — real Apify `instagram-comment-scraper` exports
  on each brand's highest-engagement posts, 990 comments — the first real
  *audience voice text* in the project (post-level `commentsCount` was
  always just a number before this).
- **Reddit comments** — collected via an external comment-search tool
  (not the Reddit API — direct Reddit navigation is blocked by this
  session's safety policy), real per-comment exports (`text`, `user`,
  `discussion`, absolute `date (UTC)`, `subreddit`, `comment link`) for
  all 5 brands.
- **Reviews** — real, full-text reviews from Yappe/WedMeGood/MouthShut/
  Nykaa Fashion.
- **News** — Google News SERP headline + snippet (never full article
  text, to respect copyright and because a snippet is enough signal for
  sentiment/topic models).

**Why a strict `date >= 2025-08-01` rule was applied project-wide:** to
keep the corpus temporally coherent for drift/timeframe analysis, every
row without a real, parseable, in-window date was dropped rather than
guessed. This had the largest impact on reviews specifically — most
review platforms show only a *relative* age ("42 months ago"), which
can't be resolved to an absolute date without knowing exactly when the
page was scraped, so 180 of 181 real reviews collected were excluded by
this rule (the raw text is archived, not deleted, in case the rule is
relaxed for review *content* later — a review's substance doesn't
necessarily go stale the way a social post's timeliness does).

**The recurring "honesty check" principle:** at every stage, gaps are
documented plainly in each folder's `README.md` rather than backfilled
with synthetic placeholder rows — e.g. "Sabyasachi has zero marketplace
reviews" is reported as a real finding (couture houses sell through
boutiques, not review-bearing marketplaces), not treated as a collection
failure to paper over.

---

## 5. Key bugs found and fixed (and what they reveal about the design)

- **Hidden likes counted as zero.** Instagram reports a hidden like count
  as `-1`; the engagement code clipped it to 0, so 54 posts (42 Raw Mango,
  12 Ritu Kumar) looked like flops. Found while checking the notebooks'
  post-format table (`log1p(-1)` = -inf). Fixed at the source
  (`dataset.mark_hidden_likes`): hidden likes are missing values.
- **Personal data reachable by search and the model.** A scan found e-mail
  addresses, phone numbers, @handles and account identifiers (usernames,
  owner ids, Reddit users) flowing into the search index, evidence cards
  and prompts. Fixed with `src/privacy.py` and an index rebuild (see
  "Privacy and governance" below).
- **Single-post weeks flagged as drift.** Fixed with a minimum of 2 posts
  per week.

- **`embed_corpus()` ignored `text_enriched`.** Always embedded raw
  `text`, so real vision captions never reached the embedding space
  unless media was re-downloaded live. Found via questioning why an Apify
  token was still needed when captions already existed. Fixed by an
  auto-detecting `text_col` parameter. *Lesson: a working precomputed-
  caption pipeline is useless if the embedding step doesn't know to
  prefer it.*
- **Caption auto-merge silently dropped data.** Chaining
  `apply_precomputed_captions()` once per file overwrote rather than
  combined results — only the last file's captions survived. Fixed by
  merging every file's `{media_url: caption}` mapping into one dict
  first, then applying once. *Lesson: an operation that looks additive
  (merging captions) can be destructively overwriting under the hood if
  each call reassigns the whole column.*
- **Naive NMF seeding was fully washed out by convergence.** See §3,
  Stage 3 — required a hand-written multiplicative-update loop with
  per-iteration re-anchoring instead of trusting `sklearn`'s `init="custom"`.
- **Caption-file key mismatch.** External captioning tools echoed back
  the Instagram *post permalink*, not the `media_url` the corpus actually
  stores — a shortcode join against `meta_json.shortCode` (preserved from
  the original Apify export) fixed this without touching any `src/` code.
- **`.venv` mismatch.** The machine had 4 different Python installs; the
  app's actual `.venv` was missing `openpyxl` even though the "default"
  `python` on PATH had it — a real reminder that dependency issues need
  to be diagnosed against the *specific interpreter actually running the
  server*, not whichever `python` a shell happens to resolve to.

---

## 6. Summary: why this architecture, in one paragraph

Every design choice traces back to two constraints: (1) the main deliverable is a report/deck, not a running app, so
`src/` had to be notebook-importable pure functions from day one; and (2)
the data is genuinely multimodal (Instagram images/video alongside text
across 5 sources), so a single shared embedding space (CLIP) plus a
separate faster text-only space (MiniLM) — fused at retrieval time — was
necessary to let both "what are people saying" and "what does the content
look like" questions be answered from the same corpus. Everything else —
guided topic modeling, per-brand drift flagging, OLS instead of a
black-box regressor, the precomputed-caption workflow, the strict date
cutoff — is a direct response to either a stated requirement or a real
failure found by actually running the pipeline against real data, not
a hypothetical one.


---

## 7. Privacy and governance

The data is public, but the text still contains personal details: a scan
found 2 e-mail addresses, 13 records with phone numbers (store contact
numbers in brand posts, spam comments), 587 records with @handles (545 in
brand posts, 42 in audience text) and account identifiers in the metadata of
every record.

`src/privacy.py` (a) masks e-mails and phone numbers everywhere and @handles
in audience text (comments, Reddit, reviews), and (b) removes account
identifiers (usernames, owner ids, full names, Reddit users) from record
metadata. It is applied when documents and metadata are written to the
search index, so search results, evidence cards and prompts are all
protected by the same step. Brand-authored posts keep their @mentions
(credits to stylists and partner brands are business information).

Guardrails, as drawn on `docs/architecture_governance.pdf`:

| # | Guardrail | Enforced by |
|---|---|---|
| G1 | Public data only | Scraped public posts/comments, public Reddit, news snippets |
| G2 | Data minimisation | Records dated from 2025-08-01; unverifiable rows dropped |
| G3 | PII redaction | `privacy.redact_text` at index-write time |
| G4 | Identity separation | `privacy.strip_identity` on index metadata |
| G5 | Data stays local | Only redacted evidence text, brand, source, date go to Gemini |
| G6 | Grounded answers only | Refusal below 0.40 text match; mandatory `[E#]` citations |
| G7 | Integrity | Data fingerprint stored with the index; mismatch = refuse |
| G8 | Traceability | Question log; retrieval and faithfulness evaluations |
| G9 | Secrets | API key from env / secrets file / session input |

Verified against the live index (notebook 05, section 5): 0 e-mails, 0
phone numbers, 0 audience @handles, 0 rows with username/owner fields, 0
rows outside the date window.

Known limits: redaction is pattern-based and can miss unusual formats; the
raw data files still contain account names; there is no consent or deletion
workflow; the Gemini API processes the redacted evidence text under Google's
API terms.

## 8. Notebooks

`notebooks/` holds five executed notebooks built on the project's own `src`
package: `01_dataset_compilation`, `02_eda`, `03_models` (sentiment, topics,
engagement, drift, positioning), `04_fusion_pipeline`, `05_rag_prototype`.
Findings worth knowing before presenting them:

- **Sentiment depends on the model.** VADER+Hinglish and the multilingual
  model agree on only 44% of real audience comments; on a 12-sentence check
  plain VADER / VADER+Hinglish / multilingual score 33% / 75% / 92%. Brand
  ranking changes with the model (Anita Dongre 1st under VADER, 3rd under the
  multilingual one); Sabyasachi has the highest share of negative comments
  under both.
- **Guided topics fit audience comments poorly** (mostly short praise); the
  mechanism anchors where the vocabulary exists (customer service), and
  keyword theme counts are more reliable for specific themes.
