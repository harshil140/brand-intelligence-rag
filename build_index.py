"""Refresh everything the app precomputes for the preloaded dataset.

Run after the data changes:  python build_index.py

1. Downloads any Instagram post images not yet stored in data/.../media/
   (already-stored images are skipped).
2. Computes embeddings (images from real pixels + their description).
3. Saves them next to the data and rebuilds the search index from scratch.

The app then loads everything instantly instead of recomputing it.
"""
import time
import warnings

warnings.filterwarnings("ignore")

from src import dataset, embeddings as emb, ingest, media_store  # noqa: E402

DATA_DIR = "data/real/anita_dongre"
EMB_DIR = f"{DATA_DIR}/embeddings"
INDEX_DIR = ".chroma"

t0 = time.time()
raw = ingest.combine_corpus(ingest.load_sample_corpus(DATA_DIR)[0])
manifest = media_store.download_instagram_media(
    raw, f"{DATA_DIR}/media",
    progress=lambda i, n, s: print(f"  images {i}/{n}", flush=True) if i % 100 == 0 else None)
print("images:", manifest["status"].value_counts().to_dict(), flush=True)

corpus, warns = dataset.load_preloaded(DATA_DIR)
for w in warns:
    print("skipped:", w)
fp = dataset.fingerprint(corpus)
print(f"{len(corpus):,} records, fingerprint {fp}", flush=True)

result = emb.embed_corpus(
    corpus, progress=lambda d, n, m: print(f"  {d}/{n} {m}", flush=True))
print(result.df["emb_source"].value_counts().to_string(), flush=True)

emb.save_embeddings(result, EMB_DIR, fp)
summary = emb.persist_to_chroma(result, INDEX_DIR, reset=True, fingerprint=fp)
print(f"index: {summary['text_collection']['count']} text / "
      f"{summary['clip_collection']['count']} visual-space vectors "
      f"({time.time() - t0:.0f}s)")
