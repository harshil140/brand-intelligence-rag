# Brand Intelligence: multimodal analysis and RAG for fashion brands

## The problem

A brand team wants to know how customers feel about it compared with its rivals, but the evidence is spread
across Instagram posts and images, comments, Reddit threads, reviews and press coverage. This project compares
**Anita Dongre** with **Sabyasachi, Raw Mango, Ritu Kumar and House of Masaba** using public sources.

This is an independent analysis. It is not affiliated with or endorsed by any of these brands.

## Approach and architecture

```
public data files -> src/ingest, src/preprocess -> one common table
                       |-> sentiment (VADER + Hinglish words, XLM-RoBERTa)
                       |-> topics (guided NMF, LDA)
                       |-> embeddings (MiniLM text, CLIP image) -> ChromaDB
                       |-> drift over time, engagement model (OLS)
                       `-> RAG answers with cited evidence (Gemini)
Streamlit app (app.py, pages/) and notebooks both import the same src/ functions
```

- `src/` holds plain functions with no UI code.
- `src/privacy.py` masks e-mail addresses and phone numbers, masks @handles in audience text, and keeps account
  identifiers out of the search index and model prompts. Redaction is pattern-based.
- Design decisions and limits are in [ARCHITECTURE.md](ARCHITECTURE.md). It also describes files that are not
  part of this public copy.

## Data is not included

The collected data, images and search index are left out because they contain other people's content and
account names. **The app will not start without data.** To run it, put your own files in
`data/real/anita_dongre/` with a `manifest.json` list of `{"file", "source", "entity", "entity_role"}` entries.
Notebook outputs are cleared for the same reason.

## Setup

Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install sentence-transformers torch chromadb umap-learn opencv-python-headless Pillow google-genai kaleido
```

For written answers, set `GEMINI_API_KEY` (see `.env.example`). Then:

```bash
python build_index.py            # after adding or changing data
streamlit run app.py
```

## Results

From the executed notebooks, on 3,000 records (919 Instagram posts and 2,033 audience records) dated
August 2025 to September 2026. Because the data is not published, these cannot be reproduced from this repository.

| Measure | Result |
|---|---|
| Sentiment accuracy on 12 test sentences | plain VADER 33%, VADER + Hinglish 75%, multilingual model 92% |
| Agreement between the two main sentiment methods on audience comments | 44% |
| Engagement model (OLS, 865 posts) | R² 0.146, adjusted R² 0.139 |
| Same-brand nearest neighbour, 300 image posts (chance about 0.20) | image + description 0.85, description only 0.85, pixels only 0.71 |
| 70/30 retrieval split, same brand (chance about 0.21) | MiniLM 0.63, CLIP 0.57 |

Caption text scored 0.87 on the same-brand test, but captions contain handles and hashtags that give the brand
away, so it was not used. The sentiment test set is very small, and the brand ranking changes with the model.

## Licence

MIT, covering the code in this repository. See [LICENSE](LICENSE).
