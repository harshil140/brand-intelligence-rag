"""Data Sources — what's loaded, and adding more files.

Thin UI wrapper over ``src.ingest``. Uploaded files are added on top of the
preloaded dataset; the combined data is re-enriched once per change (image
descriptions, local images, voice), never on a plain page visit.
"""
from __future__ import annotations

import streamlit as st

import ui

from src import ingest

ui.setup("Data Sources", "📚", "What's in the dataset, and adding your own files.")

corpus = ui.full_corpus()
uploaded = st.session_state.get("uploaded_parts", [])
n_up = sum(len(p) for p in uploaded)

m1, m2, m3 = st.columns(3)
m1.metric("Records", f"{len(corpus):,}")
m2.metric("Preloaded", f"{len(corpus) - n_up:,}")
m3.metric("Added this session", f"{n_up:,}")

left, right = st.columns(2)
with left:
    st.markdown("**By source**")
    by_src = ingest.corpus_summary(corpus, "source", "entity_role")
    by_src.index = [ui.source_label(s) if s != "Total" else s for s in by_src.index]
    st.dataframe(by_src, width="stretch")
with right:
    st.markdown("**By brand**")
    st.dataframe(ingest.corpus_summary(corpus, "entity", "entity_role"),
                 width="stretch")

with st.expander("Preview records"):
    st.dataframe(corpus.head(50), width="stretch", hide_index=True)
st.download_button("Download dataset (CSV)", corpus.to_csv(index=False).encode("utf-8"),
                   file_name="dataset.csv", mime="text/csv")

# --------------------------------------------------------------------------- #
st.subheader("Add files")
with st.expander("Supported formats"):
    st.markdown(
        "- **Instagram posts (Apify CSV)** — `caption`, `likesCount`, `commentsCount`, "
        "`type`, `displayUrl`, …\n"
        "- **Instagram comments (Apify JSON)** — `text`, `likesCount`, `timestamp`, `postUrl`\n"
        "- **Reddit** — JSON listing, or a comments spreadsheet (xlsx)\n"
        "- **News CSV** — `title` + `content` + `date` + `url`\n"
        "- **Reviews** — CSV (review text, rating, date) or spreadsheet (xlsx)\n"
        "- **YouTube transcript** — `.json`, `.srt`, `.vtt` or `.txt`\n"
        "- **Support tickets CSV** — `subject` + `body` + created date\n"
        "- **PDF document** — text is extracted and split into passages")

# routing keys that aren't stored source values but select a loader
SOURCE_CHOICES = list(ingest.SOURCES) + ["reddit_snippets", "reddit_comments_xlsx",
                                         "reddit_comments_xlsx_sheet", "reviews_xlsx_sheet"]
LABELS = {"reddit_snippets": "Reddit (search snippets CSV)",
          "reddit_comments_xlsx": "Reddit comments (xlsx)",
          "reddit_comments_xlsx_sheet": "Reddit comments (sheet of a workbook)",
          "reviews_xlsx_sheet": "Reviews (sheet of a workbook)"}
ROLE_LABELS = {"focal_brand": "Our brand", "competitor": "Competitor",
               "influencer": "Influencer", "user": "Customer", "industry": "Industry"}

uploads = st.file_uploader("Files", accept_multiple_files=True,
                           type=["csv", "json", "txt", "srt", "vtt", "pdf", "xlsx", "xls"])
if uploads:
    with st.expander("PDF settings"):
        p1, p2 = st.columns(2)
        chunk_chars = p1.number_input("Passage length (characters)", 200, 5000, 1000, 100)
        chunk_overlap = p2.number_input("Overlap (characters)", 0, 1000, 200, 50)
    brands = sorted(corpus["entity"].astype(str).unique())
    with st.form("assign_sources"):
        specs = []
        for i, up in enumerate(uploads):
            st.markdown(f"**{up.name}**")
            c1, c2, c3 = st.columns(3)
            guess = ingest.guess_source(up.name)
            src = c1.selectbox("Type", SOURCE_CHOICES, key=f"src_{i}",
                               index=SOURCE_CHOICES.index(guess) if guess in SOURCE_CHOICES else 0,
                               format_func=lambda s: LABELS.get(s, ui.source_label(s)))
            ent = c2.text_input("Brand", value=up.name.rsplit(".", 1)[0], key=f"ent_{i}",
                                help=f"Use an existing name to merge: {', '.join(brands)}")
            role = c3.selectbox("Role", ingest.ENTITY_ROLES, key=f"role_{i}",
                                format_func=ROLE_LABELS.get)
            specs.append((up, src, ent, role))
        submitted = st.form_submit_button("Add to dataset", type="primary")
    if submitted:
        added = 0
        for up, src, ent, role in specs:
            try:
                up.seek(0)
                if src == "reference_doc":
                    part = ingest.load_reference_pdf(up, entity=ent, entity_role=role,
                                                     chunk_chars=int(chunk_chars),
                                                     overlap=int(chunk_overlap))
                else:
                    part = ingest.dispatch_loader(up, src, ent, role)
            except Exception as exc:  # noqa: BLE001 - surface loader errors in the UI
                st.error(f"{up.name}: {type(exc).__name__}: {exc}")
                continue
            st.session_state.uploaded_parts.append(part)
            added += len(part)
            st.success(f"{up.name}: +{len(part):,} records")
        if added:
            ui.rebuild_corpus()
            st.info("Embeddings and the search index now need recomputing — "
                    "do that in Embedding Space.")

if uploaded:
    if st.button("Remove added files"):
        ui.clear_uploaded()
        st.rerun()
