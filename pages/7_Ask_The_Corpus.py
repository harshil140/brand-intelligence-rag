"""Ask the Data — grounded, cited answers over the whole dataset.

Thin UI wrapper over ``src.rag``: hybrid (text + visual) retrieval from the
ChromaDB index, then a Gemini answer that cites the evidence it used. Refuses
instead of answering when nothing in the data is a close enough match.
"""
from __future__ import annotations

import datetime
import os

import pandas as pd
import streamlit as st

import ui

from src import embeddings as emb
from src import rag
from src import rag_eval

ui.setup("Ask the Data", "💬",
         "Ask a question and get an answer backed by the actual posts, comments and news.")

EXAMPLES = [
    "What do customers complain about with Ritu Kumar?",
    "Has Anita Dongre faced any plagiarism controversy?",
    "Show me white embroidered bridal outfits",
    "How does Sabyasachi's engagement compare to Anita Dongre's?",
]
SPACES = {"hybrid": "Text + visual", "text": "Text only", "multimodal": "Visual only"}


@st.cache_resource(show_spinner="Loading search models …")
def _text_encoder():
    return emb.get_text_encoder()


@st.cache_resource(show_spinner="Loading search models …")
def _clip_encoder():
    return emb.get_clip_encoder()


def _resolve_key() -> str | None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        try:
            k = st.secrets.get(name)
        except Exception:
            k = None
        k = k or os.environ.get(name)
        if k:
            return k
    return None


# --------------------------------------------------------------------------- #
# settings (sidebar, below the shared filters)
# --------------------------------------------------------------------------- #
key = _resolve_key()
persist_dir = st.session_state.get("embedding_config", {}).get("persist_dir", ui.INDEX_DIR)
with st.sidebar:
    if not key:
        key = st.text_input("Gemini API key", type="password",
                            help="Used for this session only. Without a key you still get "
                                 "the matching evidence, just no written answer.") or None
    with st.expander("Answer settings"):
        space = st.radio("Search", list(SPACES), format_func=SPACES.get)
        top_k = st.slider("Evidence items", 3, 15, 8)
        min_visual = st.slider("Images to include (when relevant)", 0, 4,
                               rag.DEFAULT_MIN_VISUAL, disabled=space != "hybrid")
        max_per_entity = st.number_input("Max items per brand (0 = no limit)", 0, 15, 0)
        threshold = st.slider("Min. text match to answer", 0.0, 0.8,
                              rag.DEFAULT_THRESHOLD, 0.01)
        visual_threshold = st.slider("Min. image match", 0.0, 0.8,
                                     rag.DEFAULT_VISUAL_THRESHOLD, 0.01)
        use_memory = st.checkbox("Use the conversation for follow-ups", True)
        use_analytics = st.checkbox("Give the model brand-level statistics", True,
                                    help="Lets it answer comparison questions (engagement, "
                                         "sentiment) that single posts can't.")
        model = st.text_input("Gemini model", rag.DEFAULT_MODEL)
        max_tokens = st.slider("Max answer length (tokens)", 400, 4000,
                               rag.DEFAULT_MAX_TOKENS, 100)

# the index must have been built from exactly this data
if emb.index_fingerprint(persist_dir) != st.session_state.corpus_fp:
    st.warning("The search index doesn't match the current data (files were added or the "
               "data changed). Recompute embeddings in **Embedding Space** to rebuild it.")
    st.stop()

flt = ui.active_filters()
retr_kwargs = dict(
    persist_dir=persist_dir, space=space, top_k=top_k,
    entities=flt.get("brands"), sources=flt.get("sources"),
    date_from=flt.get("date_from"), date_to=flt.get("date_to"),
    grounding_threshold=threshold, visual_threshold=visual_threshold,
    min_visual=min_visual, max_per_entity=max_per_entity or None)

st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("rag_log", [])
st.session_state.rag_config = {k: (str(v) if isinstance(v, datetime.date) else v)
                               for k, v in retr_kwargs.items()} | {
    "model": model, "max_tokens": max_tokens, "use_memory": use_memory,
    "use_analytics": use_analytics}

tab_ask, tab_quality, tab_log = st.tabs(["Ask", "Quality checks", "History"])


# --------------------------------------------------------------------------- #
def _evidence_card(i: int, ch: rag.RetrievedChunk) -> None:
    with st.container(border=True):
        date = pd.to_datetime(ch.date, errors="coerce")
        st.markdown(f"**E{i}** · {ch.entity} · {ui.source_label(ch.source)}"
                    + (f" · {date:%d %b %Y}" if pd.notna(date) else ""))
        if ch.modality in ("image", "video") and ch.thumbnail:
            try:
                st.image(ch.thumbnail, width="stretch")
            except Exception:  # noqa: BLE001 - a missing/blocked image shouldn't break the card
                pass
        text = ch.text.strip()
        if text:
            st.caption(text[:320] + ("…" if len(text) > 320 else ""))
        if ch.link:
            st.markdown(f"[Open original ↗]({ch.link})")


def _render_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.write(turn["query"])
    with st.chat_message("assistant"):
        if turn.get("answer"):
            st.markdown(turn["answer"])
        else:
            st.info(turn.get("reason") or "No answer.")
        chunks = turn.get("chunks") or []
        if chunks:
            with st.expander(f"Evidence ({len(chunks)})", expanded=not turn.get("answer")):
                for start in range(0, len(chunks), 3):
                    cols = st.columns(3)
                    for col, (i, ch) in zip(cols, list(enumerate(chunks, 1))[start:start + 3]):
                        with col:
                            _evidence_card(i, ch)


def _ask(query: str) -> None:
    te, ce = _text_encoder(), _clip_encoder()
    history = ([(t["query"], t["answer"]) for t in st.session_state.chat_history
                if t.get("answer")][-3:] if use_memory else None)
    analytics = rag.build_analytics_summary(ui.corpus().merge(
        ui.sentiment()[["id", "sent_score"]], on="id", how="left")) if use_analytics else None
    turn = {"query": query, "answer": "", "reason": "", "chunks": []}
    with st.spinner("Searching …"):
        try:
            if key:
                ans = rag.answer_query(query, **retr_kwargs, conversation_history=history,
                                       analytics_context=analytics, model=model,
                                       api_key=key, max_tokens=max_tokens,
                                       text_encoder=te, clip_encoder=ce)
                result = ans.retrieval
                turn["answer"] = "" if ans.refused else ans.answer
                turn["reason"] = ans.reason
                n_cit = len(ans.citations)
            else:
                result = rag.retrieve(query, **retr_kwargs, conversation_history=history,
                                      text_encoder=te, clip_encoder=ce)
                turn["reason"] = ("Add a Gemini API key in the sidebar for a written answer. "
                                  "The closest evidence is below.")
                n_cit = 0
        except (ImportError, FileNotFoundError, PermissionError, RuntimeError) as exc:
            st.error(str(exc))
            return
    turn["chunks"] = result.chunks
    st.session_state.chat_history = (st.session_state.chat_history + [turn])[-10:]
    st.session_state.rag_log.append({
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "query": query, "grounded": result.grounded,
        "best_match": round(result.max_similarity, 3), "evidence_items": len(result.chunks),
        "citations": n_cit, "answered": bool(turn["answer"]), "reason": turn["reason"],
        "answer": turn["answer"]})


# --------------------------------------------------------------------------- #
with tab_ask:
    ui.filter_note()
    pending = st.session_state.pop("pending_query", None)
    if not st.session_state.chat_history and not pending:
        st.caption("Try one of these:")
        cols = st.columns(len(EXAMPLES))
        for col, q in zip(cols, EXAMPLES):
            if col.button(q, width="stretch"):
                st.session_state.pending_query = q
                st.rerun()
    for turn in st.session_state.chat_history:
        _render_turn(turn)
    query = st.chat_input("Ask about the brands, their customers or the press …")
    query = query or pending
    if query:
        _ask(query)
        st.rerun()
    if st.session_state.chat_history:
        if st.button("New conversation"):
            st.session_state.chat_history = []
            st.rerun()

# --------------------------------------------------------------------------- #
with tab_quality:
    st.markdown("**Search quality**")
    st.caption("Holds out 30% of records as queries and checks whether each one's nearest "
               "match among the other 70% belongs to the same brand (or source). Higher "
               "means the embeddings keep related content together.")
    embed_result = st.session_state.get("embeddings")
    if embed_result is None:
        st.info("Needs embeddings — recompute them in Embedding Space.")
    else:
        e1, e2, e3, e4 = st.columns(4)
        eval_space = e1.radio("Space", ["clip", "minilm"], key="eval_space",
                              format_func={"clip": "Image + text", "minilm": "Text"}.get)
        eval_group = e2.selectbox("Same", ["entity", "source", "voice"], key="eval_group",
                                  format_func=lambda c: "brand" if c == "entity" else c)
        eval_test_frac = e3.slider("Held-out share", 0.1, 0.5, 0.3, 0.05, key="eval_test_frac")
        eval_seed = e4.number_input("Seed", 0, 10_000, 42, key="eval_seed")
        if st.button("Run search check"):
            try:
                split = emb.retrieval_split_eval(embed_result, space=eval_space,
                                                 group_col=eval_group,
                                                 test_frac=eval_test_frac, seed=int(eval_seed))
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state.retrieval_split = split
                s = split.summary()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Searched records (70%)", f"{s['n_train']:,}")
                m2.metric("Queries (30%)", f"{s['n_test']:,}")
                m3.metric("Mean top-1 similarity", f"{s['mean_top1_similarity']:.3f}")
                m4.metric("Same-group accuracy", f"{s['same_group_accuracy']:.0%}")
                st.plotly_chart(emb.plot_retrieval_split(split), width="stretch")

    st.divider()
    st.markdown("**Answer quality**")
    st.caption("Level 1 checks that search finds evidence about the right brand and topic "
               "(no API call). Level 2 generates answers and checks they stay faithful to "
               "the evidence (uses the API).")
    default_cases = pd.DataFrame([
        {"question": c.query, "expected_brands": ", ".join(c.expected_entities),
         "expected_keywords": ", ".join(c.expected_keywords)}
        for c in rag_eval.DEFAULT_EVAL_CASES])
    edited_cases = st.data_editor(default_cases, num_rows="dynamic", width="stretch",
                                  key="eval_cases_editor", hide_index=True)
    cases = [rag_eval.EvalCase(
        str(r["question"]).strip(),
        expected_entities=[e.strip() for e in str(r["expected_brands"]).split(",") if e.strip()],
        expected_keywords=[k.strip() for k in str(r["expected_keywords"]).split(",") if k.strip()])
        for _, r in edited_cases.iterrows() if str(r.get("question", "")).strip()]
    eval_kwargs = dict(persist_dir=persist_dir, space=space, top_k=top_k,
                       max_per_entity=max_per_entity or None, grounding_threshold=threshold)
    ev1, ev2 = st.columns(2)
    if ev1.button("Run Level 1 (search)"):
        with st.spinner(f"Searching for {len(cases)} question(s) …"):
            res = rag_eval.evaluate_retrieval(cases, text_encoder=_text_encoder(),
                                              clip_encoder=_clip_encoder(), **eval_kwargs)
        st.session_state.rag_eval_retrieval = res
        st.metric("Found the expected evidence", f"{res['hit'].mean():.0%}" if len(res) else "—")
        st.dataframe(res, width="stretch", hide_index=True)
    run_judge = ev2.checkbox("Also check faithfulness (1 extra API call per question)", True,
                             disabled=not key)
    if ev2.button("Run Level 2 (answers)", disabled=not key,
                  help=None if key else "Needs a Gemini API key."):
        with st.spinner(f"Answering and checking {len(cases)} question(s) …"):
            analytics = rag.build_analytics_summary(ui.corpus()) if use_analytics else None
            gen = rag_eval.evaluate_generation(
                cases, text_encoder=_text_encoder(), clip_encoder=_clip_encoder(),
                analytics_context=analytics, model=model, api_key=key,
                max_tokens=max_tokens, judge=run_judge, **eval_kwargs)
        st.session_state.rag_eval_generation = gen
        answered = int((~gen["refused"]).sum())
        faithful = gen["faithful"].dropna()
        m1, m2 = st.columns(2)
        m1.metric("Answered", f"{answered}/{len(gen)}")
        m2.metric("Faithful to evidence", f"{faithful.mean():.0%}" if len(faithful) else "—")
        st.dataframe(gen.drop(columns=["answer"]), width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
with tab_log:
    if not st.session_state.rag_log:
        st.caption("Questions asked this session will appear here.")
    else:
        log_df = pd.DataFrame(st.session_state.rag_log)
        st.dataframe(log_df, width="stretch", hide_index=True)
        st.download_button("Download (CSV)", log_df.to_csv(index=False).encode("utf-8"),
                           "questions_log.csv", "text/csv")
