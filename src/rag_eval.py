"""RAG evaluation — two separate levels, matching the retrieval-vs-generation
distinction: high embedding similarity does not mean the retrieved evidence
actually answers the question, and correct evidence does not guarantee the
LLM used it faithfully. Building the RAG pipeline is the easy part; knowing
whether it's actually working is the part this module is for.

Level 1 — retrieval evaluation (:func:`evaluate_retrieval`): for a small
hand-authored set of realistic questions, each tagged with which entity or
keyword the *correct* evidence should involve, check whether
:func:`src.rag.retrieve` actually surfaced matching evidence. Pure lexical/
metadata matching against already-retrieved chunks — no LLM call, no API key,
no ground-truth passage labels needed (this corpus has none).

Level 2 — generation evaluation (:func:`evaluate_generation`): given a
generated answer, score citation coverage (regex-only, always available) and
optionally an LLM-as-judge faithfulness check (needs a Gemini key) that flags
whether the answer stayed inside its evidence or drifted from it.

Notebook use::

    from src.rag_eval import DEFAULT_EVAL_CASES, evaluate_retrieval
    results = evaluate_retrieval(DEFAULT_EVAL_CASES, persist_dir=".chroma")
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src import rag


@dataclass
class EvalCase:
    """One hand-authored evaluation question.

    ``expected_entities``/``expected_keywords`` describe what a *correct*
    retrieval should surface — not a full gold-label passage (this corpus
    has none), but a cheap, inspectable proxy: did the system find evidence
    about the right brand/topic at all.
    """
    query: str
    expected_entities: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)
    notes: str = ""


# Anchored to real content actually collected in data/real/anita_dongre/ —
# every case below has a genuine matching post/review/news item in the corpus.
DEFAULT_EVAL_CASES: list[EvalCase] = [
    EvalCase("What fit or sizing complaints do customers have about Ritu Kumar?",
             expected_entities=["Ritu Kumar"],
             expected_keywords=["fit", "size", "uneven"],
             notes="Real Nykaa Fashion review + Reddit threads exist for this."),
    EvalCase("Has Anita Dongre faced any plagiarism or copying controversy?",
             expected_entities=["Anita Dongre"],
             expected_keywords=["plagiarism", "copied", "inspired", "overlapping"],
             notes="Real Hindustan Times 'Love All' campaign controversy article exists."),
    EvalCase("What happened between Masaba Gupta and Kangana Ranaut over a saree?",
             expected_entities=["House of Masaba"],
             expected_keywords=["kangana", "saree", "consent"],
             notes="Real news coverage + Reddit thread exist."),
    EvalCase("Are there any complaints about Sabyasachi's customer service?",
             expected_entities=["Sabyasachi"],
             expected_keywords=["service", "staff", "shopping", "bias"],
             notes="Real 'Sabyasachi ruined my wedding shopping' Reddit thread exists."),
    EvalCase("What is Raw Mango's approach to working with weavers and craftspeople?",
             expected_entities=["Raw Mango"],
             expected_keywords=["weaver", "handloom", "craft", "margin"],
             notes="Real news coverage exists."),
]


def _case_hit(chunks: list, case: EvalCase) -> dict:
    """Pure lexical/metadata check: did *any* retrieved chunk match this
    case's expected entity or keyword? No LLM, no gold passages — a cheap,
    always-available Level-1 signal."""
    matched = []
    for i, c in enumerate(chunks, 1):
        entity_hit = bool(case.expected_entities) and c.entity in case.expected_entities
        text_low = (c.text or "").lower()
        keyword_hit = any(kw.lower() in text_low for kw in case.expected_keywords)
        if entity_hit or keyword_hit:
            matched.append({"rank": i, "id": c.id, "entity": c.entity,
                            "similarity": round(c.similarity, 3),
                            "matched_on": "entity" if entity_hit else "keyword"})
    return {"hit": len(matched) > 0,
           "precision_at_k": len(matched) / len(chunks) if chunks else 0.0,
           "matched": matched}


def evaluate_retrieval(cases: list[EvalCase], *, persist_dir: str = ".chroma",
                       space: str = "hybrid", top_k: int = 6, text_encoder=None,
                       clip_encoder=None, max_per_entity: int | None = None,
                       grounding_threshold: float = rag.DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Level 1 — retrieval evaluation. For each case, retrieve top-k evidence
    and check whether it surfaced the expected entity/keyword: "did we find
    the right evidence," answered without any ground-truth passage labels or
    LLM call. One row per case; see module docstring for the framing."""
    rows = []
    for case in cases:
        result = rag.retrieve(
            case.query, persist_dir=persist_dir, space=space, top_k=top_k,
            text_encoder=text_encoder, clip_encoder=clip_encoder,
            max_per_entity=max_per_entity, grounding_threshold=grounding_threshold)
        m = _case_hit(result.chunks, case)
        rows.append({
            "query": case.query,
            "expected_entities": ", ".join(case.expected_entities),
            "expected_keywords": ", ".join(case.expected_keywords),
            "n_retrieved": len(result.chunks), "hit": m["hit"],
            "precision_at_k": round(m["precision_at_k"], 2),
            "max_similarity": round(result.max_similarity, 3),
            "grounded": result.grounded, "notes": case.notes,
        })
    return pd.DataFrame(rows)


def citation_coverage(answer: str, n_chunks: int) -> float:
    """Fraction of retrieved chunks the answer actually cited (``[E#]`` tags
    within range 1..n_chunks). Pure regex, no API call — a cheap, always-on
    Level-2 signal: an answer that ignores most of its evidence, or cites
    tags that don't exist, is suspicious even before any judge call."""
    if n_chunks == 0:
        return 0.0
    tags = {int(m) for m in re.findall(r"\[E(\d+)\]", answer or "")}
    valid = {t for t in tags if 1 <= t <= n_chunks}
    return len(valid) / n_chunks


JUDGE_PROMPT = (
    "You are a strict fact-checker. You will be given EVIDENCE (numbered "
    "passages, and possibly an ANALYTICS SUMMARY of precomputed statistics) "
    "and an ANSWER that claims to be based only on those. Check whether "
    "every claim in the ANSWER is actually supported — flag anything that "
    "looks added, exaggerated, or not present in what was given.\n\n"
    "Respond in exactly this format:\n"
    "VERDICT: <FAITHFUL or UNFAITHFUL>\n"
    "REASON: <one sentence>"
)


def judge_faithfulness(answer: str, chunks: list, *, analytics_context: str | None = None,
                       api_key: str | None = None, model: str = rag.DEFAULT_MODEL,
                       max_tokens: int = 200) -> dict:
    """Level 2 — LLM-as-judge generation evaluation: does the answer stay
    inside the evidence it was given, or drift from it? Needs a Gemini key
    (reuses ``rag._gemini_generate`` — the same dual-SDK call the app's own
    answer generation uses, just with a fact-checking system prompt instead
    of an answering one). Returns ``{"faithful": bool | None, "reason": str}``
    — ``None`` means the judge call itself failed, never a silent "faithful".
    """
    evidence = rag.build_context(chunks)
    blocks = [f"EVIDENCE:\n{evidence}"]
    if analytics_context:
        blocks.append(analytics_context)
    blocks.append(f"ANSWER:\n{answer}")
    user_text = "\n\n".join(blocks)
    try:
        text, _usage, refused, reason = rag._gemini_generate(
            JUDGE_PROMPT, user_text, model, api_key, max_tokens)
    except (ImportError, PermissionError, RuntimeError) as exc:
        return {"faithful": None, "reason": f"judge call failed: {exc}"}
    if refused or not text:
        return {"faithful": None, "reason": reason or "empty judge response"}
    verdict_match = re.search(r"VERDICT:\s*(FAITHFUL|UNFAITHFUL)", text, re.I)
    reason_match = re.search(r"REASON:\s*(.+)", text, re.I)
    faithful = (verdict_match.group(1).upper() == "FAITHFUL") if verdict_match else None
    reason_text = reason_match.group(1).strip() if reason_match else text.strip()
    return {"faithful": faithful, "reason": reason_text}


def evaluate_generation(cases: list[EvalCase], *, persist_dir: str = ".chroma",
                        space: str = "hybrid", top_k: int = 6, text_encoder=None,
                        clip_encoder=None, max_per_entity: int | None = None,
                        grounding_threshold: float = rag.DEFAULT_THRESHOLD,
                        analytics_context: str | None = None,
                        model: str = rag.DEFAULT_MODEL, api_key: str | None = None,
                        max_tokens: int = rag.DEFAULT_MAX_TOKENS,
                        judge: bool = True) -> pd.DataFrame:
    """Level 2 — generation evaluation. For each case, actually generates an
    answer (one Gemini call per case, plus one more per case for the judge if
    ``judge=True`` — this costs real API calls, unlike :func:`evaluate_retrieval`)
    and scores citation coverage + optional faithfulness judgement."""
    rows = []
    for case in cases:
        ans = rag.answer_query(
            case.query, persist_dir=persist_dir, space=space, top_k=top_k,
            text_encoder=text_encoder, clip_encoder=clip_encoder,
            max_per_entity=max_per_entity, grounding_threshold=grounding_threshold,
            analytics_context=analytics_context, model=model, api_key=api_key,
            max_tokens=max_tokens)
        coverage = citation_coverage(ans.answer, len(ans.retrieval.chunks)) if not ans.refused else 0.0
        verdict = {"faithful": None, "reason": "skipped"}
        if judge and not ans.refused and ans.answer:
            verdict = judge_faithfulness(ans.answer, ans.retrieval.chunks,
                                         analytics_context=analytics_context,
                                         api_key=api_key, model=model)
        rows.append({
            "query": case.query, "refused": ans.refused, "reason": ans.reason,
            "n_citations": len(ans.citations), "citation_coverage": round(coverage, 2),
            "faithful": verdict["faithful"], "judge_reason": verdict["reason"],
            "answer": ans.answer,
        })
    return pd.DataFrame(rows)
