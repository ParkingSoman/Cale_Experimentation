"""Strict Zero-Overlap Audit between Smorgasbord Donor Prompts/Traces and Held-Out Eval Suites."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

WORD_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS: Set[str] = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "can", "will", "into",
    "only", "one", "two", "each", "all", "any", "use", "using", "write", "give",
    "return", "function", "python", "answer", "explain", "output", "input",
    "following", "below", "exact", "single", "without", "more", "than", "when",
    "what", "which", "where", "how", "why", "does", "should", "must", "would",
    "could", "short", "brief", "clear", "concise", "example", "examples",
    "code", "line", "lines", "value", "values", "true", "false", "yes", "no",
    "decide", "label", "respond", "command", "shell", "clause", "contract",
    "safe", "dangerous", "risky", "bug", "clean", "blunder", "sound", "move",
    "position", "chess", "rust", "borrow", "checker", "error", "fix", "fixed",
    "query", "sqlite", "regex", "match", "table", "rows", "student", "asks",
    "help", "problem", "step", "question", "guide", "never", "reveal", "final",
    "claim", "premise", "rate", "scale", "score", "request", "category",
}


def tokenize_words(text: str) -> List[str]:
    return WORD_RE.findall(text.lower())


def ngrams(words: Sequence[str], n: int) -> Set[Tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def content_words(text: str) -> Set[str]:
    return {w for w in tokenize_words(text) if len(w) >= 5 and w not in STOPWORDS}


def strip_shared_wrapper(text: str) -> str:
    """Remove fixed task-framing headers so overlap checks test real problem payloads."""
    for prefix in (
        "You are a strict Socratic tutor. Guide the student with questions and NEVER reveal the final answer.\n",
        "You are a strict Socratic tutor. A student asks: ",
    ):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def audit_donor_eval_overlap(
    donor_texts: Dict[str, Sequence[str]],
    eval_items: Sequence[Dict[str, Any]],
    *,
    prompt_ngram_n: int = 6,
) -> Dict[str, Any]:
    """Verify zero non-trivial prompt/body n-gram overlap between donors and held-out eval items."""
    donor_ng: Dict[Tuple[str, ...], List[str]] = {}
    for bank, texts in donor_texts.items():
        for idx, txt in enumerate(texts):
            ws = tokenize_words(strip_shared_wrapper(txt))
            for ng in ngrams(ws, prompt_ngram_n):
                if sum(1 for w in ng if len(w) >= 5 and w not in STOPWORDS) < 2:
                    continue
                donor_ng.setdefault(ng, []).append(f"{bank}:{idx}")

    collisions: List[Dict[str, Any]] = []
    for item in eval_items:
        eid = str(item.get("id", "unknown"))
        etxt = str(item["raw"]) if "raw" in item else strip_shared_wrapper(str(item.get("prompt", "")))
        ws = tokenize_words(etxt)
        hits = []
        for ng in ngrams(ws, prompt_ngram_n):
            if ng in donor_ng:
                hits.append({"ngram": " ".join(ng), "donors": donor_ng[ng][:3]})
        if hits:
            collisions.append({"eval_id": eid, "hits": hits[:5]})

    return dict(
        ok=(len(collisions) == 0),
        n_donor_banks=len(donor_texts),
        n_donor_docs=sum(len(v) for v in donor_texts.values()),
        n_eval_items=len(eval_items),
        n_collisions=len(collisions),
        collisions=collisions,
    )
