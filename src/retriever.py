"""
RAG retrieval layer for VibeFinder Agent.

This module is the "R" in RAG. It parses the two knowledge-base files
(`knowledge/use_cases.md` and `knowledge/genres.md`) into structured records and
retrieves the records most relevant to a free-text user query using a transparent,
dependency-free scoring function (token overlap + trigger matching).

The retrieved records are *not* printed alongside a separate answer — they are fed
directly into the planner (`nlu.py`), where their `targets` become the scoring
profile the recommender uses. Retrieval therefore changes what the system recommends,
which is the integration requirement for the RAG feature.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Words that carry no retrieval signal and would create false matches.
_STOPWORDS = {
    "a", "an", "the", "for", "to", "of", "and", "or", "some", "something",
    "me", "i", "want", "need", "give", "play", "please", "music", "song",
    "songs", "track", "tracks", "with", "that", "is", "im", "my", "get",
    "find", "recommend", "like", "would", "can", "you", "on", "in", "at",
}

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge")


def _tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, drop stopwords. Deterministic."""
    tokens = re.findall(r"[a-z0-9\-]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


@dataclass
class KnowledgeRecord:
    """One retrievable knowledge entry (a context or a genre)."""
    kind: str                       # "context" or "genre"
    name: str
    triggers: List[str] = field(default_factory=list)
    description: str = ""
    targets: Dict[str, object] = field(default_factory=dict)
    weight_hint: str = ""
    source: str = ""                # file the record came from, for logging/provenance


def _parse_targets(raw: str) -> Dict[str, object]:
    """Parse 'genre=lofi, energy=0.35, likes_acoustic=true' into a typed dict."""
    targets: Dict[str, object] = {}
    for part in raw.split(","):
        if "=" not in part:
            continue
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if value.lower() in ("true", "false"):
            targets[key] = value.lower() == "true"
        else:
            try:
                targets[key] = float(value)
            except ValueError:
                targets[key] = value
    return targets


def load_knowledge(knowledge_dir: str = KNOWLEDGE_DIR) -> List[KnowledgeRecord]:
    """Parse all markdown knowledge files into a flat list of KnowledgeRecords."""
    records: List[KnowledgeRecord] = []

    use_cases_path = os.path.join(knowledge_dir, "use_cases.md")
    if os.path.exists(use_cases_path):
        records.extend(_parse_block_file(use_cases_path, kind="context", header="context"))

    genres_path = os.path.join(knowledge_dir, "genres.md")
    if os.path.exists(genres_path):
        records.extend(_parse_block_file(genres_path, kind="genre", header="genre"))

    return records


def _parse_block_file(path: str, kind: str, header: str) -> List[KnowledgeRecord]:
    """Parse a markdown file whose records start with '## <header>: <name>'."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    records: List[KnowledgeRecord] = []
    # Split on the record header, keeping everything until the next header.
    blocks = re.split(rf"^##\s+{header}:\s*", text, flags=re.MULTILINE)[1:]
    for block in blocks:
        lines = block.strip().splitlines()
        if not lines:
            continue
        name = lines[0].strip()
        rec = KnowledgeRecord(kind=kind, name=name, source=os.path.basename(path))
        for line in lines[1:]:
            key, _, value = line.partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "triggers" or key == "aliases":
                rec.triggers = [t.strip() for t in value.split(",") if t.strip()]
            elif key == "description":
                rec.description = value
            elif key == "targets":
                rec.targets = _parse_targets(value)
            elif key == "weight_hint":
                rec.weight_hint = value
        records.append(rec)
    return records


@dataclass
class RetrievalResult:
    """A knowledge record plus the score and matched terms that retrieved it."""
    record: KnowledgeRecord
    score: float
    matched_terms: List[str]


def retrieve(query: str, records: List[KnowledgeRecord], top_k: int = 3) -> List[RetrievalResult]:
    """
    Return the top_k knowledge records most relevant to `query`, ranked by relevance.

    Scoring (transparent, no external model):
      +3.0  for each trigger phrase that appears verbatim in the query
      +1.0  for each shared token between the query and a trigger phrase
    Records with a zero score are dropped, so an unrelated query returns [] and the
    caller can trigger a low-confidence guardrail instead of guessing.
    """
    query_lower = query.lower()
    query_tokens = set(_tokenize(query))
    results: List[RetrievalResult] = []

    for rec in records:
        score = 0.0
        matched: List[str] = []
        trigger_tokens: set = set()
        for trigger in rec.triggers:
            trigger = trigger.lower()
            if trigger in query_lower:
                score += 3.0
                matched.append(trigger)
            trigger_tokens.update(_tokenize(trigger))

        overlap = query_tokens & trigger_tokens
        if overlap:
            score += float(len(overlap))
            matched.extend(sorted(overlap))

        if score > 0:
            results.append(RetrievalResult(record=rec, score=score,
                                           matched_terms=sorted(set(matched))))

    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]


def best_context(results: List[RetrievalResult]) -> Optional[RetrievalResult]:
    """Return the highest-scoring 'context' record from a retrieval, if any."""
    for r in results:
        if r.record.kind == "context":
            return r
    return None


def best_genre(results: List[RetrievalResult]) -> Optional[RetrievalResult]:
    """Return the highest-scoring 'genre' record from a retrieval, if any."""
    for r in results:
        if r.record.kind == "genre":
            return r
    return None
