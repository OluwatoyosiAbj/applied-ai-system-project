"""
Natural-language planner for VibeFinder Agent.

Turns a free-text request into a structured `Intent`: a recommender profile
(genre / mood / energy / acousticness) plus per-feature weights and a record of the
evidence used. This is the "plan" stage of the agentic loop.

The planner is RAG-driven: the target values come primarily from the retrieved
knowledge records (`retriever.py`). On top of that it applies a small set of explicit
overrides parsed straight from the query (e.g. the words "high energy" or "acoustic"),
because a user's explicit words should beat a retrieved default. It also detects
internal contradictions (e.g. "sad" + "high energy") so the checker can warn instead
of silently resolving them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.retriever import (
    KnowledgeRecord,
    RetrievalResult,
    best_context,
    best_genre,
    retrieve,
)

# Explicit energy cues parsed directly from the query, overriding retrieved defaults.
_ENERGY_CUES = {
    "very high energy": 0.95, "high energy": 0.85, "energetic": 0.85, "intense": 0.9,
    "upbeat": 0.8, "hype": 0.9, "pumped": 0.9, "fast": 0.8,
    "medium energy": 0.5, "moderate": 0.5,
    "low energy": 0.3, "mellow": 0.35, "calm": 0.3, "slow": 0.3, "quiet": 0.25,
}

_MOOD_WORDS = {
    "happy": "happy", "sad": "sad", "chill": "chill", "intense": "intense",
    "peaceful": "peaceful", "focused": "focused", "moody": "moody",
    "relaxed": "relaxed", "melancholic": "melancholic", "energetic": "energetic",
}

# Mood pairs that cannot both be satisfied; used for contradiction detection.
_CONFLICTS = [
    ({"sad", "melancholic"}, {"happy", "energetic"}),
    ({"peaceful", "chill", "relaxed"}, {"intense"}),
]


@dataclass
class Intent:
    """Structured plan produced from a free-text query."""
    query: str
    prefs: Dict[str, object] = field(default_factory=dict)   # genre/mood/energy/likes_acoustic
    weights: Dict[str, float] = field(default_factory=dict)  # per-feature scoring weights
    evidence: List[str] = field(default_factory=list)        # human-readable provenance
    retrieved: List[RetrievalResult] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    resolved: bool = True                                    # False => nothing retrieved


# Default scoring weights, overridden per-context by weight_hint parsing.
_DEFAULT_WEIGHTS = {"genre": 3.0, "mood": 2.0, "energy": 2.0, "acoustic": 1.5}


def _apply_weight_hint(hint: str, weights: Dict[str, float]) -> None:
    """Nudge weights based on a context's weight_hint text (transparent heuristic)."""
    hint = hint.lower()
    if "energy" in hint and ("dominant" in hint or "most" in hint):
        weights["energy"] = 3.5
    if "mood" in hint and "most" in hint:
        weights["mood"] = 3.0
    if "acousticness" in hint and "most" in hint:
        weights["acoustic"] = 2.5
    if "danceability" in hint:
        weights["danceability"] = 1.0
    if "valence" in hint and "most" in hint:
        weights["valence"] = 2.5


def detect_conflicts(query: str) -> List[str]:
    """Return human-readable warnings for internally contradictory requests."""
    q = query.lower()
    present = {mood for word, mood in _MOOD_WORDS.items() if re.search(rf"\b{word}\b", q)}
    # Also treat explicit high-energy cues as an "energetic" signal for conflict checks.
    if any(cue in q for cue in ("high energy", "very high energy", "hype", "intense", "energetic")):
        present.add("energetic")
    warnings: List[str] = []
    for group_a, group_b in _CONFLICTS:
        a = present & group_a
        b = present & group_b
        if a and b:
            warnings.append(
                f"Conflicting request: '{', '.join(sorted(a))}' vs "
                f"'{', '.join(sorted(b))}'. These rarely coexist in one song; "
                f"results will favor whichever signal the catalog can satisfy."
            )
    return warnings


def _parse_energy_override(query: str) -> Optional[float]:
    """Return an explicit energy target if the query names one, else None."""
    q = query.lower()
    # Longer phrases first so 'very high energy' wins over 'high energy'.
    for cue in sorted(_ENERGY_CUES, key=len, reverse=True):
        if cue in q:
            return _ENERGY_CUES[cue]
    return None


def _parse_acoustic_override(query: str) -> Optional[bool]:
    q = query.lower()
    if any(w in q for w in ("acoustic", "unplugged", "organic", "guitar")):
        return True
    if any(w in q for w in ("produced", "electronic", "synth", "edm")):
        return False
    return None


def _parse_mood_override(query: str) -> Optional[str]:
    q = query.lower()
    for word, mood in _MOOD_WORDS.items():
        if re.search(rf"\b{word}\b", q):
            return mood
    return None


def plan(query: str, records: List[KnowledgeRecord]) -> Intent:
    """
    Build an Intent from a query by retrieving knowledge and layering explicit cues.

    Order of precedence (highest first): explicit words in the query >
    retrieved context targets > retrieved genre > safe defaults.
    """
    intent = Intent(query=query)
    results = retrieve(query, records, top_k=4)
    intent.retrieved = results

    # If retrieval found nothing, mark unresolved so the checker can refuse safely.
    if not results:
        intent.resolved = False
        intent.warnings.append(
            "No knowledge context matched this request. Falling back to neutral "
            "defaults; confidence will be low."
        )
        intent.prefs = {"genre": "", "mood": "", "energy": 0.5, "likes_acoustic": False}
        intent.weights = dict(_DEFAULT_WEIGHTS)
        return intent

    weights = dict(_DEFAULT_WEIGHTS)
    prefs: Dict[str, object] = {"genre": "", "mood": "", "energy": 0.5, "likes_acoustic": False}

    ctx = best_context(results)
    if ctx:
        t = ctx.record.targets
        prefs["genre"] = t.get("genre", prefs["genre"])
        prefs["mood"] = t.get("mood", prefs["mood"])
        prefs["energy"] = t.get("energy", prefs["energy"])
        prefs["likes_acoustic"] = t.get("likes_acoustic", prefs["likes_acoustic"])
        _apply_weight_hint(ctx.record.weight_hint, weights)
        intent.evidence.append(
            f"Retrieved context '{ctx.record.name}' "
            f"(score {ctx.score:.1f}, matched: {', '.join(ctx.matched_terms)}) "
            f"from {ctx.record.source}"
        )

    # A directly named genre in the query overrides the context's default genre.
    gen = best_genre(results)
    if gen and gen.score >= 3.0:
        prefs["genre"] = gen.record.name
        intent.evidence.append(
            f"Retrieved genre '{gen.record.name}' "
            f"(score {gen.score:.1f}, matched: {', '.join(gen.matched_terms)})"
        )

    # Explicit query cues win last.
    e = _parse_energy_override(query)
    if e is not None:
        prefs["energy"] = e
        intent.evidence.append(f"Explicit energy cue in query -> target energy {e}")
    m = _parse_mood_override(query)
    if m is not None:
        prefs["mood"] = m
        intent.evidence.append(f"Explicit mood word in query -> mood '{m}'")
    a = _parse_acoustic_override(query)
    if a is not None:
        prefs["likes_acoustic"] = a
        intent.evidence.append(f"Explicit acoustic cue in query -> likes_acoustic={a}")

    intent.prefs = prefs
    intent.weights = weights
    intent.warnings.extend(detect_conflicts(query))
    return intent
