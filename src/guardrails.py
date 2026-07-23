"""
Guardrails and confidence scoring for VibeFinder Agent.

This module is the "check" half of the agentic loop. After the recommender produces a
ranked list, these functions decide whether the system should trust that list:

  * validate_input      - reject empty / overlong / non-textual queries up front.
  * compute_confidence  - a 0.0-1.0 score derived from how well the top result matched
                          and how clearly it beat the runner-up.
  * verify_results      - self-check: do the top recommendations actually satisfy the
                          planned intent? Produces pass/fail checks the agent can act on.

The point of separating this out is that the agent can *refuse* or *warn* instead of
returning a confident-looking answer with no basis - the exact failure mode documented
in the base project's evaluation (a low top score printed as if it were a great match).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from src.recommender import max_possible_score

MAX_QUERY_LEN = 300
LOW_CONFIDENCE = 0.35     # below this the agent warns the user the answer is weak


@dataclass
class InputCheck:
    ok: bool
    reason: str = ""


def validate_input(query: str) -> InputCheck:
    """Front-line guardrail: catch bad input before any work is done."""
    if query is None:
        return InputCheck(False, "Query was None.")
    if not isinstance(query, str):
        return InputCheck(False, f"Query must be text, got {type(query).__name__}.")
    stripped = query.strip()
    if not stripped:
        return InputCheck(False, "Query was empty.")
    if len(stripped) > MAX_QUERY_LEN:
        return InputCheck(False, f"Query too long ({len(stripped)} > {MAX_QUERY_LEN} chars).")
    return InputCheck(True)


def compute_confidence(top_score: float, runner_up_score: float,
                       weights: Dict, resolved: bool) -> float:
    """
    Map a ranking outcome to a 0.0-1.0 confidence.

    Two ingredients:
      * coverage - how much of the maximum achievable score the top song earned.
      * margin   - how clearly the top song beat the runner-up (ties => low confidence).
    If the planner couldn't resolve the query to any known context, confidence is capped
    low regardless of score, because the profile it scored against was a guess.
    """
    max_score = max_possible_score(weights) or 1.0
    coverage = max(0.0, min(1.0, top_score / max_score))
    spread = max_score * 0.25 or 1.0
    margin = max(0.0, min(1.0, (top_score - runner_up_score) / spread))
    confidence = round(0.7 * coverage + 0.3 * margin, 2)
    if not resolved:
        confidence = min(confidence, 0.3)
    return confidence


@dataclass
class VerifyResult:
    passed: bool
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)  # (name, ok, detail)


def verify_results(intent_prefs: Dict, top_song: Dict) -> VerifyResult:
    """
    Self-check the #1 recommendation against the planned intent.

    Each check is soft (a song rarely satisfies every axis), so the overall pass
    requires a majority of applicable checks to hold. Failures are surfaced to the user
    rather than hidden.
    """
    checks: List[Tuple[str, bool, str]] = []

    want_genre = str(intent_prefs.get("genre", "") or "")
    if want_genre:
        ok = top_song["genre"].lower() == want_genre.lower()
        checks.append(("genre", ok,
                       f"wanted {want_genre}, got {top_song['genre']}"))

    want_mood = str(intent_prefs.get("mood", "") or "")
    if want_mood:
        ok = top_song["mood"].lower() == want_mood.lower()
        checks.append(("mood", ok,
                       f"wanted {want_mood}, got {top_song['mood']}"))

    target_energy = float(intent_prefs.get("energy", 0.5))
    ediff = abs(top_song["energy"] - target_energy)
    checks.append(("energy", ediff <= 0.25,
                   f"target {target_energy:.2f}, got {top_song['energy']:.2f} "
                   f"(gap {ediff:.2f})"))

    if "likes_acoustic" in intent_prefs:
        likes = bool(intent_prefs["likes_acoustic"])
        ok = (top_song["acousticness"] > 0.6) if likes else (top_song["acousticness"] < 0.5)
        checks.append(("acoustic", ok,
                       f"likes_acoustic={likes}, acousticness={top_song['acousticness']:.2f}"))

    applicable = len(checks)
    passed_count = sum(1 for _, ok, _ in checks if ok)
    passed = applicable == 0 or passed_count >= (applicable + 1) // 2
    return VerifyResult(passed=passed, checks=checks)
