"""
VibeFinder Agent: the agentic orchestration layer.

Implements a plan -> act -> check -> (revise) loop over the RAG planner and the
weighted recommender:

  1. PLAN   - validate input, retrieve knowledge, build a structured Intent (nlu.plan).
  2. ACT    - score every song with the intent's weights and rank them.
  3. CHECK  - compute a confidence score and self-verify the #1 result against intent.
  4. REVISE - if the check fails or confidence is low, relax the plan once (drop the
              hard genre constraint, lean on energy/mood) and re-run ACT/CHECK. The
              better of the two attempts is returned.

Every stage is logged. The agent never raises on bad input or empty catalogs; it
returns an AgentResponse whose `status` says what happened.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src import guardrails
from src.logging_utils import RunLogger
from src.nlu import Intent, plan
from src.recommender import recommend_weighted
from src.retriever import KnowledgeRecord


@dataclass
class Recommendation:
    song: Dict
    score: float
    reasons: List[str]


@dataclass
class AgentResponse:
    query: str
    status: str                         # "ok" | "low_confidence" | "revised" | "rejected"
    recommendations: List[Recommendation] = field(default_factory=list)
    confidence: float = 0.0
    intent: Optional[Intent] = None
    warnings: List[str] = field(default_factory=list)
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)
    message: str = ""


class VibeFinderAgent:
    def __init__(self, songs: List[Dict], knowledge: List[KnowledgeRecord],
                 log_to_disk: bool = True):
        self.songs = songs
        self.knowledge = knowledge
        self.log_to_disk = log_to_disk

    def _act(self, prefs: Dict, weights: Dict, k: int):
        return recommend_weighted(prefs, self.songs, weights=weights, k=k)

    def handle(self, query: str, k: int = 5) -> AgentResponse:
        run_id = uuid.uuid4().hex[:8]
        log = RunLogger(run_id, to_disk=self.log_to_disk)
        log.log("input", f"Received query: {query!r}")

        # --- Guardrail: input validation -------------------------------------
        check = guardrails.validate_input(query)
        if not check.ok:
            log.log("guardrail", f"Rejected input: {check.reason}")
            return AgentResponse(query=query or "", status="rejected",
                                 message=check.reason, trace=log.trace_lines())

        if not self.songs:
            log.log("guardrail", "Song catalog is empty; nothing to recommend.")
            return AgentResponse(query=query, status="rejected",
                                 message="Song catalog is empty.", trace=log.trace_lines())

        # --- PLAN ------------------------------------------------------------
        intent = plan(query, self.knowledge)
        log.log("plan", f"Built intent prefs={intent.prefs} weights={intent.weights}",
                evidence=intent.evidence, resolved=intent.resolved)
        for w in intent.warnings:
            log.log("plan", f"Warning: {w}")

        # --- ACT -------------------------------------------------------------
        ranked = self._act(intent.prefs, intent.weights, k)
        top_score = ranked[0][1] if ranked else 0.0
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        log.log("act", f"Scored {len(self.songs)} songs; top={top_score:.2f} "
                       f"runner_up={runner_up:.2f}",
                top=ranked[0][0]["title"] if ranked else None)

        # --- CHECK -----------------------------------------------------------
        confidence = guardrails.compute_confidence(top_score, runner_up,
                                                   intent.weights, intent.resolved)
        verify = guardrails.verify_results(intent.prefs, ranked[0][0]) if ranked else \
            guardrails.VerifyResult(passed=False)
        log.log("check", f"confidence={confidence} self_check_passed={verify.passed}",
                checks=verify.checks)

        status = "ok"
        # Decision rule for revising: the plan is worth a second attempt if the
        # self-check failed, confidence is low, OR the user named a genre we could
        # not honor with the top pick (the "confidently wrong genre" failure the base
        # project flagged). We only revise when the intent was resolved at all.
        requested_genre = str(intent.prefs.get("genre", "") or "")
        genre_missed = bool(requested_genre) and ranked and \
            ranked[0][0]["genre"].lower() != requested_genre.lower()
        should_revise = intent.resolved and (
            not verify.passed or confidence < guardrails.LOW_CONFIDENCE or genre_missed
        )

        # --- REVISE (single retry) ------------------------------------------
        if should_revise:
            why = ("self-check failed" if not verify.passed else
                   "low confidence" if confidence < guardrails.LOW_CONFIDENCE else
                   f"could not honor requested genre '{requested_genre}'")
            log.log("revise", f"Revising ({why}); dropping genre constraint and retrying.")
            relaxed_prefs = dict(intent.prefs)
            relaxed_prefs["genre"] = ""            # drop the hard genre requirement
            relaxed_weights = dict(intent.weights)
            relaxed_weights["energy"] = relaxed_weights.get("energy", 2.0) + 1.0
            relaxed_weights["mood"] = relaxed_weights.get("mood", 2.0) + 0.5
            ranked2 = self._act(relaxed_prefs, relaxed_weights, k)
            top2 = ranked2[0][1] if ranked2 else 0.0
            run2 = ranked2[1][1] if len(ranked2) > 1 else 0.0
            conf2 = guardrails.compute_confidence(top2, run2, relaxed_weights, True)
            verify2 = guardrails.verify_results(relaxed_prefs, ranked2[0][0]) if ranked2 else verify
            log.log("revise", f"Retry confidence={conf2} self_check_passed={verify2.passed}")
            # Keep the revision only if it genuinely improved the self-check/confidence.
            if verify2.passed and conf2 >= confidence:
                ranked, confidence, verify = ranked2, conf2, verify2
                status = "revised"
                intent.prefs = relaxed_prefs
                intent.evidence.append(
                    f"Revised plan: could not honor '{requested_genre}' as the top pick, "
                    f"so dropped the genre constraint and boosted energy/mood."
                    if genre_missed else
                    "Revised plan: dropped genre constraint, boosted energy/mood."
                )

        if confidence < guardrails.LOW_CONFIDENCE:
            status = "low_confidence"

        recs = [Recommendation(song=s, score=sc, reasons=r) for (s, sc, r, _b) in ranked]
        message = {
            "ok": "Recommendations generated.",
            "revised": "Initial plan was weak; returned a revised recommendation.",
            "low_confidence": ("Low confidence: the catalog had no strong match for this "
                               "request. Treat these as loose suggestions."),
        }.get(status, "Recommendations generated.")

        log.log("output", f"status={status} confidence={confidence} "
                          f"returned={len(recs)} recommendations")

        return AgentResponse(
            query=query, status=status, recommendations=recs, confidence=confidence,
            intent=intent, warnings=intent.warnings, checks=verify.checks,
            trace=log.trace_lines(), message=message,
        )
