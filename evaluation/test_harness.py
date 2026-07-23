"""
Reliability test harness for VibeFinder Agent.

Runs the full agent against a fixed suite of labelled cases and prints a pass/fail
table plus aggregate statistics (pass rate, average confidence). Each case declares
what *should* happen - an expected status, an expected genre/mood for the top pick, or
simply that the agent must not crash. This is the reproducible evidence that the system
behaves, and it is what the README's reliability section is generated from.

Run:  python -m evaluation.test_harness
Exit code is non-zero if any case fails, so it can gate CI.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Callable, List, Optional

from src.agent import AgentResponse, VibeFinderAgent
from src.recommender import load_songs
from src.retriever import load_knowledge


@dataclass
class Case:
    name: str
    query: str
    criteria: str
    check: Callable[[AgentResponse], bool]
    expected: str


def top_genre_is(genre: str) -> Callable[[AgentResponse], bool]:
    return lambda r: bool(r.recommendations) and r.recommendations[0].song["genre"] == genre


def status_is(status: str) -> Callable[[AgentResponse], bool]:
    return lambda r: r.status == status


def confidence_at_least(x: float) -> Callable[[AgentResponse], bool]:
    return lambda r: r.confidence >= x


def confidence_below(x: float) -> Callable[[AgentResponse], bool]:
    return lambda r: r.confidence < x


def has_warning(substr: str) -> Callable[[AgentResponse], bool]:
    return lambda r: any(substr.lower() in w.lower() for w in r.warnings)


def all_of(*checks) -> Callable[[AgentResponse], bool]:
    return lambda r: all(c(r) for c in checks)


CASES: List[Case] = [
    Case("focus_lofi", "chill music for late night coding",
         "top pick is lofi and confidence >= 0.6",
         all_of(top_genre_is("lofi"), confidence_at_least(0.6)),
         "lofi / high confidence"),
    Case("gym_highenergy", "high energy songs for the gym",
         "top pick is pop and confidence >= 0.6",
         all_of(top_genre_is("pop"), confidence_at_least(0.6)),
         "pop / high confidence"),
    Case("sad_acoustic", "something sad and acoustic for a rainy day",
         "top pick is acoustic mood=sad",
         lambda r: bool(r.recommendations) and r.recommendations[0].song["mood"] == "sad",
         "acoustic sad track"),
    Case("sleep_ambient", "quiet ambient music for sleep",
         "top pick energy <= 0.35",
         lambda r: bool(r.recommendations) and r.recommendations[0].song["energy"] <= 0.35,
         "very low energy track"),
    Case("genre_revise", "jazz music for an intense workout",
         "agent revises because jazz cannot be honored",
         status_is("revised"),
         "status = revised"),
    Case("contradiction", "happy but very high energy sad music",
         "conflict warning is raised",
         has_warning("conflicting"),
         "conflict warning present"),
    Case("unresolvable", "polka music for yodeling championships",
         "low confidence + fallback warning",
         all_of(status_is("low_confidence"), confidence_below(0.35),
                has_warning("no knowledge context")),
         "low_confidence status"),
    Case("empty_input", "",
         "empty input is rejected, no crash",
         status_is("rejected"),
         "status = rejected"),
    Case("garbage_input", "!!!   ###  @@@",
         "meaningless input handled safely (rejected or low confidence)",
         lambda r: r.status in ("low_confidence", "rejected"),
         "safe handling"),
]


def run(agent: Optional[VibeFinderAgent] = None) -> int:
    if agent is None:
        songs = load_songs("data/songs.csv")
        knowledge = load_knowledge()
        agent = VibeFinderAgent(songs, knowledge, log_to_disk=False)

    print("=" * 78)
    print("VibeFinder Agent - Reliability Test Harness")
    print("=" * 78)
    header = f"{'CASE':<16}{'CRITERIA':<44}{'CONF':>6}  RESULT"
    print(header)
    print("-" * 78)

    passed = 0
    confidences = []
    failures = []
    for case in CASES:
        try:
            resp = agent.handle(case.query)
            ok = case.check(resp)
            confidences.append(resp.confidence)
        except Exception as exc:                     # a crash is an automatic fail
            resp = None
            ok = False
            failures.append(f"{case.name}: raised {type(exc).__name__}: {exc}")
        conf = f"{resp.confidence:.2f}" if resp else "  -  "
        status = "PASS" if ok else "FAIL"
        print(f"{case.name:<16}{case.criteria:<44}{conf:>6}  {status}")
        if ok:
            passed += 1
        elif resp is not None:
            failures.append(f"{case.name}: expected {case.expected}, "
                            f"got status={resp.status} conf={resp.confidence:.2f}")

    total = len(CASES)
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    print("-" * 78)
    print(f"SUMMARY: {passed}/{total} cases passed  |  average confidence {avg_conf:.2f}")
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
    print("=" * 78)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(run())
