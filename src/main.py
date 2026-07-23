"""
CLI entry point for VibeFinder Agent.

Usage:
    python -m src.main "chill music for late night coding"
    python -m src.main "high energy gym playlist" --k 3 --trace
    python -m src.main --demo          # run a fixed set of showcase queries

With no query it prints usage and runs the demo so the system is never a blank screen.
"""

from __future__ import annotations

import argparse
import sys

from src.agent import AgentResponse, VibeFinderAgent
from src.recommender import load_songs
from src.retriever import load_knowledge

DEMO_QUERIES = [
    "chill music for late night coding",
    "high energy songs for the gym",
    "something sad and acoustic for a rainy day",
    "I want happy but very high energy sad music",   # deliberately contradictory
    "polka music for yodeling championships",         # out-of-catalog / unresolvable
]


def render(resp: AgentResponse, show_trace: bool = False) -> None:
    bar = "-" * 72
    print(bar)
    print(f'QUERY: "{resp.query}"')
    print(f"STATUS: {resp.status.upper()}   CONFIDENCE: {resp.confidence:.2f}")
    print(f"NOTE: {resp.message}")

    if resp.intent and resp.intent.evidence:
        print("\nWHY (retrieved evidence -> plan):")
        for e in resp.intent.evidence:
            print(f"  * {e}")
        print(f"  -> profile: {resp.intent.prefs}")

    if resp.warnings:
        print("\nGUARDRAIL WARNINGS:")
        for w in resp.warnings:
            print(f"  ! {w}")

    if resp.recommendations:
        print("\nTOP RECOMMENDATIONS:")
        for i, rec in enumerate(resp.recommendations, 1):
            s = rec.song
            print(f"  {i}. {s['title']:<26} by {s['artist']:<18} "
                  f"[{s['genre']}/{s['mood']}]  score {rec.score:.2f}")
            print(f"       because: {' | '.join(rec.reasons)}")
    else:
        print("\n(no recommendations returned)")

    if resp.checks:
        print("\nSELF-CHECK (top result vs intent):")
        for name, ok, detail in resp.checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    if show_trace:
        print("\nAGENT TRACE:")
        for line in resp.trace:
            print(f"  {line}")
    print(bar)
    print()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="VibeFinder Agent - natural-language music concierge")
    parser.add_argument("query", nargs="*", help="free-text request, e.g. 'chill music for studying'")
    parser.add_argument("--k", type=int, default=5, help="number of recommendations")
    parser.add_argument("--trace", action="store_true", help="print the agent's stage-by-stage trace")
    parser.add_argument("--demo", action="store_true", help="run the built-in showcase queries")
    parser.add_argument("--songs", default="data/songs.csv", help="path to the song catalog CSV")
    args = parser.parse_args(argv)

    songs = load_songs(args.songs)
    knowledge = load_knowledge()
    agent = VibeFinderAgent(songs, knowledge)

    print("=" * 72)
    print("VibeFinder Agent - natural-language music recommender (RAG + agentic loop)")
    print(f"Catalog: {len(songs)} songs | Knowledge records: {len(knowledge)}")
    print("=" * 72)
    print()

    query = " ".join(args.query).strip()
    if args.demo or not query:
        if not query:
            print("No query given; running built-in demo. "
                  'Try: python -m src.main "chill music for studying"\n')
        for q in DEMO_QUERIES:
            render(agent.handle(q, k=args.k), show_trace=args.trace)
        return 0

    render(agent.handle(query, k=args.k), show_trace=args.trace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
