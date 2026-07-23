"""Unit tests for the agentic pipeline, planner, and guardrails."""

from src.agent import VibeFinderAgent
from src.guardrails import (
    compute_confidence,
    validate_input,
    verify_results,
)
from src.nlu import detect_conflicts, plan
from src.recommender import load_songs
from src.retriever import load_knowledge


def make_agent():
    songs = load_songs("data/songs.csv")
    knowledge = load_knowledge()
    return VibeFinderAgent(songs, knowledge, log_to_disk=False)


# --- planner ---------------------------------------------------------------

def test_plan_uses_retrieved_context():
    intent = plan("chill music for late night coding", load_knowledge())
    assert intent.resolved
    assert intent.prefs["genre"] == "lofi"
    assert intent.prefs["energy"] <= 0.4


def test_explicit_energy_overrides_context():
    intent = plan("high energy songs for the gym", load_knowledge())
    # 'high energy' cue should push the target up regardless of context default.
    assert intent.prefs["energy"] >= 0.8


def test_unresolved_query_flagged():
    intent = plan("polka yodeling championship", load_knowledge())
    assert intent.resolved is False


def test_conflict_detection():
    warnings = detect_conflicts("happy but very high energy sad music")
    assert any("conflict" in w.lower() for w in warnings)


# --- guardrails ------------------------------------------------------------

def test_validate_input_rejects_empty():
    assert validate_input("").ok is False
    assert validate_input("   ").ok is False
    assert validate_input(None).ok is False


def test_validate_input_accepts_normal():
    assert validate_input("chill music").ok is True


def test_confidence_low_when_unresolved():
    conf = compute_confidence(top_score=9.0, runner_up_score=1.0,
                              weights={}, resolved=False)
    assert conf <= 0.3


def test_verify_flags_genre_mismatch():
    prefs = {"genre": "jazz", "mood": "intense", "energy": 0.9, "likes_acoustic": False}
    top = {"genre": "pop", "mood": "intense", "energy": 0.92, "acousticness": 0.05}
    result = verify_results(prefs, top)
    genre_check = [c for c in result.checks if c[0] == "genre"][0]
    assert genre_check[1] is False


# --- end-to-end agent ------------------------------------------------------

def test_agent_normal_flow():
    resp = make_agent().handle("chill music for late night coding")
    assert resp.status == "ok"
    assert resp.recommendations[0].song["genre"] == "lofi"
    assert resp.confidence >= 0.6


def test_agent_revises_on_unhonored_genre():
    resp = make_agent().handle("jazz music for an intense workout")
    assert resp.status == "revised"


def test_agent_low_confidence_on_unknown():
    resp = make_agent().handle("polka music for yodeling championships")
    assert resp.status == "low_confidence"
    assert resp.confidence < 0.35


def test_agent_rejects_empty_without_crashing():
    resp = make_agent().handle("")
    assert resp.status == "rejected"
    assert resp.recommendations == []


def test_agent_handles_empty_catalog():
    agent = VibeFinderAgent(songs=[], knowledge=load_knowledge(), log_to_disk=False)
    resp = agent.handle("chill music")
    assert resp.status == "rejected"
