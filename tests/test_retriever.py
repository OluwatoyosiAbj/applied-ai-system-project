"""Unit tests for the RAG retrieval layer."""

from src.retriever import load_knowledge, retrieve, best_context, best_genre


def _kb():
    return load_knowledge()


def test_knowledge_loads_contexts_and_genres():
    records = _kb()
    kinds = {r.kind for r in records}
    assert "context" in kinds and "genre" in kinds
    # Every context must carry parsed numeric targets.
    contexts = [r for r in records if r.kind == "context"]
    assert contexts, "no context records parsed"
    assert all("energy" in r.targets for r in contexts)


def test_retrieve_matches_focus_query():
    results = retrieve("music for late night coding", _kb())
    ctx = best_context(results)
    assert ctx is not None
    assert ctx.record.name == "deep_focus"
    assert "coding" in ctx.matched_terms


def test_retrieve_matches_workout_query():
    results = retrieve("gym workout playlist", _kb())
    ctx = best_context(results)
    assert ctx is not None and ctx.record.name == "workout"


def test_genre_alias_resolves():
    results = retrieve("edm dance music", _kb())
    gen = best_genre(results)
    assert gen is not None and gen.record.name == "electronic"


def test_unrelated_query_returns_nothing():
    # A query with no trigger overlap must retrieve nothing so the agent can refuse.
    assert retrieve("polka yodeling championship", _kb()) == []


def test_targets_are_typed():
    records = _kb()
    deep = next(r for r in records if r.name == "deep_focus")
    assert isinstance(deep.targets["energy"], float)
    assert isinstance(deep.targets["likes_acoustic"], bool)
