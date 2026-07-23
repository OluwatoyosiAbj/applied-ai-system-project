# 🤝 AI Interactions & Agent Reasoning Traces

This file serves two purposes:

1. **Agent reasoning traces** (stretch: *Agentic Workflow Enhancement, +2*) — the multi-step
   plan → act → check → revise reasoning the system emits at runtime, captured from real runs.
2. **AI-collaboration log** — how I worked with an AI coding assistant to build the system, including
   one helpful and one flawed suggestion (also summarized in `model_card.md`).

---

## Part 1 — Agent Reasoning Traces (multi-step decision chain)

The agent logs every stage of its decision chain to `logs/agent.log` (JSONL) and can print it with
`--trace`. This is genuine multi-step reasoning: the system plans, acts, evaluates its own output, and
decides whether to try again.

### Trace 1 — a run that revises itself

Command: `python -m src.main "jazz music for an intense workout" --trace`
(full output committed at [`assets/sample_revise_trace.txt`](assets/sample_revise_trace.txt))

```
[input] Received query: 'jazz music for an intense workout'
[plan]  Built intent prefs={'genre': 'jazz', 'mood': 'intense', 'energy': 0.9, 'likes_acoustic': False}
        weights={'genre': 3.0, 'mood': 2.0, 'energy': 3.5, 'acoustic': 1.5, 'danceability': 1.0}
[act]   Scored 20 songs; top=7.79 runner_up=6.93
[check] confidence=0.59 self_check_passed=True
[revise] Revising (could not honor requested genre 'jazz'); dropping genre constraint and retrying.
[revise] Retry confidence=0.6 self_check_passed=True
[output] status=revised confidence=0.6 returned=5 recommendations
```

**Reading the chain:** the planner retrieved the `workout` context *and* the `jazz` genre, so its first
plan asked for high-energy jazz. The act stage scored the catalog and the check stage noticed the #1
pick was pop, not the jazz the user named. That triggered a **decision** — revise — which dropped the
genre constraint, re-scored, confirmed the retry was at least as good, and kept it. The user is told
explicitly that jazz was dropped. This is the "act, then check its own work" loop from the rubric's
Agentic Workflow definition.

### Trace 2 — a run that refuses to fake confidence

Command: `python -m src.main "polka music for yodeling championships" --trace`

```
[input] Received query: 'polka music for yodeling championships'
[plan]  Built intent prefs={'genre': '', 'mood': '', 'energy': 0.5, 'likes_acoustic': False}
        weights={'genre': 3.0, 'mood': 2.0, 'energy': 2.0, 'acoustic': 1.5}
[plan]  Warning: No knowledge context matched this request. Falling back to neutral defaults; confidence will be low.
[act]   Scored 20 songs; top=2.78 runner_up=2.50
[check] confidence=0.27 self_check_passed=True
[output] status=low_confidence confidence=0.27 returned=5 recommendations
```

Here the decision chain reaches a *different* branch: retrieval returned nothing, so the plan is marked
unresolved (`resolved=False` is recorded in the JSONL log's event data), the confidence is capped low,
and no revision is attempted (there's nothing to relax).
The system returns suggestions but labels them LOW_CONFIDENCE rather than pretending.

---

## Part 2 — AI-Collaboration Log

I used an AI coding assistant to build this system. I directed the architecture and made every final
decision; the assistant accelerated implementation and, more usefully, challenged some of my design
choices. Below are the interactions that changed the code.

### Interaction 1 — Designing the RAG integration (helpful)

**My prompt:** *"I'm extending a content-based recommender so a user can type free text instead of a
profile dict. I want to add RAG but the rubric says the retrieval must actually change the output, not
just print alongside it. How should retrieval feed into scoring?"*

**AI suggestion:** Store each listening context as a record whose payload is the *target feature
values*, retrieve the best-matching context for the query, and inject those targets as the scoring
profile — so with retrieval off, the recommender has no numbers to score against at all.

**What I did:** Adopted it. This became `knowledge/use_cases.md` + `retriever.py` feeding
`nlu.plan()`. It's the reason the RAG feature is *integrated* — "late night coding" only becomes
`energy=0.35, mood=focused` because a document was retrieved.

### Interaction 2 — Confidence scoring (helpful — better than my instinct)

**My prompt:** *"For confidence I'll just normalize the top song's score to 0–1."*

**AI suggestion:** Pushed back — a high score in a near-tie is not confident. Combine **coverage**
(top_score / max_possible) with **margin** (gap to runner-up), and cap confidence low when the plan
was unresolved.

**What I did:** Adopted it in `guardrails.compute_confidence`. Verified with the harness: the
`unresolvable` and `garbage_input` cases now correctly land at 0.27 instead of looking confident. This
was a clearly better idea than mine.

### Interaction 3 — Self-check strictness (flawed — I overrode it)

**AI suggestion:** Make `verify_results` pass only if the top pick matches the intent on **every**
axis (genre AND mood AND energy AND acoustic).

**What went wrong:** I implemented it, then the test harness showed nearly every *good* recommendation
failing — e.g. the perfect lofi pick in Example A was marked FAIL for a 0.02 energy gap, and the
"revise" loop fired constantly and pointlessly. The all-axis rule was logically tidy but wrong for
sparse real data where no song is a perfect match.

**What I did:** Overrode it with a **majority rule** (`verify_results`), plus a separate, explicit
"user named a genre we couldn't honor" trigger for revision (`agent.py`). Lesson recorded in the model
card: an AI suggestion that *sounds* principled still has to be checked against actual output — the
same "plausible but false" trap I hit writing the base project's documentation.

### Interaction 4 — Boilerplate acceleration (routine)

The assistant wrote first drafts of the markdown-parsing in `retriever.py` and the argparse CLI in
`main.py`. I reviewed both; the parser needed a fix (it initially split records on the wrong header
level), which I caught by running `load_knowledge()` and checking the record count (21) against the
files.

---

**Summary:** AI was most valuable as a *design critic* (Interactions 2 and 3), not just a code writer.
The single most important habit was refusing to trust any AI suggestion — helpful or flawed — until I
had run it against the reliability harness and read the actual output.
