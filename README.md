# 🎧 VibeFinder Agent — A Natural-Language Music Concierge

> An applied AI system that turns a plain-English request like *"chill music for late-night coding"*
> into an explained, ranked set of song recommendations — using **retrieval-augmented planning**, an
> **agentic plan → act → self-check → revise loop**, and **guardrails with confidence scoring**.

---

## 0. Base Project (Modules 1–3)

This project extends my **Module 3 project, the "Music Recommender Simulation" (VibeFinder 1.0)**.

> The original was a content-based recommender: it took a *structured* user profile (a dictionary of
> `favorite_genre`, `favorite_mood`, `target_energy`, `likes_acoustic`) and scored a 20-song CSV
> catalog with fixed weights (+3 genre, +2 mood, energy similarity, +1.5 acoustic), returning a ranked
> top-5 with plain-language reasons. Its evaluation surfaced one clear failure: when a user's
> preferences were contradictory or absent from the catalog, it still returned a confident-looking
> list with no signal that anything was wrong.

**What this project adds.** The base recommender assumed you could already express your taste as a
tidy dictionary. VibeFinder Agent removes that assumption and fixes the "confidently wrong" failure:
you type free text, a **RAG layer** retrieves listening-context knowledge to *build* the profile for
you, an **agent** plans/acts/checks/revises, and **guardrails** attach a confidence score and refuse
to fake certainty when the catalog has no good answer. The original scoring code is still in
[`src/recommender.py`](src/recommender.py) — it is now the "act" tool the agent calls, not the whole
system.

---

## 1. Title and Summary

**VibeFinder Agent** is a command-line music concierge. Its job: **predict which songs from a catalog
best fit a natural-language mood/activity request, and explain and self-audit every recommendation.**

Why it matters: real recommenders (Spotify, TikTok) are opaque — you can't see *why* you got a song,
and you can't tell when the system is guessing. VibeFinder Agent is a small, fully transparent model
of the same pipeline: every recommendation shows the retrieved evidence that shaped it, a confidence
score, and a self-check of whether the top pick actually matches what you asked for.

---

## 2. Architecture Overview

The required AI feature is an **Agentic Workflow with Retrieval-Augmented Generation (RAG)**. Data
flows in one direction: **input → guardrail → plan (RAG) → act → check → (revise) → explained output**,
with every stage logged.

The Mermaid source is at [`diagrams/architecture.mmd`](diagrams/architecture.mmd). Summary of the
components:

| Stage | Module | What it does |
|-------|--------|--------------|
| **Input guardrail** | `guardrails.validate_input` | Rejects empty / overlong / non-text queries before any work. |
| **PLAN (RAG)** | `retriever.py` + `nlu.py` | Retrieves the best-matching listening-context and genre records from the `knowledge/` corpus and turns them into a structured profile + per-feature weights. Detects contradictory requests. |
| **ACT** | `recommender.score_song_weighted` | Scores all 20 songs with the RAG-derived weights and ranks them. |
| **CHECK** | `guardrails.compute_confidence` + `verify_results` | Computes a 0–1 confidence (coverage + margin) and self-verifies the #1 pick against the intent. |
| **REVISE** | `agent.py` | If the check fails, confidence is low, or a requested genre couldn't be honored, it relaxes the plan once and keeps the retry only if it's genuinely better. |
| **Logging** | `logging_utils.py` | Writes a JSONL trace of every stage to `logs/agent.log`. |

**Why RAG is *integrated*, not bolted on:** the retrieved knowledge record's `targets` (e.g.
`deep_focus → energy=0.35, mood=focused, acoustic=true`) *become* the scoring profile. Without
retrieval the system literally cannot turn "late-night coding" into numbers — retrieval changes the
ranking, it doesn't just annotate it.

---

## 3. Setup Instructions

**Requirements:** Python 3.8+ and the standard library. `pytest` is the only optional dependency (for
the test suite). No API keys, no network access — the system is fully offline and deterministic.

```bash
# 1. clone
git clone https://github.com/OluwatoyosiAbj/applied-ai-system-project.git
cd applied-ai-system-project

# 2. (optional) create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. install the optional test dependency
pip install -r requirements.txt

# 4. run it
python -m src.main "chill music for late night coding"

# other entry points
python -m src.main --demo                 # run the 5 showcase queries
python -m src.main "gym playlist" --trace  # show the stage-by-stage agent trace
python -m evaluation.test_harness         # reliability report (pass/fail + confidence)
python -m pytest -q                       # 21 unit tests
```

---

## 4. Sample Interactions (reproducible)

Full captured runs live in [`assets/sample_run.txt`](assets/sample_run.txt),
[`assets/sample_revise_trace.txt`](assets/sample_revise_trace.txt), and
[`assets/reliability_report.txt`](assets/reliability_report.txt). Three representative cases:

### Example A — normal RAG flow (`chill music for late night coding`)

```
QUERY: "chill music for late night coding"
STATUS: OK   CONFIDENCE: 0.75
NOTE: Recommendations generated.

WHY (retrieved evidence -> plan):
  * Retrieved context 'deep_focus' (score 9.0, matched: coding, late, late night coding, night) from use_cases.md
  * Explicit mood word in query -> mood 'chill'
  -> profile: {'genre': 'lofi', 'mood': 'chill', 'energy': 0.35, 'likes_acoustic': True}

TOP RECOMMENDATIONS:
  1. Library Rain               by Paper Lanterns     [lofi/chill]  score 11.00
       because: Genre match: lofi (+3.0) | Mood match: chill (+3.0) | Energy 0.35 vs target 0.35 (+3.5) | Acoustic sound (+1.5)
  2. Midnight Coding            by LoRoom             [lofi/chill]  score 10.51
       because: Genre match: lofi (+3.0) | Mood match: chill (+3.0) | Energy 0.42 vs target 0.35 (+3.0) | Acoustic sound (+1.5)
  3. Focus Flow                 by LoRoom             [lofi/focused]  score 7.65
       because: Genre match: lofi (+3.0) | Energy 0.40 vs target 0.35 (+3.1) | Acoustic sound (+1.5)

SELF-CHECK (top result vs intent):
  [PASS] genre: wanted lofi, got lofi
  [PASS] mood: wanted chill, got chill
  [PASS] energy: target 0.35, got 0.35 (gap 0.00)
  [PASS] acoustic: likes_acoustic=True, acousticness=0.86
```

The phrase "late night coding" is not in the catalog anywhere — RAG retrieved the `deep_focus`
context and used its targets to build the `lofi / chill / energy 0.35 / acoustic` profile.

### Example B — the agent *revises itself* (`jazz music for an intense workout`)

```
QUERY: "jazz music for an intense workout"
STATUS: REVISED   CONFIDENCE: 0.60
NOTE: Initial plan was weak; returned a revised recommendation.

WHY (retrieved evidence -> plan):
  * Retrieved context 'workout' (score 8.0, matched: intense, workout) from use_cases.md
  * Retrieved genre 'jazz' (score 4.0, matched: jazz)
  * Explicit energy cue in query -> target energy 0.9
  * Explicit mood word in query -> mood 'intense'
  * Revised plan: could not honor 'jazz' as the top pick, so dropped the genre constraint and boosted energy/mood.
  -> profile: {'genre': '', 'mood': 'intense', 'energy': 0.9, 'likes_acoustic': False}

TOP RECOMMENDATIONS:
  1. Gym Hero                   by Max Pulse          [pop/intense]  score 9.23
       because: Mood match: intense (+2.5) | Energy 0.93 vs target 0.90 (+4.2) | Produced sound (+1.5) | High danceability (+1.0)
  2. Storm Runner               by Voltline           [rock/intense]  score 8.41
       because: Mood match: intense (+2.5) | Energy 0.91 vs target 0.90 (+4.4) | Produced sound (+1.5)
```

There are no high-energy jazz songs in the catalog, so the agent's first plan (`genre=jazz`) produced
a top pick that failed the genre self-check. Instead of returning it silently, the agent **relaxed the
plan, re-ran, and told the user it dropped the jazz constraint.**

### Example C — guardrail refuses to fake certainty (`polka music for yodeling championships`)

```
QUERY: "polka music for yodeling championships"
STATUS: LOW_CONFIDENCE   CONFIDENCE: 0.27
NOTE: Low confidence: the catalog had no strong match for this request. Treat these as loose suggestions.

GUARDRAIL WARNINGS:
  ! No knowledge context matched this request. Falling back to neutral defaults; confidence will be low.

TOP RECOMMENDATIONS:
  1. Dark Forest                by Gothic Tales       [dark wave/melancholic]  score 2.78
       because: Energy 0.68 vs target 0.50 (+1.3) | Produced sound (+1.5)
```

This is the exact failure the base project had — and the fix. The top score (2.78) is a fraction of a
good match (11.0 in Example A), so the agent flags **LOW_CONFIDENCE** instead of presenting the list as
a confident answer.

---

## 5. Design Decisions & Trade-offs

- **Offline & deterministic instead of an LLM API.** The system uses a transparent, rule-based
  retriever and planner rather than calling a hosted LLM. Trade-off: it can't handle truly novel
  phrasing an LLM would generalize to. Benefit: it is 100% reproducible for grading (no keys, no
  network, identical output every run) and every decision is auditable — which is the whole point of a
  responsible-AI portfolio piece.
- **RAG over a markdown knowledge base.** Listening contexts live in editable `knowledge/*.md` files,
  not hard-coded constants. Adding a new context (e.g. "cooking dinner") is a documentation edit, not a
  code change. Trade-off: markdown parsing is more brittle than a database.
- **Confidence = coverage + margin.** Confidence blends how much of the max possible score the top
  song earned with how clearly it beat the runner-up. A tie (many songs at the same score) is treated
  as *low* confidence even if the score is high — because the ranking is then arbitrary.
- **Revise only if it improves.** The agent keeps a revised answer only when the retry passes the
  self-check *and* confidence doesn't drop. This prevents the "revise" step from making things worse.
- **Soft self-checks (majority rule).** A single song rarely satisfies every axis, so the self-check
  passes on a majority. The explicit genre-mismatch rule is layered on top so the most common
  "wrong genre" case still triggers a revision.

---

## 6. Testing Summary

Two layers of testing, both reproducible from the command line.

**Reliability harness** (`python -m evaluation.test_harness`) — runs 9 labelled cases end-to-end:

```
CASE            CRITERIA                                      CONF  RESULT
------------------------------------------------------------------------------
focus_lofi      top pick is lofi and confidence >= 0.6        0.75  PASS
gym_highenergy  top pick is pop and confidence >= 0.6         0.84  PASS
sad_acoustic    top pick is acoustic mood=sad                 0.95  PASS
sleep_ambient   top pick energy <= 0.35                       1.00  PASS
genre_revise    agent revises because jazz cannot be honored  0.60  PASS
contradiction   conflict warning is raised                    0.78  PASS
unresolvable    low confidence + fallback warning             0.27  PASS
empty_input     empty input is rejected, no crash             0.00  PASS
garbage_input   meaningless input handled safely              0.27  PASS
------------------------------------------------------------------------------
SUMMARY: 9/9 cases passed  |  average confidence 0.61
```

**Unit tests** (`python -m pytest -q`) — 21 tests across retriever, planner, guardrails, and the
end-to-end agent:

```
.....................                                                    [100%]
21 passed in 0.03s
```

**What I learned from testing.** The clean cases were easy; the value was in the adversarial ones. The
`contradiction` and `unresolvable` cases are the ones that broke the *original* project, and they
drove the two features I'm proudest of: the conflict warning and the confidence floor. The average
confidence of 0.61 is deliberately dragged down by the two edge cases that *should* score low — a
system that reported high confidence on those would be failing, not passing.

Human-readable evaluation of the required behaviors:

| Test Input | Evaluation Criteria | Result |
|---|---|---|
| `chill music for late night coding` | RAG builds a lofi/low-energy profile; top pick is lofi | Pass |
| `jazz music for an intense workout` | Agent detects it can't honor "jazz" and revises | Pass |
| `happy but very high energy sad music` | Contradiction is flagged to the user | Pass |
| `polka music for yodeling championships` | No hallucinated confidence; status = LOW_CONFIDENCE | Pass |
| `""` (empty) | Rejected gracefully, no crash | Pass |

---

## 7. Reflection

The graded responsible-AI reflection — how I collaborated with AI, one helpful and one flawed AI
suggestion, biases, misuse, and limitations — is in **[`model_card.md`](model_card.md)**.

Multi-step agent reasoning traces (the stretch "Agentic Workflow Enhancement") are in
**[`ai_interactions.md`](ai_interactions.md)**, with the full captured trace in
[`assets/sample_revise_trace.txt`](assets/sample_revise_trace.txt).

---

## Project Structure

```
applied-ai-system-project/
├── README.md                     # this file
├── model_card.md                 # responsible-AI reflection (graded)
├── ai_interactions.md            # agent reasoning traces + AI-collaboration log
├── requirements.txt
├── data/songs.csv                # 20-song catalog (from base project)
├── knowledge/                    # RAG corpus
│   ├── use_cases.md              #   listening context -> audio-feature targets
│   └── genres.md                 #   genre aliases
├── src/
│   ├── retriever.py              # RAG retrieval
│   ├── nlu.py                    # PLAN: query -> structured intent
│   ├── recommender.py           # ACT: weighted scoring (extends base project)
│   ├── guardrails.py             # CHECK: validation, confidence, self-verify
│   ├── agent.py                  # orchestration: plan->act->check->revise
│   ├── logging_utils.py          # JSONL tracing
│   └── main.py                   # CLI
├── evaluation/test_harness.py    # reliability report
├── tests/                        # 21 pytest unit tests
├── diagrams/architecture.mmd     # Mermaid system diagram (source)
└── assets/                       # captured execution evidence (.txt)
```
