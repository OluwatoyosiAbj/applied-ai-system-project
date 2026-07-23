# 🧾 Model Card — VibeFinder Agent 2.0

A responsible-AI reflection on the natural-language music recommender built for the Applied AI System
final project. This document answers the required reflection prompts under clearly labelled headers.

---

## Model Name

**VibeFinder Agent 2.0** — an agentic, retrieval-augmented extension of the Module-3 "VibeFinder 1.0"
content-based recommender.

## Goal / Task

Given a free-text listening request (e.g. *"something sad and acoustic for a rainy day"*), predict the
songs from a 20-track catalog that best fit, and return them ranked, explained, self-audited, and
tagged with a confidence score.

## Data Used

- **Catalog:** `data/songs.csv`, 20 songs, each with `genre`, `mood`, and four 0–1 audio features
  (`energy`, `valence`, `danceability`, `acousticness`) plus `tempo_bpm`. Carried over from the base
  project. Genre distribution is fairly flat (largest genre = lofi at 3/20).
- **Knowledge base (RAG corpus):** `knowledge/use_cases.md` (8 listening contexts mapping trigger
  phrases → audio-feature targets) and `knowledge/genres.md` (14 genres with alias terms). This corpus
  is what the retriever searches; it is authored, not learned.
- **Limits:** tiny catalog, hand-written knowledge, English-only trigger phrases, no user history, no
  audio analysis. It is a simulation, not a production recommender.

## Algorithm Summary (plain language)

1. **Read the request** and reject it if it's empty or nonsense.
2. **Look it up (RAG).** Match the words against the knowledge base to find the closest listening
   context and genre. That match supplies target values — "late-night coding" becomes "low energy,
   focused, acoustic, lofi."
3. **Score every song** against those targets, giving points for matching genre, mood, closeness of
   energy, and acoustic preference (with weights the retrieved context can tune).
4. **Rank** them and **check the winner**: does it actually match what was asked? How confident are we?
5. **Revise once** if the winner fails the check or if we couldn't honor a genre the user named — and
   only keep the revision if it's genuinely better.
6. **Explain everything**: retrieved evidence, per-song reasons, a self-check table, and a confidence
   number.

---

## Limitations and Biases

1. **Catalog-composition bias (inherited).** Scoring still rewards exact genre matches, so a user
   whose favorite genre is well represented (lofi, 3 songs) gets a tighter genre bubble than a user in
   a thin genre. With 20 songs the effect is mild, but the mechanism that would create a filter bubble
   at scale is present.
2. **Knowledge-base bias.** The recommendations are only as good as the hand-written
   `knowledge/use_cases.md`. I decided that "deep focus" means low-energy lofi — that's a personal,
   culturally-specific judgment baked into the system. A user who codes to death metal is mis-served by
   design.
3. **English trigger-word matching.** Retrieval is literal token/phrase matching. "Music to help me
   concentrate" works ("concentrate" is a trigger) but a paraphrase with no shared words retrieves
   nothing and drops to low confidence. A real LLM would generalize; this system honestly refuses.
4. **Contradictions are flagged, not resolved.** For "happy but sad high-energy music" the system
   warns about the conflict but still returns *something*. It doesn't ask a clarifying question.
5. **Confidence is a heuristic, not a probability.** The 0–1 confidence is a transparent function of
   score coverage and margin. It is well-calibrated for the obvious good/bad cases (0.9+ vs 0.27) but
   should not be read as a statistical likelihood.

## Could This Be Misused, and How Would I Prevent It?

The system itself is low-risk (it recommends songs from a fixed list), but the *pattern* is not. The
same "retrieve a profile from a text description, then rank content against it" pipeline is exactly how
recommenders create filter bubbles and how targeting systems segment people.

- **Misuse: dressing up bias as objectivity.** Because output includes an authoritative-looking
  confidence score and "reasons," someone could present its judgments as neutral fact. *Prevention:*
  the model card and the CLI both state the knowledge base is authored and opinionated, and every score
  is fully traceable so a reviewer can see the human choices behind it.
- **Misuse: profiling from free text.** The planner infers preferences from a sentence. Pointed at
  users at scale, the same code could infer sensitive traits. *Prevention (if productionized):* keep
  the knowledge base to explicit taste dimensions, never infer protected attributes, log and expose all
  inferences (as this system already does), and let users edit the inferred profile.
- **Guardrails already in place:** input validation, a confidence floor that refuses to fake certainty,
  conflict warnings, and a full JSONL audit log of every decision.

## What Surprised Me While Testing Reliability

**A low top-score is a more honest distress signal than a wrong song title.** In the base project, the
adversarial cases returned plausible-looking songs with quietly terrible scores, and nothing flagged
them. Building the confidence function made me realize the *shape* of the score distribution carries
the reliability signal: a real match scores ~11 and clearly beats #2; a guess scores ~2.7 in a
four-way tie. Once I scored *that* difference instead of just the top song, the unresolvable and
garbage inputs started failing loudly (LOW_CONFIDENCE) instead of passing silently. The average
harness confidence of 0.61 is *supposed* to be dragged down by those cases — a higher number would
mean the system was overconfident on inputs it should doubt.

## Collaboration With AI — One Helpful, One Flawed Suggestion

I used an AI coding assistant throughout. Two concrete instances (full log in `ai_interactions.md`):

- **Helpful:** When I described the confidence score as "just use the top song's score," the assistant
  pushed back and suggested combining **coverage** (fraction of max score) with **margin** (gap to the
  runner-up), because a high score in a tie is not actually confident. I adopted this directly — it's
  why the `unresolvable` and `garbage_input` cases now correctly report low confidence. This was a
  genuinely better idea than my first instinct.

- **Flawed:** The assistant initially proposed making the self-check `verify_results` **pass only if
  every axis matched** (genre AND mood AND energy AND acoustic). I accepted it at first, then testing
  showed it made almost every real recommendation "fail," because no single song matches perfectly on
  all four axes — the good lofi pick was being rejected for a 0.02 energy gap. I overrode it with a
  **majority rule** plus a targeted genre-mismatch trigger. Lesson: the AI's rule was *logically* clean
  but wrong for the messy data; I had to verify it against actual output rather than trust that it
  "sounded right." (This mirrors a false claim I'd previously let through in the base project's docs —
  AI-plausible is not the same as true.)

## Evaluation Process

- **Automated reliability harness** (`evaluation/test_harness.py`): 9 labelled end-to-end cases →
  **9/9 pass**, average confidence 0.61. Covers each agent behavior (normal, revise, conflict,
  low-confidence) and each guardrail (empty, garbage input).
- **Unit tests** (`tests/`): 21 pytest tests → **21 pass**, covering retrieval, planning, guardrails,
  and the full agent, including the empty-catalog and empty-input edge cases.
- **Manual comparison** against musical intuition for the five demo profiles; documented in the README
  sample interactions.

## Ideas for Improvement

1. **Embedding-based retrieval** so paraphrases ("help me zone in") match without sharing trigger
   words — the main weakness today.
2. **Clarifying questions** on detected contradictions instead of a one-shot warning.
3. **User-editable inferred profile**: show the planned profile and let the user correct it before
   scoring, closing the loop on the knowledge-base bias.
4. **Diversity penalty** (started in the base project's future work) so the top-k isn't three songs by
   the same artist.

---

**Model Card Version:** 2.0 · **Status:** complete & evaluated · **Base project:** VibeFinder 1.0 (Module 3)
