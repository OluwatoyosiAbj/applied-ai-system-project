# Listening Context Knowledge Base

Each entry maps a real-world listening situation to the audio-feature targets that
research and streaming-industry playlists associate with it. The retriever matches a
user's free-text request against the `triggers` for each context and uses the
`targets` to build a scoring profile. This is the file that lets the agent translate
"something for late-night coding" into concrete numbers.

Feature scale: energy, valence, danceability, acousticness are all 0.0–1.0.

---

## context: deep_focus
triggers: study, studying, focus, focused, concentrate, concentration, coding, code, programming, work, working, reading, homework, deep work, late night coding
description: Low-distraction background music for sustained concentration. Steady, mellow, few lyrics, nothing that demands attention.
targets: genre=lofi, mood=focused, energy=0.35, valence=0.55, acousticness=0.6, likes_acoustic=true
weight_hint: energy and mood matter most; genre is a soft preference.

## context: workout
triggers: gym, workout, exercise, running, run, cardio, lifting, hype, pump, training, high energy, intense
description: High-drive, high-tempo music to sustain physical exertion. Loud, fast, danceable.
targets: genre=pop, mood=intense, energy=0.9, valence=0.7, danceability=0.8, likes_acoustic=false
weight_hint: energy is the dominant signal; danceability is a strong secondary.

## context: relax_unwind
triggers: relax, relaxing, unwind, chill, chilling, calm, calming, wind down, decompress, lounge, easy listening
description: Soft, warm, low-pressure music for downtime. Gentle energy, pleasant mood.
targets: genre=lofi, mood=chill, energy=0.4, valence=0.6, acousticness=0.65, likes_acoustic=true
weight_hint: mood and acousticness matter most.

## context: sleep_ambient
triggers: sleep, sleeping, bedtime, meditation, meditate, spa, ambient, peaceful, quiet, background, soothing
description: Barely-there, atmospheric music for sleep or meditation. Minimal energy, no sudden changes.
targets: genre=ambient, mood=peaceful, energy=0.25, valence=0.65, acousticness=0.9, likes_acoustic=true
weight_hint: energy must be very low; acousticness high.

## context: party
triggers: party, dance, dancing, celebration, friends, weekend, upbeat, fun, happy, festive
description: Bright, danceable, feel-good music for a social setting. High valence and danceability.
targets: genre=pop, mood=happy, energy=0.8, valence=0.85, danceability=0.85, likes_acoustic=false
weight_hint: valence and danceability matter most.

## context: melancholy
triggers: sad, heartbreak, breakup, crying, melancholy, melancholic, moody, emotional, rainy day, nostalgic
description: Slow, low-valence, emotionally heavy music for reflective or sad moods.
targets: genre=acoustic, mood=sad, energy=0.4, valence=0.3, acousticness=0.8, likes_acoustic=true
weight_hint: valence must be low; mood match matters most.

## context: driving
triggers: driving, drive, road trip, commute, car, highway, night drive, cruising
description: Mid-to-high energy, rhythmic music that holds attention on the road without being frantic.
targets: genre=synthwave, mood=moody, energy=0.75, valence=0.55, danceability=0.7, likes_acoustic=false
weight_hint: energy and danceability matter most.
