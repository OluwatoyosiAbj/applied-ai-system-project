import csv
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

@dataclass
class Song:
    """Represents a song and its attributes."""
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float

@dataclass
class UserProfile:
    """Represents a user's taste preferences."""
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    likes_acoustic: bool

class Recommender:
    """OOP implementation of the recommendation logic."""

    def __init__(self, songs: List[Song]):
        self.songs = songs

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        """Return top k songs for user, sorted by compatibility score (highest first)."""
        scored_songs = []
        for song in self.songs:
            score = self._score_song(user, song)
            scored_songs.append((song, score))

        # Sort by score descending (highest first)
        scored_songs.sort(key=lambda x: x[1], reverse=True)
        return [song for song, score in scored_songs[:k]]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        """Explain why a song matches the user's preferences."""
        reasons = []

        if song.genre == user.favorite_genre:
            reasons.append(f"✓ Matches your favorite genre ({user.favorite_genre})")

        if song.mood == user.favorite_mood:
            reasons.append(f"✓ Matches your favorite mood ({user.favorite_mood})")

        energy_diff = abs(song.energy - user.target_energy)
        if energy_diff < 0.2:
            reasons.append(f"✓ Energy level ({song.energy:.1f}) matches your preference ({user.target_energy:.1f})")

        if user.likes_acoustic and song.acousticness > 0.6:
            reasons.append(f"✓ Has the acoustic vibe you love ({song.acousticness:.1f} acousticness)")
        elif not user.likes_acoustic and song.acousticness < 0.4:
            reasons.append(f"✓ Produced sound matches your preference (low acousticness: {song.acousticness:.1f})")

        if not reasons:
            reasons.append(f"This track might surprise you with its unique blend")

        return " | ".join(reasons)

    def _score_song(self, user: UserProfile, song: Song) -> float:
        """Calculate compatibility score for a song against user preferences."""
        score = 0.0

        # Genre match: +3.0 points
        if song.genre == user.favorite_genre:
            score += 3.0

        # Mood match: +2.0 points
        if song.mood == user.favorite_mood:
            score += 2.0

        # Energy similarity: points based on how close to target
        energy_diff = abs(song.energy - user.target_energy)
        if energy_diff < 0.1:
            score += 2.0
        elif energy_diff < 0.2:
            score += 1.5
        elif energy_diff < 0.3:
            score += 0.5

        # Acousticness preference: +1.5 points
        if user.likes_acoustic and song.acousticness > 0.6:
            score += 1.5
        elif not user.likes_acoustic and song.acousticness < 0.4:
            score += 1.5

        return score


def load_songs(csv_path: str) -> List[Dict]:
    """Load songs from a CSV file and return as list of dictionaries."""
    songs = []
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert numeric fields
                song_dict = {
                    'id': int(row['id']),
                    'title': row['title'],
                    'artist': row['artist'],
                    'genre': row['genre'],
                    'mood': row['mood'],
                    'energy': float(row['energy']),
                    'tempo_bpm': float(row['tempo_bpm']),
                    'valence': float(row['valence']),
                    'danceability': float(row['danceability']),
                    'acousticness': float(row['acousticness']),
                }
                songs.append(song_dict)
        print(f"Loaded {len(songs)} songs from {csv_path}")
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
    except Exception as e:
        print(f"Error loading songs: {e}")
    return songs


def score_song(user_prefs: Dict, song: Dict) -> Tuple[float, List[str]]:
    """
    Score a single song against user preferences.
    Returns: (score, list_of_reasons)
    """
    score = 0.0
    reasons = []

    # Genre match: +3.0 points
    if song['genre'].lower() == user_prefs.get('genre', '').lower():
        score += 3.0
        reasons.append(f"Genre match: {song['genre']}")

    # Mood match: +2.0 points
    if song['mood'].lower() == user_prefs.get('mood', '').lower():
        score += 2.0
        reasons.append(f"Mood match: {song['mood']}")

    # Energy similarity: points based on how close to target
    target_energy = user_prefs.get('energy', 0.5)
    energy_diff = abs(song['energy'] - target_energy)
    if energy_diff < 0.1:
        score += 2.0
        reasons.append(f"Perfect energy match ({song['energy']:.1f})")
    elif energy_diff < 0.2:
        score += 1.5
        reasons.append(f"Close energy match ({song['energy']:.1f})")
    elif energy_diff < 0.3:
        score += 0.5
        reasons.append(f"Some energy alignment ({song['energy']:.1f})")

    # Acousticness preference: +1.5 points
    likes_acoustic = user_prefs.get('likes_acoustic', False)
    if likes_acoustic and song['acousticness'] > 0.6:
        score += 1.5
        reasons.append("Acoustic sound you'll love")
    elif not likes_acoustic and song['acousticness'] < 0.4:
        score += 1.5
        reasons.append("Produced sound you prefer")

    # Danceability bonus for energetic moods
    if user_prefs.get('mood', '').lower() in ['happy', 'energetic', 'intense']:
        if song['danceability'] > 0.7:
            score += 0.5
            reasons.append(f"High danceability ({song['danceability']:.1f})")

    if not reasons:
        reasons.append("Unique track to explore")

    return (score, reasons)


def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, str]]:
    """
    Score all songs, rank by score, and return top k with explanations.
    Returns: list of (song_dict, score, explanation_string)
    """
    scored_songs = []

    for song in songs:
        score, reasons = score_song(user_prefs, song)
        explanation = " | ".join(reasons)
        scored_songs.append((song, score, explanation))

    # Sort by score descending (highest first)
    scored_songs.sort(key=lambda x: x[1], reverse=True)

    # Return top k
    return scored_songs[:k]


# ---------------------------------------------------------------------------
# Weighted scoring used by the agentic pipeline.
#
# The plain score_song() above keeps the original Module-3 weights so the
# original behavior is preserved and testable. score_song_weighted() lets the
# RAG planner inject per-feature weights so a retrieved listening context can
# emphasise (say) energy over genre. This is what makes retrieval change the
# ranking rather than just annotate it.
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS = {"genre": 3.0, "mood": 2.0, "energy": 2.0, "acoustic": 1.5}


def score_song_weighted(user_prefs: Dict, song: Dict,
                        weights: Dict = None) -> Tuple[float, List[str], Dict]:
    """
    Score a song with caller-supplied feature weights.

    Returns (score, reasons, breakdown) where breakdown maps each feature to the
    points it contributed. The breakdown is used for confidence scoring and for the
    self-check stage of the agent.
    """
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)

    score = 0.0
    reasons: List[str] = []
    breakdown: Dict[str, float] = {}

    # Genre match
    if user_prefs.get("genre") and song["genre"].lower() == str(user_prefs["genre"]).lower():
        pts = w["genre"]
        score += pts
        breakdown["genre"] = pts
        reasons.append(f"Genre match: {song['genre']} (+{pts:.1f})")

    # Mood match
    if user_prefs.get("mood") and song["mood"].lower() == str(user_prefs["mood"]).lower():
        pts = w["mood"]
        score += pts
        breakdown["mood"] = pts
        reasons.append(f"Mood match: {song['mood']} (+{pts:.1f})")

    # Energy similarity (continuous): closer to target => larger fraction of the weight.
    target_energy = float(user_prefs.get("energy", 0.5))
    energy_diff = abs(song["energy"] - target_energy)
    energy_factor = max(0.0, 1.0 - energy_diff / 0.5)   # 1.0 at exact match, 0 at >=0.5 away
    if energy_factor > 0:
        pts = round(w["energy"] * energy_factor, 2)
        if pts > 0:
            score += pts
            breakdown["energy"] = pts
            reasons.append(f"Energy {song['energy']:.2f} vs target {target_energy:.2f} (+{pts:.1f})")

    # Acousticness preference
    likes_acoustic = bool(user_prefs.get("likes_acoustic", False))
    if likes_acoustic and song["acousticness"] > 0.6:
        pts = w["acoustic"]
        score += pts
        breakdown["acoustic"] = pts
        reasons.append(f"Acoustic sound (+{pts:.1f})")
    elif not likes_acoustic and song["acousticness"] < 0.4:
        pts = w["acoustic"]
        score += pts
        breakdown["acoustic"] = pts
        reasons.append(f"Produced sound (+{pts:.1f})")

    # Optional danceability / valence weights, only if the context asked for them.
    if w.get("danceability") and song.get("danceability", 0) > 0.7:
        pts = w["danceability"]
        score += pts
        breakdown["danceability"] = pts
        reasons.append(f"High danceability (+{pts:.1f})")
    if w.get("valence"):
        target_val = 0.5
        val_factor = max(0.0, 1.0 - abs(song.get("valence", 0.5) - target_val) / 0.5)
        # valence is only rewarded when a context explicitly weights it; the target
        # is taken from the context's own valence target if present.
        if "valence_target" in user_prefs:
            val_factor = max(0.0, 1.0 - abs(song.get("valence", 0.5)
                                            - float(user_prefs["valence_target"])) / 0.5)
        pts = round(w["valence"] * val_factor, 2)
        if pts > 0:
            score += pts
            breakdown["valence"] = pts
            reasons.append(f"Valence fit (+{pts:.1f})")

    if not reasons:
        reasons.append("No strong match; included as filler")

    return round(score, 2), reasons, breakdown


def max_possible_score(weights: Dict = None) -> float:
    """Upper bound on score for a perfect song, used to normalize confidence."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    total = w["genre"] + w["mood"] + w["energy"] + w["acoustic"]
    total += w.get("danceability", 0.0) + w.get("valence", 0.0)
    return total


def recommend_weighted(user_prefs: Dict, songs: List[Dict], weights: Dict = None,
                       k: int = 5) -> List[Tuple[Dict, float, List[str], Dict]]:
    """Score all songs with weights and return top k as (song, score, reasons, breakdown)."""
    scored = []
    for song in songs:
        score, reasons, breakdown = score_song_weighted(user_prefs, song, weights)
        scored.append((song, score, reasons, breakdown))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]
