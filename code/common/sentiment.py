"""VADER sentiment with a small tennis-slang lexicon, used by code/nlp/05_sentiment.py.

This module is shipped to every Spark worker (`--py-files`), so the analyzers are built once
per Python worker process and reused across batches.

VADER is a rule-based sentiment model: each word has a score from -4 to +4, and rules handle
negation ("not good"), intensifiers ("very good"), capitals and "!". Its general lexicon reads
sports language wrongly: "he killed it", "sick shot" and "insane rally" come out negative, and
words like "goat", "clutch" or "tanked" are missing. TENNIS_LEXICON overrides or adds those.
"""

import re

from players import PLAYERS, pattern
from sparkjob import plain_lower_py

TENNIS_LEXICON = {
    # Praise that VADER scores as negative or misses entirely.
    "goat": 3.0, "legend": 2.5, "legendary": 2.5, "beast": 2.0, "clutch": 2.0,
    "unplayable": 2.0, "unreal": 2.0, "dominant": 2.0, "dominated": 1.5, "dominating": 1.5,
    "king": 1.5, "sick": 2.0, "insane": 2.0, "savage": 1.5, "nuts": 1.0, "ridiculous": 1.0,
    # "X destroyed Y" means X played very well.
    "destroyed": 1.5, "crushed": 1.5, "demolished": 1.5, "dismantled": 1.5, "bodied": 1.5,
    "killed": 1.0, "killing": 1.0, "killer": 1.0, "murdered": 1.0,
    # Tennis-specific criticism.
    "choker": -2.5, "tank": -2.0, "tanked": -2.0, "tanking": -2.0, "overrated": -2.0,
    "washed": -2.0, "robbed": -2.0, "shank": -1.5, "shanked": -1.5, "shanks": -1.5,
    "bageled": -1.5, "unforced": -1.0, "dfs": -1.0,
}

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
MAX_CHARS = 3000  # very long comments are cut, to keep scoring time predictable

_cache = {}


def _setup():
    if not _cache:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        base = SentimentIntensityAnalyzer()
        tennis = SentimentIntensityAnalyzer()
        tennis.lexicon = {**tennis.lexicon, **TENNIS_LEXICON}
        _cache["base"] = base
        _cache["tennis"] = tennis
        _cache["patterns"] = {p: re.compile(pattern(p)) for p in PLAYERS}
    return _cache["base"], _cache["tennis"], _cache["patterns"]


def focus(text, player, n_players, patterns):
    """The part of a comment that is about `player`.

    A comment that names one player is scored as a whole. A comment that names several is cut
    down to the sentences that name this player, so "Nadal was great, Thiem looked lost" gives
    Nadal a positive score and Thiem a negative one.
    """
    text = text[:MAX_CHARS]
    if n_players <= 1:
        return text
    pat = patterns[player]
    parts = [s for s in SENTENCE_SPLIT.split(text) if pat.search(plain_lower_py(s))]
    return " ".join(parts) if parts else text


def score(texts, players, n_players):
    """Score parallel lists. Returns (base VADER compound, tennis-lexicon compound) lists."""
    base, tennis, patterns = _setup()
    out_base, out_tennis = [], []
    for text, player, n in zip(texts, players, n_players):
        snippet = focus(text or "", player, int(n), patterns)
        out_base.append(base.polarity_scores(snippet)["compound"])
        out_tennis.append(tennis.polarity_scores(snippet)["compound"])
    return out_base, out_tennis
