from functools import lru_cache

from .text_utils import edit_distance


@lru_cache(maxsize=20_000)
def candidates_cached(word: str, vocabulary_tuple: tuple[str, ...], max_distance: int, limit: int) -> tuple[str, ...]:
    return tuple(candidates_for(word, set(vocabulary_tuple), max_distance, limit))

def candidates_for(word: str, vocabulary: set[str], max_distance: int = 2, limit: int = 30) -> list[str]:
    if not word.isalpha():
        return []
    scored = []
    possible_lengths = range(max(1, len(word) - max_distance), len(word) + max_distance + 1)
    bucket = {candidate for candidate in vocabulary if len(candidate) in possible_lengths}
    for candidate in bucket:
        if not candidate.isalpha():
            continue
        if abs(len(candidate) - len(word)) > max_distance:
            continue
        distance = edit_distance(word, candidate)
        if 0 < distance <= max_distance:
            scored.append((distance, abs(len(candidate) - len(word)), candidate))
    scored.sort()
    return [item[2] for item in scored[:limit]]

def merge_split_candidates(tokens: list[str], i: int, vocabulary: set[str]) -> list[tuple[str, list[str]]]:
    """Return local alternatives as (kind, replacement tokens)."""
    options = []
    if i + 1 < len(tokens):
        joined = tokens[i] + tokens[i + 1]
        if joined in vocabulary:
            options.append(("merge", [joined]))
    if tokens[i].isalpha() and len(tokens[i]) >= 4:
        # Try splits that create two known words.
        for cut in range(2, len(tokens[i]) - 1):
            left, right = tokens[i][:cut], tokens[i][cut:]
            if left in vocabulary and right in vocabulary:
                options.append(("split", [left, right]))
    return options
