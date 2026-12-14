import re
from collections import Counter
from difflib import SequenceMatcher
from functools import cache

TOKEN_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]", re.UNICODE)

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())

def detokenize(tokens: list[str]) -> str:
    """Readable sentence reconstruction for the simple tokenization used here."""
    out = ""
    no_space_before = {".", ",", "!", "?", ";", ":", ")", "]", "}"}
    no_space_after = {"(", "[", "{"}
    for token in tokens:
        if not out:
            out = token
        elif token in no_space_before or out[-1:] in no_space_after:
            out += token
        else:
            out += " " + token
    return out

@cache
def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance using O(min(len(a), len(b))) memory."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb)
            ))
        previous = current
    return previous[-1]

def changed_tokens(source: list[str], target: list[str]) -> Counter:
    """Edits as a multiset of (position, replacement) token operations."""
    edits = Counter()
    matcher = SequenceMatcher(a=source, b=target, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits[(i1, tuple(target[j1:j2]))] += 1
    return edits

def damerau_levenshtein(a: str, b: str) -> int:
    """Calculate character-level Damerau-Levenshtein distance."""
    a, b = str(a).lower(), str(b).lower()
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
    return d[len(a)][len(b)]

def character_edits(source: str, target: str) -> list[dict]:
    """Return character spans that transform source into target."""
    source_key, target_key = str(source).lower(), str(target).lower()
    matcher = SequenceMatcher(a=source_key, b=target_key, autojunk=False)
    edits = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits.append({
                "start": i1,
                "end": i2,
                "original": source[i1:i2],
                "replacement": target[j1:j2],
                "type": "insertion" if i1 == i2 else ("deletion" if j1 == j2 else "replacement"),
            })
    return edits


_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {c: (r, i) for r, row in enumerate(_ROWS) for i, c in enumerate(row)}

def _near(a: str, b: str) -> bool:
    return a in _POS and b in _POS and abs(_POS[a][0] - _POS[b][0]) <= 1 and abs(_POS[a][1] - _POS[b][1]) <= 1

@cache
def weighted_edit_distance(a: str, b: str) -> float:
    """Transposition 0.5 < insert/delete 0.8 < substitution 1.0 (0.6 for neighbouring keys)."""
    n, m = len(a), len(b)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): d[i][0] = i * 0.8
    for j in range(1, m + 1): d[0][j] = j * 0.8
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0.0 if a[i-1] == b[j-1] else (0.6 if _near(a[i-1], b[j-1]) else 1.0)
            d[i][j] = min(d[i-1][j] + 0.8, d[i][j-1] + 0.8, d[i-1][j-1] + sub)
            if i > 1 and j > 1 and a[i-1] == b[j-2] and a[i-2] == b[j-1]:
                d[i][j] = min(d[i][j], d[i-2][j-2] + 0.5)
    return d[n][m]

def soundex(word: str) -> str:
    codes = {c: str(k) for k, cs in enumerate(["bfpv", "cgjkqsxz", "dt", "l", "mn", "r"], 1) for c in cs}
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w: return ""
    out, last = w[0].upper(), codes.get(w[0], "")
    for c in w[1:]:
        d = codes.get(c, "")
        if d and d != last: out += d
        if c not in "hw": last = d
    return (out + "000")[:4]

def is_word(token: str) -> bool:
    return token.isalpha()

def is_inflection(a: str, b: str) -> bool:
    stem = lambda w: re.sub(r"(ing|ed|es|s)$", "", w)
    return stem(a) == stem(b) or a.startswith(b) or b.startswith(a)
