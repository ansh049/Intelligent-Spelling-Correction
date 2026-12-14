import math

import numpy as np
from gensim.models import Word2Vec

from utils.candidate_generation import candidates_for
from utils.preprocess import fix_contractions
from utils.text_utils import (
    detokenize,
    edit_distance,
    is_inflection,
    is_word,
    soundex,
    tokenize,
    weighted_edit_distance,
)


class RS1SpellChecker:
    """RS1 (Kilicoglu et al.): ensemble ranking of candidates.

    score = w_orth * orthographic + w_ctx * contextual + w_freq * frequency   (paper: 0.60 / 0.15 / 0.25)
      orthographic = mean(weighted edit similarity, Soundex similarity, leading/trailing character overlap)
      contextual   = cosine(Word2Vec CBOW vector of candidate, mean vector of the 2 words on each side)
      frequency    = normalised log unigram probability from the training corpus
    Pipeline: preprocessing -> dictionary detection -> candidates (edit distance + phonetic) -> ranking.
    Real-word errors: a valid word is replaced only if the context score gains more than `rw_threshold`,
    the candidate is within edit distance 2 and is not an inflectional variant."""
    name = "RS1 Ensemble"

    def __init__(self, vocabulary, frequencies, corpus_text="", weights=(0.60, 0.15, 0.25), rw_threshold=0.2):
        self.vocabulary, self.frequencies = vocabulary, frequencies
        self.vocab_list = sorted(w for w in vocabulary if is_word(w))
        self.w_orth, self.w_ctx, self.w_freq = weights
        self.rw_threshold = rw_threshold
        sents = [[t for t in tokenize(l) if is_word(t)] for l in corpus_text.splitlines() if l.strip()]
        # CBOW (sg=0) + hierarchical softmax, window 5 - as in the paper (smaller vectors: small corpus)
        self.wv = Word2Vec(sents, vector_size=50, window=5, min_count=1, sg=0, hs=1, negative=0,
                           epochs=10, workers=1, seed=1).wv
        self.total = sum(frequencies.values()); self.fmax = max(frequencies.values())

    def orthographic(self, w, c):
        L = max(len(w), len(c))
        tok = max(0.0, 1 - weighted_edit_distance(w, c) / L)
        phon = 1 - edit_distance(soundex(w), soundex(c)) / 4
        m = min(len(w), len(c))
        lead = next((i for i in range(m) if w[i] != c[i]), m)
        trail = next((i for i in range(m) if w[-1 - i] != c[-1 - i]), m)
        return (tok + phon + (lead + trail) / L) / 3

    def freq_score(self, c):
        n = max(self.frequencies.get(c, 1), 1)
        return math.log(n / self.total) / math.log(self.fmax / self.total)

    def context_score(self, c, toks, i):
        ctx = [t for t in toks[:i][::-1] if t in self.wv][:2] + [t for t in toks[i + 1:] if t in self.wv][:2]
        if not ctx or c not in self.wv: return 0.0
        v, u = np.mean([self.wv[t] for t in ctx], axis=0), self.wv[c]
        return max(float(v @ u / (np.linalg.norm(v) * np.linalg.norm(u) + 1e-9)), 0.0)

    def total_score(self, w, c, toks, i):
        return (self.w_orth * self.orthographic(w, c) + self.w_ctx * self.context_score(c, toks, i)
                + self.w_freq * self.freq_score(c))

    def correct(self, text: str) -> str:
        toks = fix_contractions(tokenize(text))                      # 1. preprocessing
        out, i = [], 0
        while i < len(toks):
            w = toks[i]
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if is_word(w) and is_word(nxt) and (w not in self.vocabulary or nxt not in self.vocabulary) \
                    and (w + nxt) in self.vocabulary:                # word-break (merge) fix
                out.append(w + nxt); i += 2; continue
            if is_word(w) and w not in self.vocabulary:              # 2. detection
                out += self.fix_nonword(w, toks, i).split()
            elif is_word(w):
                out.append(self.fix_realword(w, toks, i))
            else:
                out.append(w)
            i += 1
        return detokenize(out)

    def fix_nonword(self, w, toks, i):
        max_d = max(1, min(len(w) // 2, 5))                          # 3. candidates
        cands = set(candidates_for(w, self.vocabulary, max_d, 60))
        cands |= {c for c in self.vocab_list if soundex(c) == soundex(w) and edit_distance(w, c) <= max_d + 1}
        scored = [(self.total_score(w, c, toks, i), c) for c in cands]     # 4. ranking
        for k in range(2, len(w) - 1):                               # split into two dictionary words
            a, b = w[:k], w[k:]
            if a in self.vocabulary and b in self.vocabulary:
                scored.append((self.w_orth * 0.9 + self.w_freq * (self.freq_score(a) + self.freq_score(b)) / 2, a + " " + b))
        return max(scored)[1] if scored else w

    def fix_realword(self, w, toks, i):
        if len(w) < 4: return w
        base = self.context_score(w, toks, i)
        best, best_s = w, -1.0
        for c in candidates_for(w, self.vocabulary, 2, 40):
            if is_inflection(w, c): continue
            if self.context_score(c, toks, i) - base > self.rw_threshold:
                s = self.total_score(w, c, toks, i)
                if s > best_s: best, best_s = c, s
        return best
