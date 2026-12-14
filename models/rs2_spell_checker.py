from utils.candidate_generation import candidates_for
from utils.language_model import NGramLanguageModel
from utils.text_utils import detokenize, edit_distance, is_word, tokenize


class RS2SpellChecker:
    """RS2 (Gueddah 2021): edit distance weighted by a BIGRAM model, built for space errors.

    Candidate cost = edit_distance(word, candidate) / Pr(candidate | previous word)   (lower is better).
    Word splitting is tried as an extra candidate (two dictionary words, cost of the space = 1).
      Method 1: a correct word is never touched; two wrong words in a row are also tried glued together.
      Method 2: every wrong word is also tried glued with its previous and with its next word.
    Limits (same as the paper): only wrong words are examined, so real-word errors and valid-word
    splits such as 'foot ball' are not fixed."""

    def __init__(self, vocabulary: set[str], frequencies: dict[str, int], lm: NGramLanguageModel, method: int = 1):
        self.vocabulary, self.frequencies, self.lm, self.method = vocabulary, frequencies, lm, method
        self.name = f"RS2 Method {method}"

    def wrong(self, t):
        return is_word(t) and t not in self.vocabulary

    def best(self, word, prev):
        """-> (list of words, cost). Candidates: dictionary words within distance 2, or a 2-word split."""
        if word in self.vocabulary:
            return [word], 0.0
        opts = [([c], edit_distance(word, c) / self.lm.prob(c, (prev,)))
                for c in candidates_for(word, self.vocabulary, 2, 40)]
        for k in range(1, len(word)):
            a, b = word[:k], word[k:]
            if a in self.vocabulary and b in self.vocabulary:
                opts.append(([a, b], 1.0 / self.lm.prob(b, (a,))))
        return min(opts, key=lambda o: o[1]) if opts else (None, float("inf"))

    def correct(self, text: str) -> str:
        toks = tokenize(text)
        return detokenize(self._m1(toks) if self.method == 1 else self._m2(toks))

    def _m1(self, toks):
        out, i, n = [], 0, len(toks)
        while i < n:
            w, prev = toks[i], (out[-1] if out else "<s>")
            if not self.wrong(w):
                out.append(w); i += 1; continue
            if i + 1 < n and self.wrong(toks[i + 1]):          # two wrong words in a row
                cm, km = self.best(w + toks[i + 1], prev)
                c1, k1 = self.best(w, prev); c1 = c1 or [w]
                c2, k2 = self.best(toks[i + 1], c1[-1])
                if cm is not None and km <= k1 + k2:
                    out += cm
                else:
                    out += c1 + (c2 or [toks[i + 1]])
                i += 2; continue
            c, _ = self.best(w, prev)
            out += c or [w]; i += 1
        return out

    def _m2(self, toks):
        out, i, n = [], 0, len(toks)
        while i < n:
            w = toks[i]
            if not self.wrong(w):
                out.append(w); i += 1; continue
            prev = out[-1] if out else "<s>"
            prev2 = out[-2] if len(out) > 1 else "<s>"
            opts = []
            c, k = self.best(w, prev); opts.append((k, c, 0, 0))                       # alone
            if out and is_word(out[-1]):
                c, k = self.best(out[-1] + w, prev2); opts.append((k, c, 1, 0))        # glue with previous
            if i + 1 < n and is_word(toks[i + 1]):
                c, k = self.best(w + toks[i + 1], prev); opts.append((k, c, 0, 1))     # glue with next
            opts = [o for o in opts if o[1] is not None]
            if not opts:
                out.append(w); i += 1; continue
            k, c, back, fwd = min(opts, key=lambda o: o[0])
            if back: out.pop()
            out += c; i += 1 + fwd
        return out
