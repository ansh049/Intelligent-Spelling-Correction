import math
from collections import Counter
from typing import ClassVar

from .text_utils import tokenize


class NGramLanguageModel:
    """Interpolated n-gram language model (n = 1, 2 or 3), trained line by line.
    Higher orders get most of the weight; lower orders and a smoothed unigram prevent zero probabilities."""
    WEIGHTS: ClassVar[dict[int, tuple[float, ...]]] = {
        1: (1.0,),
        2: (0.75, 0.25),
        3: (0.55, 0.30, 0.15),
    }

    def __init__(self, n: int = 2, k: float = 0.1):
        self.n, self.k = n, k
        self.counts = Counter()          # counts of every gram of length 1..n
        self.ctx = Counter()             # counts of every context of length 0..n-1
        self.vocab = set()

    def fit_sentences(self, sentences):
        for toks in sentences:
            seq = ["<s>"] * (self.n - 1) + list(toks) + ["</s>"]
            self.vocab.update(seq)
            for i in range(self.n - 1, len(seq)):
                for order in range(1, self.n + 1):
                    gram = tuple(seq[i - order + 1:i + 1])
                    self.counts[gram] += 1
                    self.ctx[gram[:-1]] += 1
        self.vocab.add("<unk>")
        return self

    def fit_text(self, text: str):
        return self.fit_sentences([tokenize(line) for line in text.splitlines() if line.strip()])

    def prob(self, word: str, context: tuple = ()) -> float:
        if word not in self.vocab: word = "<unk>"
        context = tuple(context)[-(self.n - 1):] if self.n > 1 else ()
        context = ("<s>",) * (self.n - 1 - len(context)) + context if self.n > 1 else ()
        p = 0.0
        for w, order in zip(self.WEIGHTS[self.n], range(self.n, 0, -1)):
            c = context[len(context) - (order - 1):] if order > 1 else ()
            denom = self.ctx[c]
            if order == 1:     # smoothed unigram (never zero)
                p += w * (self.counts[(word,)] + self.k) / (denom + self.k * len(self.vocab))
            elif denom:
                p += w * self.counts[c + (word,)] / denom
        return max(p, 1e-12)

    def log_prob(self, word: str, context: tuple = ()) -> float:
        return math.log(self.prob(word, context))

    def sequence_logp(self, history, words) -> float:
        """Log-probability of `words` following the (already corrected) `history` tokens."""
        h, total = list(history), 0.0
        for w in words:
            total += self.log_prob(w, tuple(h[-(self.n - 1):]) if self.n > 1 else ())
            h.append(w)
        return total

    def sentence_score(self, tokens) -> float:
        return self.sequence_logp(["<s>"] * (self.n - 1), list(tokens) + ["</s>"])

def load_corpus(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""
