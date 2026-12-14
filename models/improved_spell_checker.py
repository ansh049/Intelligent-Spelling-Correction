from utils.candidate_generation import candidates_for
from utils.language_model import NGramLanguageModel
from utils.preprocess import add_final_punctuation, fix_contractions
from utils.text_utils import detokenize, is_inflection, is_word, tokenize, weighted_edit_distance


class ImprovedNGramSpellChecker:
    """Proposed model: RS2's segmentation idea + a TRIGRAM language model instead of RS1's Word2Vec/CBOW.

    One noisy-channel rule scores every option on the same scale:
        score = log Pr_trigram(left context, option, right word)  -  alpha * weighted_edit_cost  -  space/margin penalties
    Options for each position: keep / replace / glue with next / glue with previous / split into two words.
    Why it improves on the older models:
      * merge and split compete with ordinary corrections (no 'correct first, merge later' mistakes);
      * left AND right words are scored, and n-grams know word ORDER (CBOW only knows topic);
      * valid words are changed only when the language model gains more than `margin` (real-word errors with high precision);
      * preprocessing fixes contractions and missing sentence-final punctuation."""
    name = "Improved n-gram"

    def __init__(self, vocabulary, frequencies, lm: NGramLanguageModel, alpha=2.0, margin=4.0, space_penalty=1.0):
        self.vocabulary, self.frequencies, self.lm = vocabulary, frequencies, lm
        self.alpha, self.margin, self.space_penalty = alpha, margin, space_penalty

    def correct(self, text: str) -> str:
        toks = add_final_punctuation(fix_contractions(tokenize(text)))
        out, i, n = [], 0, len(toks)
        pad = ["<s>"] * (self.lm.n - 1)
        while i < n:
            w = toks[i]
            if not is_word(w):
                out.append(w); i += 1; continue
            nxt = toks[i + 1] if i + 1 < n and is_word(toks[i + 1]) else None
            tail = ([toks[i + 1]] if i + 1 < n else []) if nxt is None else [nxt]
            right = toks[i + 2:i + 3] or ["</s>"]
            prev_word = out[-1] if out and is_word(out[-1]) else None
            opts = []        # (words_to_output, consumes_next, consumes_prev, cost)
            if w in self.vocabulary:
                opts.append(([w], False, False, 0.0))
                for k in range(2, len(w) - 1):
                    if w[:k] in self.vocabulary and w[k:] in self.vocabulary:
                        opts.append(([w[:k], w[k:]], False, False, self.margin + self.space_penalty))
                if len(w) >= 4:
                    for c in candidates_for(w, self.vocabulary, 1, 20):
                        if not is_inflection(w, c):
                            opts.append(([c], False, False, self.margin + self.alpha * weighted_edit_distance(w, c)))
                if nxt and nxt in self.vocabulary and (w + nxt) in self.vocabulary:
                    opts.append(([w + nxt], True, False, self.margin + self.space_penalty))
            else:
                for c in candidates_for(w, self.vocabulary, 2, 30):
                    opts.append(([c], False, False, self.alpha * weighted_edit_distance(w, c)))
                for k in range(1, len(w)):
                    if w[:k] in self.vocabulary and w[k:] in self.vocabulary:
                        opts.append(([w[:k], w[k:]], False, False, self.space_penalty))
                if nxt:
                    m = w + nxt
                    for c in ([m] if m in self.vocabulary else candidates_for(m, self.vocabulary, 2, 15)):
                        opts.append(([c], True, False, self.alpha * (0 if c == m else weighted_edit_distance(m, c)) + self.space_penalty))
                if prev_word:
                    m = prev_word + w
                    for c in ([m] if m in self.vocabulary else candidates_for(m, self.vocabulary, 2, 15)):
                        opts.append(([c], False, True, self.alpha * (0 if c == m else weighted_edit_distance(m, c)) + self.space_penalty))
            if not opts:
                out.append(w); i += 1; continue
            hist_base = out[:-1] if prev_word else out
            best, best_s = None, float("-inf")
            for words, use_next, use_prev, cost in opts:
                seq = ([] if (use_prev or not prev_word) else [prev_word]) + words
                seq += [] if use_next else tail
                seq += right
                s = self.lm.sequence_logp(pad + hist_base, seq) - cost
                if s > best_s: best, best_s = (words, use_next, use_prev), s
            words, use_next, use_prev = best
            if use_prev: out.pop()
            out += words
            i += 2 if use_next else 1
        return detokenize(out)
