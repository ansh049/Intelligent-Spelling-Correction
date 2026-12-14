from utils.candidate_generation import candidates_for
from utils.text_utils import detokenize, edit_distance, tokenize


class BasicSpellChecker:
    name = "Basic"

    def __init__(self, vocabulary: set[str], frequencies: dict[str, int] | None = None):
        self.vocabulary = vocabulary
        self.frequencies = frequencies or {}

    def correct(self, text: str) -> str:
        tokens = tokenize(text)
        output = []
        for token in tokens:
            if not token.isalpha() or token in self.vocabulary:
                output.append(token)
                continue
            candidates = candidates_for(token, self.vocabulary, max_distance=2)
            if not candidates:
                output.append(token)
                continue
            # Closest candidate first; frequency breaks distance ties.
            best = min(candidates, key=lambda c: (edit_distance(token, c), -self.frequencies.get(c, 0), c))
            output.append(best)
        return detokenize(output)
