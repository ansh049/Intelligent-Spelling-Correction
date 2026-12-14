"""Rule-based preprocessing from the RS1 paper: contractions and informal words + sentence-final punctuation."""
CONTRACTIONS = {"dont": "don't", "cant": "can't", "isnt": "isn't", "doesnt": "doesn't", "im": "i'm",
                "theyre": "they're", "wont": "won't", "didnt": "didn't", "wasnt": "wasn't", "arent": "aren't",
                "ive": "i've", "youre": "you're", "couldnt": "couldn't", "wouldnt": "wouldn't", "shouldnt": "shouldn't"}
INFORMAL = {"plz": "please", "pls": "please", "thx": "thanks", "u": "you", "ur": "your"}
QUESTION_STARTS = {"what", "where", "when", "why", "how", "who", "which", "do", "does", "did", "can", "could",
                   "will", "would", "is", "are", "should", "may"}

def fix_contractions(tokens):
    return [INFORMAL.get(t, CONTRACTIONS.get(t, t)) for t in tokens]

def add_final_punctuation(tokens):
    if tokens and tokens[-1] not in {".", "!", "?"}:
        return tokens + ["?" if tokens[0] in QUESTION_STARTS else "."]
    return tokens
