from utils.text_utils import character_edits, damerau_levenshtein, edit_distance, tokenize


def test_edit_distance_handles_substitution():
    assert edit_distance("teat", "treat") == 1


def test_damerau_levenshtein_handles_transposition():
    assert damerau_levenshtein("teh", "the") == 1


def test_character_edits_report_positions():
    edits = character_edits("teh text", "the text")
    assert edits
    assert edits[0]["end"] >= edits[0]["start"]


def test_tokenizer_supports_contractions_and_punctuation():
    assert tokenize("I can't go.") == ["i", "can't", "go", "."]
