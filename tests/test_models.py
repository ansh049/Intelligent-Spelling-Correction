from compare_models import build_resources, get_models
from spellchecker_core import SpellCheckingService
from utils.metrics import evaluate_predictions


def test_held_out_benchmark_still_runs():
    benchmark, vocab, freqs, corpus, bigram, trigram = build_resources()
    models = get_models(vocab, freqs, corpus, bigram, trigram)
    rows = benchmark.to_dict("records")
    predictions = [models[-1].correct(row["corrupted_text"]) for row in rows]
    result = evaluate_predictions(rows, predictions)
    assert result["f1"] > 0.8


def test_service_preserves_capitalization_and_punctuation():
    _, vocab, freqs, corpus, bigram, trigram = build_resources()
    model = get_models(vocab, freqs, corpus, bigram, trigram)[-1]
    response = SpellCheckingService([model]).correct_all("My brother dont.")
    assert response["results"][0]["corrected_text"].startswith("My")
    assert response["results"][0]["corrected_text"].endswith(".")


def test_service_rejects_empty_and_oversized_input():
    service = SpellCheckingService([])
    for text in ("", "x" * 20_001):
        try:
            service.correct_all(text)
            assert False
        except ValueError:
            pass
