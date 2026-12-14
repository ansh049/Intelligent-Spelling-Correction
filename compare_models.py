"""Evaluates every model on the SAME held-out benchmark.  Run:  python compare_models.py"""
from collections import Counter
from pathlib import Path

import pandas as pd

from models.basic_spell_checker import BasicSpellChecker
from models.improved_spell_checker import ImprovedNGramSpellChecker
from models.rs1_spell_checker import RS1SpellChecker
from models.rs2_spell_checker import RS2SpellChecker
from utils.language_model import NGramLanguageModel, load_corpus
from utils.metrics import evaluate_predictions
from utils.text_utils import tokenize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

def build_resources():
    """Dictionary, frequencies and language models come from the TRAINING corpus only
    (never from benchmark/gold sentences)."""
    corpus = load_corpus(str(DATA / "corpus.txt"))
    sentences = [tokenize(l) for l in corpus.splitlines() if l.strip()]
    frequencies = Counter(t for s in sentences for t in s if t.isalpha())
    vocab = set(frequencies)
    bigram = NGramLanguageModel(n=2).fit_sentences(sentences)
    trigram = NGramLanguageModel(n=3).fit_sentences(sentences)
    benchmark = pd.read_csv(DATA / "benchmark.csv").fillna("")
    return benchmark, vocab, dict(frequencies), corpus, bigram, trigram

def tune(vocab, freqs, corpus, trigram):
    """Choose RS1 weights/threshold and the improved model's alpha/margin on dev.csv (never the benchmark)."""
    dev = pd.read_csv(DATA / "dev.csv").fillna("").to_dict(orient="records")
    f1 = lambda m: evaluate_predictions(dev, [m.correct(r["corrupted_text"]) for r in dev])["f1"]
    rs1 = RS1SpellChecker(vocab, freqs, corpus)
    best1 = (-1, ((0.60, 0.15, 0.25), 0.2))
    for w in [(0.60, 0.15, 0.25), (0.80, 0.10, 0.10), (0.70, 0.20, 0.10), (0.50, 0.30, 0.20)]:
        for th in (0.1, 0.2, 0.4):
            rs1.w_orth, rs1.w_ctx, rs1.w_freq, rs1.rw_threshold = *w, th
            s = f1(rs1)
            if s > best1[0]: best1 = (s, (w, th))
    best2 = (-1, (2.0, 4.0))
    for a in (0.5, 1.0, 2.0, 3.0):
        for m in (0.0, 1.0, 2.0, 4.0):
            s = f1(ImprovedNGramSpellChecker(vocab, freqs, trigram, alpha=a, margin=m))
            if s > best2[0]: best2 = (s, (a, m))
    return best1[1], best2[1]

def get_models(vocab, freqs, corpus, bigram, trigram, tuned=True):
    (w, th), (alpha, margin) = tune(vocab, freqs, corpus, trigram) if tuned else (((0.60, 0.15, 0.25), 0.2), (2.0, 4.0))
    return [
        BasicSpellChecker(vocab, freqs),
        RS2SpellChecker(vocab, freqs, bigram, method=1),
        RS2SpellChecker(vocab, freqs, bigram, method=2),
        RS1SpellChecker(vocab, freqs, corpus, weights=w, rw_threshold=th),
        ImprovedNGramSpellChecker(vocab, freqs, trigram, alpha=alpha, margin=margin),
    ]

def run_comparison():
    benchmark, vocab, freqs, corpus, bigram, trigram = build_resources()
    models = get_models(vocab, freqs, corpus, bigram, trigram)
    rows = benchmark.to_dict(orient="records")
    summary, by_type, detail_rows = [], [], []
    for model in models:
        predictions = [model.correct(r["corrupted_text"]) for r in rows]
        res = evaluate_predictions(rows, predictions)
        summary.append({"model": model.name, **{k: res[k] for k in
                        ["exact_sentence_accuracy", "precision", "recall", "f1",
                         "true_positive_edits", "false_positive_edits", "false_negative_edits"]}})
        for item in res["details"]:
            detail_rows.append({"model": model.name, **item})
        for etype in sorted(benchmark["error_type"].unique()):
            idx = [i for i, r in enumerate(rows) if r["error_type"] == etype]
            r = evaluate_predictions([rows[i] for i in idx], [predictions[i] for i in idx])
            by_type.append({"model": model.name, "error_type": etype, "n": len(idx),
                            **{k: r[k] for k in ["exact_sentence_accuracy", "precision", "recall", "f1"]}})
    summary_df, type_df, details_df = pd.DataFrame(summary), pd.DataFrame(by_type), pd.DataFrame(detail_rows)
    summary_df.to_csv(ROOT / "results.csv", index=False)
    type_df.to_csv(ROOT / "results_by_error_type.csv", index=False)
    details_df.to_csv(ROOT / "prediction_details.csv", index=False)
    return summary_df, type_df, details_df, models, rows

if __name__ == "__main__":
    summary, by_type, _, _, _ = run_comparison()
    print(summary.round(3).to_string(index=False))
    print()
    print(by_type.pivot(index="model", columns="error_type", values="f1").round(2).to_string())
    print("\nSaved results.csv, results_by_error_type.csv, prediction_details.csv")
