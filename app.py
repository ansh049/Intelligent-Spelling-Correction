from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from compare_models import build_resources, get_models, run_comparison
from spellchecker_core import SpellCheckingService

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Intelligent Spelling Correction", layout="wide")
st.title("Intelligent Spelling Correction System")
st.caption("Basic baseline vs RS2 (Gueddah) vs RS1 (Kilicoglu) vs our improved trigram model - same held-out benchmark for all.")

@st.cache_resource(show_spinner="Building models and tuning on the dev set (first run only)...")
def load_models():
    _, vocab, freqs, corpus, bigram, trigram = build_resources()
    return get_models(vocab, freqs, corpus, bigram, trigram)

with st.sidebar:
    st.header("Project notes")
    st.write("Dictionary, word counts and language models are built from `data/corpus.txt` only. "
             "`data/benchmark.csv` is held out, and `data/dev.csv` is used only for tuning.")
    st.write("The text is template-generated (synthetic), so absolute scores are optimistic. "
             "Replace the three data files with real text to test on real errors.")
    page = st.radio("Go to", ["Correct text", "Benchmark comparison", "Why each model improves", "Dataset"])

if page == "Correct text":
    models = load_models()
    text = st.text_area("Enter text to correct", "My br other dont like the cold weather ther is a lesson about helth")
    if st.button("Correct with all models", type="primary"):
        response = SpellCheckingService(models).correct_all(text)
        st.table(pd.DataFrame([
            {"Model": item["model"], "Correction": item["corrected_text"], "Edits": len(item["edits"])}
            for item in response["results"]
        ]))
        st.caption("Corrections preserve the original capitalization and unaffected punctuation.")

elif page == "Benchmark comparison":
    if st.button("Re-run all models", type="primary"):
        summary, by_type, details, _, _ = run_comparison()
        st.session_state.update(summary=summary, by_type=by_type, details=details)
    summary = st.session_state.get("summary")
    by_type = st.session_state.get("by_type")
    details = st.session_state.get("details")
    if summary is None and (ROOT / "results.csv").exists():
        summary = pd.read_csv(ROOT / "results.csv")
        by_type = pd.read_csv(ROOT / "results_by_error_type.csv")
        details = pd.read_csv(ROOT / "prediction_details.csv")
    if summary is None:
        st.info("Click **Re-run all models** to compute the metrics.")
    else:
        best = summary.sort_values("f1", ascending=False).iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Best F1", f"{best['f1']:.3f}", best["model"])
        c2.metric("Benchmark rows", str(len(pd.read_csv(ROOT / "data" / "benchmark.csv"))))
        c3.metric("Models compared", str(len(summary)))
        st.dataframe(summary.round(3), width="stretch")

        st.markdown("#### Precision, recall, F1 and exact sentence accuracy")
        plot_df = summary.set_index("model")[["precision", "recall", "f1", "exact_sentence_accuracy"]]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        plot_df.plot(kind="bar", ax=ax, ylim=(0, 1), rot=15)
        ax.set_xlabel(""); ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)

        st.markdown("#### F1 by error type (where each model helps)")
        metric = st.radio("Metric", ["f1", "precision", "recall", "exact_sentence_accuracy"], horizontal=True)
        piv = by_type.pivot(index="error_type", columns="model", values=metric)[list(summary["model"])]
        fig2, ax2 = plt.subplots(figsize=(10, 4.5))
        piv.plot(kind="bar", ax=ax2, ylim=(0, 1.05), rot=0)
        ax2.set_xlabel(""); ax2.grid(axis="y", alpha=0.25)
        st.pyplot(fig2)
        st.dataframe(piv.round(3), width="stretch")

        st.markdown("#### Per-example predictions")
        only_wrong = st.checkbox("Show only wrong predictions", value=True)
        view = details[~details["exact_match"]] if only_wrong else details
        st.dataframe(view, width="stretch")
        st.download_button("Download model summary CSV", summary.to_csv(index=False), "results.csv", "text/csv")

elif page == "Why each model improves":
    st.markdown("""
**Basic** - dictionary + edit distance, one word at a time. It cannot fix wrongly inserted/missing spaces, ignores
valid-but-wrong words (`their` for `there`) and has no punctuation handling.

**RS2 (Gueddah)** - ranks candidates by `edit distance / Pr(candidate | previous word)` and can glue or split words,
so space errors are fixed (Method 2 also glues with the previous word). It only examines *wrong* words, so
`foot ball` (two valid words) and real-word errors stay unfixed.

**RS1 (Kilicoglu)** - ensemble of orthographic similarity, Word2Vec CBOW context and corpus frequency, with
contraction preprocessing and a real-word step. More signals, but CBOW knows topic, not word order, and the frequency
term can prefer a common word over the closest one.

**Improved n-gram (ours)** - one noisy-channel score `log Pr_trigram(left, option, right) - alpha * edit cost` for
keep / replace / merge / split, so merging competes fairly with correcting. N-grams know word order, valid words change
only when the language model gain beats a margin, and preprocessing restores contractions and final punctuation.
""")
    st.caption("Remaining weakness: real-word errors are still the hardest (recall well below the other error types).")

else:
    df = pd.read_csv(ROOT / "data" / "benchmark.csv")
    st.subheader("Held-out benchmark")
    st.write(df["error_type"].value_counts().rename("rows").to_frame().T)
    st.dataframe(df, width="stretch")
    st.write("Regenerate all data with `python data/generate_data.py`, or replace the CSV/TXT files with your own text.")
    st.download_button("Download benchmark CSV", df.to_csv(index=False), "benchmark.csv", "text/csv")
