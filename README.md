# Intelligent Spelling Correction System

Compares five spelling-correction models on the same held-out benchmark:

1. **Basic** - dictionary + edit distance (baseline).
2. **RS2 Method 1 / Method 2** - Gueddah (2021): `edit distance / Pr(candidate | previous word)` with a bigram model, glue/split for space errors.
3. **RS1 Ensemble** - Kilicoglu et al.: `0.60 orthographic + 0.15 Word2Vec-CBOW context + 0.25 frequency`, preprocessing, real-word step.
4. **Improved n-gram (ours)** - RS2's segmentation idea with a trigram language model, left+right context, one noisy-channel score for keep / replace / merge / split, plus contraction and end-punctuation preprocessing.

> RS1 and RS2 are faithful-in-spirit re-implementations (Soundex instead of Double Metaphone, small embeddings, small corpus), not exact reproductions. Do not compare their published numbers with this project's numbers.

## Run

```bash
pip install -r requirements.txt
python data/generate_data.py      # optional: rebuilds corpus.txt, dev.csv, benchmark.csv (already included)
python compare_models.py          # writes results.csv, results_by_error_type.csv, prediction_details.csv
streamlit run app.py
```

## Production interfaces

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
pytest
ruff check .
docker build -t intelligent-spelling-correction .
docker run --rm -p 8000:8000 intelligent-spelling-correction
```

- Health: `GET /health`
- Correct: `POST /v1/correct` with `{"text": "My br other dont"}`
- Interactive UI: `streamlit run app.py`
- API documentation: `http://localhost:8000/docs`

The API returns the corrected text and character edit spans while preserving unaffected text.

## Data (no leakage)

| file | use |
|---|---|
| `data/corpus.txt` | TRAINING text: dictionary, word counts, n-gram models, Word2Vec |
| `data/dev.csv` | tuning only (RS1 weights/threshold, improved alpha/margin) |
| `data/benchmark.csv` | held-out test rows: `corrupted_text, gold_correction, error_type` |

Error types: `non_word`, `real_word`, `word_splitting` (a word wrongly split by a space), `word_merging` (two words run together), `punctuation` (missing apostrophe / final punctuation). No test or dev sentence appears in the corpus, and the dictionary is built from the corpus only.

The text is **template-generated (synthetic)**: the dictionary is small (~270 words), so absolute scores are optimistic and the ordering of models is what matters. For a credible report, put real text in the same three files (same columns).

## Metrics

Edit-level precision / recall / F1 (a predicted edit is correct only if it matches the gold edit at the same position) and exact sentence accuracy, overall and per error type.

## Latest results (340 held-out rows)

| model | precision | recall | F1 | sentence acc. |
|---|---|---|---|---|
| Basic | 0.488 | 0.300 | 0.372 | 0.291 |
| RS2 Method 1 | 0.887 | 0.668 | 0.762 | 0.656 |
| RS2 Method 2 | 0.918 | 0.694 | 0.791 | 0.694 |
| RS1 Ensemble | 0.821 | 0.756 | 0.787 | 0.729 |
| Improved n-gram | 0.993 | 0.871 | 0.928 | 0.871 |

Known limits: real-word errors are still the hardest (improved recall about 0.55); RS1 trails the basic checker on plain typos here because its frequency/phonetic terms sometimes outrank the closest word.
