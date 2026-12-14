from utils.text_utils import changed_tokens, tokenize


def bootstrap(values, samples=1000, seed=42):
    import random
    rng = random.Random(seed)
    values = list(values)
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    estimates = []
    for _ in range(samples):
        sample = [rng.choice(values) for _ in values]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    return {
        "mean": sum(estimates) / len(estimates),
        "low": estimates[int(0.025 * len(estimates))],
        "high": estimates[min(len(estimates) - 1, int(0.975 * len(estimates)))],
    }

def evaluate_predictions(rows, predictions):
    exact = 0
    tp = fp = fn = 0
    details = []
    for row, prediction in zip(rows, predictions):
        source = tokenize(row["corrupted_text"])
        gold = tokenize(row["gold_correction"])
        pred = tokenize(prediction)
        exact += int(pred == gold)
        gold_edits = changed_tokens(source, gold)
        pred_edits = changed_tokens(source, pred)
        common = gold_edits & pred_edits
        tp += sum(common.values())
        fp += sum((pred_edits - gold_edits).values())
        fn += sum((gold_edits - pred_edits).values())
        details.append({
            "error_type": row.get("error_type", "unknown"),
            "corrupted_text": row["corrupted_text"],
            "gold_correction": row["gold_correction"],
            "prediction": prediction,
            "exact_match": pred == gold
        })
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "exact_sentence_accuracy": exact / len(rows) if rows else 0.0,
        "precision": precision, "recall": recall, "f1": f1,
        "true_positive_edits": tp, "false_positive_edits": fp, "false_negative_edits": fn,
        "details": details
    }
