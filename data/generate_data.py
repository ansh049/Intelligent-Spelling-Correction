"""Generates the TRAIN corpus, a DEV set (for tuning) and a held-out TEST benchmark.

Run once:  python data/generate_data.py

* corpus.txt     - training sentences (used for dictionary, n-gram counts, word frequencies, Word2Vec)
* dev.csv        - small set used ONLY to tune weights (never for reporting)
* benchmark.csv  - held-out test rows: corrupted_text, gold_correction, error_type
No test/dev sentence appears in corpus.txt. The text is template-generated (synthetic) so it can be rebuilt
reproducibly; to use real text, replace corpus.txt and benchmark.csv with your own files in the same format.
"""
import csv, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = random.Random(42)

PEOPLE = ["the patient", "my mother", "my father", "the doctor", "the nurse", "a young child", "the old woman",
          "my brother", "the student", "our teacher", "her grandfather", "the pharmacist", "the manager", "my friend"]
ILLS = ["anxiety", "depression", "dementia", "diabetes", "asthma", "arthritis", "migraine", "hypertension",
        "insomnia", "pneumonia", "allergy", "infection", "fever", "bronchitis", "headache", "football injury"]
WHEN = ["for the last ten years", "since last month", "three years ago", "during the winter", "after the surgery",
        "early in the morning", "every single day", "for several weeks", "since the accident", "late at night"]
VERBS = ["suffers from", "was diagnosed with", "is being treated for", "complains about", "has recovered from",
         "is worried about", "reported symptoms of", "has been struggling with"]
DRUGS = ["aspirin", "insulin", "ibuprofen", "penicillin", "paracetamol", "antibiotics", "vitamins", "medicine"]
PLACES = ["hospital", "pharmacy", "library", "market", "school", "station", "clinic", "office", "airport", "bookstore"]
THINGS = ["a good book", "some fresh bread", "warm clothes", "the morning newspaper", "a new notebook", "some milk",
          "a basketball", "a birthday present"]
TOPICS = ["science", "language models", "history", "mathematics", "spelling correction", "computer networks"]
ACTS = ["login to the website", "download the report", "check the schedule", "update the software", "send an email"]
EXTRA = ["with my friends", "at the weekend", "before dinner", "in the evening", "on monday", "after the lesson"]

def general():
    p, o = rng.choice(PEOPLE), rng.random()
    t = rng.randrange(9)
    if t == 0: return f"{p} {rng.choice(VERBS)} {rng.choice(ILLS)} {rng.choice(WHEN)}."
    if t == 1: return f"{p} takes {rng.choice(DRUGS)} {rng.choice(WHEN)} to treat {rng.choice(ILLS)}."
    if t == 2: return f"{p} went to the {rng.choice(PLACES)} to buy {rng.choice(THINGS)} {rng.choice(EXTRA)}."
    if t == 3: return f"{p} asked the doctor about {rng.choice(ILLS)} and {rng.choice(DRUGS)}."
    if t == 4: return f"{p} is studying {rng.choice(TOPICS)} {rng.choice(EXTRA)}."
    if t == 5: return f"please {rng.choice(ACTS)} {rng.choice(EXTRA)}."
    if t == 6: return f"{p} will visit the {rng.choice(PLACES)} {rng.choice(EXTRA)}."
    if t == 7: return f"do you know where the {rng.choice(PLACES)} is {rng.choice(EXTRA)}?"
    return f"how long has {p} been waiting at the {rng.choice(PLACES)}?"

# context-dependent real-word pairs: gold word -> (wrong look-alike, templates using {W})
CONF = {
 "their": ("there", ["they love {W} new house", "the students forgot {W} books", "{W} teacher is very kind"]),
 "there": ("their", ["i want to go {W} next week", "{W} is a book on the table", "we will meet you {W}"]),
 "piece": ("peace", ["she ate a {W} of cake", "he wrote a {W} of music"]),
 "peace": ("piece", ["we all want {W} in the world", "the town enjoys {W} and quiet"]),
 "then": ("than", ["we ate lunch and {W} went home", "first read the page and {W} write the answer"]),
 "than": ("then", ["this book is better {W} that one", "she is taller {W} her brother"]),
 "effect": ("affect", ["the medicine has a strong {W} on sleep", "the new rule had a good {W}"]),
 "affect": ("effect", ["stress can {W} your health", "the weather may {W} the match"]),
 "weak": ("week", ["the patient felt {W} after the surgery", "he has a {W} heart"]),
 "week": ("weak", ["i will see the doctor next {W}", "the exam is this {W}"]),
 "quiet": ("quite", ["the library is very {W} today", "please keep the room {W}"]),
 "quite": ("quiet", ["the soup is {W} hot", "she was {W} tired after work"]),
 "hear": ("here", ["i can {W} the music from the hall", "do you {W} that noise"]),
 "here": ("hear", ["please come {W} and sit down", "the book is {W} on the desk"]),
 "whether": ("weather", ["i do not know {W} he will come", "she asked {W} it was safe"]),
 "weather": ("whether", ["the {W} is nice today", "i like the cold {W}"]),
 "from": ("form", ["the letter came {W} my uncle", "she walked home {W} school"]),
 "form": ("from", ["please fill the {W} today", "he signed the {W} yesterday"]),
 "lessen": ("lesson", ["this medicine can {W} the pain", "rest will {W} the fever"]),
 "lesson": ("lessen", ["the {W} was about health", "she missed the {W} on monday"]),
}
CONTRACTIONS = {"don't": "dont", "can't": "cant", "isn't": "isnt", "doesn't": "doesnt", "i'm": "im",
                "they're": "theyre", "won't": "wont", "didn't": "didnt"}
CONTR_FIX = {"don't": "i don't like the cold weather", "i'm": "i'm waiting for the doctor",
             "they're": "they're waiting outside the clinic", "can't": "i can't find my glasses",
             "isn't": "the pharmacy isn't open today", "doesn't": "the medicine doesn't work well",
             "won't": "she won't visit the clinic tomorrow", "didn't": "he didn't sleep last night"}

def conf_sentences():
    out = []
    for w, (wrong, temps) in CONF.items():
        for t in temps:
            for suf in [""] + EXTRA + WHEN:
                out.append((w, wrong, t + (" " + suf if suf else "") + "."))
    return out

def contr_sentences():
    out = []
    for c, ex in CONTR_FIX.items():
        for suf in EXTRA + WHEN:
            out.append((c, ex + " " + suf + "."))
    return out

# ---------- noise ----------
LETTERS = "abcdefghijklmnopqrstuvwxyz"
def typo(w, vocab):
    for _ in range(30):
        i, op = rng.randrange(len(w)), rng.choice(["del", "ins", "sub", "swap"])
        if op == "del": x = w[:i] + w[i+1:]
        elif op == "ins": x = w[:i] + rng.choice(LETTERS) + w[i:]
        elif op == "sub": x = w[:i] + rng.choice(LETTERS) + w[i+1:]
        else: x = w[:i] + w[i+1:i+2] + w[i:i+1] + w[i+2:] if i < len(w) - 1 else w
        if x not in vocab and x != w and len(x) > 1: return x
    return None

def cap(s):
    return s[0].upper() + s[1:]

def build():
    gen = set()
    while len(gen) < 7000: gen.add(general())
    gen = sorted(gen); rng.shuffle(gen)
    conf = conf_sentences(); rng.shuffle(conf)
    contr = contr_sentences(); rng.shuffle(contr)

    # reserve held-out sentences (never written to the corpus)
    n_test = {"non_word": 100, "word_splitting": 70, "word_merging": 70, "punctuation": 30}
    test_gen, dev_gen, train_gen = gen[:500], gen[500:700], gen[700:]
    test_conf, dev_conf, train_conf = conf[:70], conf[70:100], conf[100:]
    test_contr, dev_contr, train_contr = contr[:30], contr[30:40], contr[40:]

    train_lines = list(train_gen)
    for w, wrong, t in train_conf: train_lines.append(t.replace("{W}", w))
    for c, s in train_contr: train_lines.append(s)
    vocab = {x for l in train_lines for x in l.replace(".", "").replace("?", "").split()}
    train_lines = [cap(l) for l in train_lines]; rng.shuffle(train_lines)

    def make_rows(g, c, ct, counts):
        rows = []
        it = iter(g)
        for kind, n in counts.items():
            for _ in range(n):
                if kind == "non_word":
                    s = next(it); ws = s[:-1].split()
                    idx = [i for i, w in enumerate(ws) if len(w) >= 4]
                    i = rng.choice(idx); bad = typo(ws[i], vocab)
                    if bad: ws2 = ws[:]; ws2[i] = bad; rows.append((cap(" ".join(ws2) + s[-1]), cap(s), kind))
                elif kind == "word_splitting":
                    s = next(it); ws = s[:-1].split()
                    idx = [i for i, w in enumerate(ws) if len(w) >= 6]
                    if not idx: continue
                    i = rng.choice(idx); k = rng.randrange(2, len(ws[i]) - 1)
                    ws2 = ws[:i] + [ws[i][:k], ws[i][k:]] + ws[i+1:]
                    rows.append((cap(" ".join(ws2) + s[-1]), cap(s), kind))
                elif kind == "word_merging":
                    s = next(it); ws = s[:-1].split()
                    i = rng.randrange(len(ws) - 1); m = ws[i] + ws[i+1]
                    if m in vocab: continue
                    ws2 = ws[:i] + [m] + ws[i+2:]
                    rows.append((cap(" ".join(ws2) + s[-1]), cap(s), kind))
                elif kind == "punctuation":
                    if rng.random() < 0.5 and ct:
                        c0, s = ct.pop(); bad = s.replace(c0, TOK(c0), 1)
                        rows.append((cap(bad), cap(s), kind))
                    else:
                        s = next(it); rows.append((cap(s[:-1]), cap(s), kind))
        for w, wrong, t in c:
            rows.append((cap(t.replace("{W}", wrong)), cap(t.replace("{W}", w)), "real_word"))
        return rows

    return train_lines, make_rows, test_gen, dev_gen, test_conf, dev_conf, test_contr, dev_contr, n_test

def TOK(c): return CONTRACTIONS[c]

def main():
    train, make_rows, tg, dg, tc, dc, tct, dct, n_test = build()
    test = make_rows(tg, tc, tct, n_test)
    dev = make_rows(dg, dc, dct, {"non_word": 25, "word_splitting": 20, "word_merging": 20, "punctuation": 10})
    for name, rows in [("benchmark.csv", test), ("dev.csv", dev)]:
        rng.shuffle(rows)
        with open(HERE / name, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(["corrupted_text", "gold_correction", "error_type"]); w.writerows(rows)
    (HERE / "corpus.txt").write_text("\n".join(train) + "\n", encoding="utf8")
    print(f"corpus {len(train)} lines | test {len(test)} rows | dev {len(dev)} rows")

if __name__ == "__main__":
    main()
