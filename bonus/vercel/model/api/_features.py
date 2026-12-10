"""Feature extraction shared by training (train_small_model.py) and serving (index.py), so both are identical.

A usage is represented by word n-grams of a +-WINDOW character context around the target, plus target-form and lemma
features. Pure Python: no numpy/sklearn needed at serving time (small, fast serverless cold starts).
"""
import math
import re

WINDOW = 120
_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokens(s):
    return _TOKEN.findall(s.lower())


def analyze(word, text, start, end):
    left = tokens(text[max(0, start - WINDOW):start])
    right = tokens(text[end:end + WINDOW])
    target = text[start:end].lower()
    feats = [f"w={word.lower()}", f"t={target}", f"w={word.lower()}|t={target}"]
    feats += [f"u={t}" for t in left + right]                                    # context unigrams
    seq = left + ["<T>"] + right
    feats += [f"b={a}_{b}" for a, b in zip(seq, seq[1:])]                         # context bigrams (incl. target slot)
    feats += [f"l1={t}" for t in left[-2:]] + [f"r1={t}" for t in right[:2]]      # immediate neighbours
    return feats


def score(model, word, text, start, end):
    """Sublinear TF-IDF (l2-normalised) . coef + intercept -> sigmoid; equals sklearn's predict_proba."""
    counts = {}
    for f in analyze(word, text, start, end):
        j = model["vocab"].get(f)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    vec = {j: (1.0 + math.log(c)) * model["idf"][j] for j, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    z = model["intercept"] + sum(v / norm * model["coef"][j] for j, v in vec.items())
    return 1.0 / (1.0 + math.exp(-z))
