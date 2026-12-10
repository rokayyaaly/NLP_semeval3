"""Train and export the small serving model (TF-IDF + logistic regression) for the Vercel deployment.

    python bonus/vercel/train_small_model.py [DATA_ROOT]     (DATA_ROOT holds SV/{usages,subtask2}.jsonl; default: data)

* Word-grouped 5-fold CV (unseen words, as in the paper) gives honest metrics and a cross-fitted threshold for the
  Codabench metric (positive-class F1 per word).
* The final model is refit on all labelled data and exported as JSON (vocabulary, idf, coefficients, threshold) to
  bonus/vercel/model/api/_model.json; serving uses pure Python (_features.py), checked here against sklearn.
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model" / "api"))
from _features import analyze, score  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data") / "SV"
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
us = {(u["word"], u["sentence_id"]): u for u in read(root / "usages.jsonl")}
rows = [dict(us[(l["word"], l["sentence_id"])], label=int(l["label"])) for l in read(root / "subtask2.jsonl")]
docs = [analyze(r["word"], r["text"], int(r["start"]), int(r["end"])) for r in rows]
y = np.array([r["label"] for r in rows]); words = np.array([r["word"] for r in rows])
print(f"{len(rows)} usages, {len(set(words))} words, positive rate {y.mean():.3f}")


def fit(idx):
    vec = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True, min_df=2)
    X = vec.fit_transform([docs[i] for i in idx])
    clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=5000).fit(X, y[idx])
    return vec, clf


def metric(idx, pred):
    return float(np.mean([f1_score(y[idx][words[idx] == w], pred[words[idx] == w], zero_division=0) for w in sorted(set(words[idx]))]))


# word-grouped CV (same fold assignment idea as the paper: 2 held-out words per fold)
ws = sorted(set(words)); rng = np.random.RandomState(42); rng.shuffle(ws)
folds = [ws[i::5] for i in range(5)]
oof = np.zeros(len(y))
for f in folds:
    te = np.isin(words, f); vec, clf = fit(np.where(~te)[0])
    oof[te] = clf.predict_proba(vec.transform([docs[i] for i in np.where(te)[0]]))[:, 1]
grid = np.round(np.arange(0.0, 0.96, 0.025), 3)
allidx = np.arange(len(y))
# cross-fitted global threshold: chosen on the other folds' words, applied to the held-out words
cf = np.zeros(len(y), dtype=int)
for f in folds:
    te = np.isin(words, f); tr = np.where(~te)[0]
    t = max(grid, key=lambda t: (round(metric(tr, (oof[tr] >= t).astype(int)), 6), -t))
    cf[te] = (oof[te] >= t).astype(int)
auc = np.mean([roc_auc_score(y[words == w], oof[words == w]) for w in ws if len(set(y[words == w])) == 2])
thr = float(max(grid, key=lambda t: (round(metric(allidx, (oof >= t).astype(int)), 6), -t)))
cv = {"F1_unseen_words_thr0.5": round(metric(allidx, (oof >= 0.5).astype(int)), 4),
      "F1_unseen_words_crossfit_threshold": round(metric(allidx, cf), 4),
      "F1_all_positive": round(metric(allidx, np.ones(len(y), dtype=int)), 4),
      "mean_word_AUC": round(float(auc), 4), "serving_threshold": thr}
print("word-grouped CV:", cv)

# final model on all data
vec, clf = fit(allidx)
vocab = {f: int(j) for f, j in vec.vocabulary_.items()}
model = {"name": "sensetrack-tfidf-lr-sv-v1", "threshold": thr, "intercept": float(clf.intercept_[0]),
         "vocab": vocab, "idf": [round(float(v), 6) for v in vec.idf_], "coef": [round(float(v), 6) for v in clf.coef_[0]],
         "cv": cv, "features": len(vocab), "trained_on": "SemEval-2027 Task 3 Subtask 2 dev data (SV, 1,983 usages)"}
out = HERE / "model" / "api" / "_model.json"
out.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

# parity check: pure-Python scorer == sklearn
sk = clf.predict_proba(vec.transform(docs[:300]))[:, 1]
py = np.array([score(model, r["word"], r["text"], int(r["start"]), int(r["end"])) for r in rows[:300]])
print(f"exported {out} ({out.stat().st_size / 1e6:.2f} MB, {len(vocab)} features) | max |sklearn - python| = {np.abs(sk - py).max():.2e}")
