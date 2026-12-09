# Squid at SemEval-2027 Task 3, Subtask 2: Hypothesis-Driven Change Detection

NLP Final Project (Fall 2026), Faculty of Computers and Data Science, Alexandria University.

**Task.** You get a target word, a dated usage sentence with the target span marked, and a hypothesized sense definition. Predict whether the usage expresses that sense: label `1` if it does, `0` if it does not.

**Official metric.** Codabench scores **positive-class F1 per word** (sklearn's default `average="binary"`), averaged over the words of a language, then over languages.
- **Evidence:** on the development phase, an all-1 submission scores **0.47**. Under macro F1 it would score 0.236.
- **The GitHub scorer differs:** the task's GitHub [`evaluation.py`](https://github.com/ChangeIsKey/semeval2027-task3/blob/main/evaluation.py) uses `average="macro"`, but it cannot run on Codabench's Python 3.7 image.
- **In the notebook:** one switch, `F1_AVERAGE` in Part I's config (default `"binary"`), controls every metric. Part V reports both variants.

| Resource | Link |
|---|---|
| Code (this repo) | https://github.com/rokayyaaly/NLP_semeval3 |
| Fine-tuned model | https://huggingface.co/Rokayya/xlmr-semeval2027-task3-subtask2-sv |
| Paper (ACL/SemEval template) | [`paper/main.tex`](paper/main.tex) |
| Assignment and bonus specs | [`docs/`](docs/) |

---

## Repository layout

```
final-nlp-project-2.ipynb   # the whole system: Parts I-IV (one part per team member), run top to bottom
requirements.txt            # Python dependencies
paper/                      # LaTeX sources of the system paper (main.tex, custom.bib, acl.sty, acl_natbib.bst)
docs/                       # assignment PDF and bonus (cloud deployment) PDF
results/                    # small CSV/JSON/TeX result files exported from the final run
```

## Method overview

| Part | Member | What it does | Main outputs |
|---|---|---|---|
| I | Lobna Khalifa | Data loading, joining and validation of `definitions`/`usages`/`subtask2`. Stratified 80/20 split (seed 42) shared by the whole team. Simple baselines (all-0, all-1, per-word majority). TF-IDF (word/char n-grams) + Logistic Regression / Linear SVM, with feature ablations (context, target, definition, year) | `member1_outputs/train.csv`, `validation.csv`, `all_baseline_comparisons.csv` |
| II | Sherifa Helmy | Frozen multilingual sentence embeddings (`sentence-transformers/LaBSE`, `intfloat/multilingual-e5-base`, `intfloat/multilingual-e5-large`). Sentence, window, target-token and definition embeddings and their interactions. LR / SVM / MLP classifiers tuned with 3-fold CV. Leave-one-word-out (LOWO) generalisation test | `member1_outputs/member2_*.csv` |
| III | Jowayria Hamdy | Fine-tuning `xlm-roberta-base` as a cross-encoder with `<TGT> … </TGT>` special tokens. Eight controlled input formats (F1-F8), then a staged LR × batch-size and max-length × epochs search, then a final config run over 3 seeds. Exports the released model | `member3_outputs/*`, `xlmr_final/` |
| IV | Rokayya Aly | Temporal modeling and optimisation under word-grouped 5-fold CV (unseen words, "P2"). Variants V0-V7: year text, period token, class weighting, word-class weighting, oversampling, combinations. Cross-fitted post-processing (seed averaging, ensembling, temporal smoothing, semantic+temporal stacker, threshold tuning). Bootstrap CIs, error analysis, submission writer/validator | `member4_outputs/*`, `submission_dev_DRYRUN.zip` |

### Part V: scoring diagnostics and zero-shot definition matching

The test set contains only **new** target words: 40 new Swedish words plus five other languages. The 10 released Swedish words are development words.

Part V does three things:
- **Diagnostics.** It checks why the development leaderboard scored our dry-run at 0.27 against 0.43 locally. It scores the submitted ZIP with a replica of the [official scorer](https://github.com/ChangeIsKey/semeval2027-task3/blob/main/evaluation.py) (per-word `f1_score(average='macro')`, mean over words, then mean over the languages submitted) and compares IDs and labels with the raw files.
- **ID-safe writer.** It writes submissions that copy every `sentence_id` verbatim from `usages.jsonl`.
- **Zero-shot scorers.** It adds two models that were never trained on these words: a multilingual NLI model (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`) and a cross-lingual reranker (`BAAI/bge-reranker-v2-m3`). Their scores are combined with Part IV's XLM-R probabilities in a stacker that is cross-fitted over held-out words.

The best system by out-of-fold macro F1 on unseen words is written to `member4_outputs/partV/`:
- `submission_dev_V2.zip`, for the development phase;
- `submission_test_V2.zip`, for the evaluation phase when `TEST_ROOT` is set;
- `submission_dev_ALL1.zip`, the all-1 baseline.

## Results

All scores below are from the previous run and use per-word **macro** F1; they will be replaced after the rerun with the Codabench metric (positive-class F1) on Swedish (SV), the only labelled language in the released train/dev data (1,983 usages, 10 words).

- **P1** = random stratified 80/20 split. Validation words also appear in training, so P1 is optimistic.
- **P2** = word-grouped 5-fold CV, so every word is unseen at prediction time.

| System | Protocol | Macro F1 |
|---|---|---|
| All-1 baseline | P2 (all data) | 0.2358 |
| Best TF-IDF (SVM, context+target, word n-grams) | P1 | 0.6079 |
| Best frozen embedding (LaBSE target token + SVM) | P1 | 0.7269 |
| XLM-R final (F1_sent_marked, 3 seeds, seed-averaged probabilities) | P1 | 0.7009 |
| XLM-R V0 base | P2 | 0.3102 |
| XLM-R V5 oversampling (best single variant) | P2 | 0.3659 |
| **Final system: S8 hybrid stacker on V5** | P2 | **0.4323** |

> These numbers come from the last full Kaggle run. After the bug fixes below, the notebook is being re-run, and this table, `results/` and the paper will be updated from that run's outputs. **Official leaderboard:** the test data is released on 22 Jan 2027. The test-set result will be added after submission.

## Reproducing the results

### Data

The SemEval-2027 Task 3 train/dev data is not redistributed in this repo (organisers' licence). Download it from the task page and arrange it like this:

```
<DATA_ROOT>/
  SV/
    definitions.jsonl   # {"word", "definition"}
    usages.jsonl        # {"word", "sentence_id", "text", "pos", "period_label", "start", "end", "year"}
    subtask2.jsonl      # {"word", "sentence_id", "label"}
  EN/ IT/ ES/ NL/ RU/   # optional, used automatically when present
```

### Option A: Kaggle (the environment used for the reported numbers)

1. Create a Kaggle notebook and import `final-nlp-project-2.ipynb` (File → Import Notebook).
2. **Settings:** Accelerator = **GPU T4 x1**, Internet = **On** (needed to download `xlm-roberta-base`, LaBSE and mE5 from the Hugging Face Hub).
3. **Add Input:** attach the dataset containing the language folders above. The notebook searches `/kaggle/input` recursively for `usages.jsonl`, so no path needs to be edited.
4. *(Optional, for publishing)* Under **Add-ons → Secrets**, add `HF_TOKEN` (a Hugging Face token with Write access) and `GH_TOKEN` (a GitHub fine-grained token with Contents: Read and write on this repo), and switch both on for the notebook. The **Publish** cells at the end then upload the model to the Hugging Face Hub and push the result tables to `results/` in this repo. Without the secrets those cells are skipped.
5. **Run All.** A full run takes about 7-9 hours on one T4. Every transformer run in Parts III and IV is cached on disk, so a restarted session resumes where it stopped. To check the pipeline end to end, first set `QUICK_RUN = True` in the Part III and Part IV config cells; this smoke test takes about 10-20 minutes.
6. If you did not use the publish secrets, download these from `/kaggle/working`:
   - `experiment_outputs.zip` (all result tables)
   - `xlmr_final.zip` (the released model)
   - `member4_outputs/submission_dev_DRYRUN.zip`

### Option B: Local machine (Linux/Windows, CUDA GPU with at least 8 GB recommended)

```bash
git clone https://github.com/rokayyaaly/NLP_semeval3.git
cd NLP_semeval3
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick the build for your CUDA version
pip install -r requirements.txt

export SEMEVAL_DATA_ROOT=/path/to/DATA_ROOT     # Windows PowerShell: $env:SEMEVAL_DATA_ROOT="D:\path\to\DATA_ROOT"
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 final-nlp-project-2.ipynb
```

Outside Kaggle, outputs are written to `./member1_outputs`, `./member3_outputs`, `./member4_outputs` and `./xlmr_final` next to the notebook.

### Seeds and determinism

- **Data split:** `SEED = 42`, `VALIDATION_SIZE = 0.20`, stratified by language × word × label. Parts I-IV all use the same split.
- **Part II:** 3-fold `StratifiedKFold(random_state=42)`.
- **Part III:** format search on seeds 42/43/44, hyper-parameter search on 42/43, final runs on 42/43/44. `torch.backends.cudnn.deterministic = True`.
- **Part IV:** word-grouped 5-fold CV with fold seed 42, training seeds 42/43.
- **GPU nondeterminism:** fp16/AMP on GPU is not bit-exact. The same seed can vary by about ±0.02-0.05 F1 on single runs. This is why every comparison is reported as a mean over seeds.

### Producing a test submission

When the official test data is released:

1. Put the test language folders (with `definitions.jsonl` and `usages.jsonl`) under some folder.
2. Set `TEST_ROOT` to that folder in the Part IV config cell, then re-run Part IV.

The final S8 system is refit on all labelled data, and `write_submission()` writes `submission.zip`. Its root contains one `{LANG}_subtask2.jsonl` file per language, each row being `{"word": str, "sentence_id": str, "label": 0|1}`. `validate_submission()` checks the layout before you upload it to the leaderboard.

## Using the released model

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

repo = "Rokayya/xlmr-semeval2027-task3-subtask2-sv"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

# Input format F1_sent_marked: the sentence with the target span wrapped in <TGT> ... </TGT>
text = "Hon målade ett <TGT> motiv </TGT> från skärgården."
with torch.no_grad():
    p = model(**tok(text, return_tensors="pt")).logits.softmax(-1)[0, 1].item()
print(f"P(usage expresses the hypothesized sense) = {p:.3f}")
```

## Fixes in this version of the notebook

- **Year extraction regex (Part I):** `r"(18|19|20)\\d{2}"` never matched, so `year` was NaN for every row and the "+year" TF-IDF ablations never saw a year. It is now `\d`. The same bug in the whitespace normalisation regex is also fixed.
- **Part II metric:** model selection and the LOWO evaluation used positive-class F1. They now use the official per-word macro F1, like the other parts.
- **Removed hard-coded numbers** from an earlier run (0.4724 / 0.4843).
- **Released model kept:** the final XLM-R checkpoint is now exported to `xlmr_final/` (with `semeval_release_info.json`) instead of being deleted.
- **Exact `sentence_id`s (safety measure):** all JSONL files are now read with the `json` module. `pd.read_json` can turn string IDs such as `"0012"` into numbers, and the official scorer rejects a submission with any unknown or missing ID. Part V's writer copies IDs verbatim from `usages.jsonl`.
- **Housekeeping:**
  - added the missing `FileLink` import;
  - removed a duplicate section header;
  - Kaggle-only paths now fall back to local folders;
  - `SEMEVAL_DATA_ROOT` environment variable support.

## Author contributions

| Member | Contribution |
|---|---|
| Lobna Khalifa | Data pipeline (loading, joining, validation, shared train/validation split), simple baselines, TF-IDF + linear-model systems and their feature ablations (Part I) |
| Sherifa Helmy | Frozen multilingual embedding systems (LaBSE, mE5-base/large), representation and interaction features, LR/SVM/MLP classifiers, leave-one-word-out generalisation study (Part II) |
| Jowayria Hamdy | XLM-R cross-encoder fine-tuning: target-marker special tokens, input-format ablation (F1-F8), staged hyper-parameter search, multi-seed final model and inference function (Part III) |
| Rokayya Aly | Temporal modeling (year/period inputs), imbalance handling (class/word-class weighting, oversampling), word-grouped CV protocol, cross-fitted optimisation pipeline (seed averaging, stacker, thresholding), submission writer (Part IV) |

All members took part in writing the paper and preparing the presentation.

## External resources (cited in the paper)

- **Models:**
  - XLM-RoBERTa: `xlm-roberta-base` (Conneau et al., 2020)
  - LaBSE: `sentence-transformers/LaBSE` (Feng et al., 2022)
  - multilingual-E5: `intfloat/multilingual-e5-base` and `intfloat/multilingual-e5-large` (Wang et al., 2022)
- **Libraries:**
  - Hugging Face Transformers (Wolf et al., 2020)
  - PyTorch (Paszke et al., 2019)
  - scikit-learn (Pedregosa et al., 2011)
  - sentence-transformers
- **Data:** SemEval-2027 Task 3 train/dev data (task organisers). Test labels were never used.

## Declaration of AI assistance

- **Coding:** we used AI coding assistants (including Claude) for implementation support, debugging and refactoring the notebook, and for preparing this repository (README, requirements, Hugging Face model card and upload).
- **Writing:** we used AI writing assistants for text editing.
- **Responsibility:** the authors checked all experiments, code, metrics and scientific claims, and take full responsibility for them.
