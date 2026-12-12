# Squid at SemEval-2027 Task 3, Subtask 2: Hypothesis-Driven Change Detection

NLP Final Project (Fall 2026), Faculty of Computers and Data Science, Alexandria University.
Team **Squid**: Lobna Khalifa, Sherifa Helmy, Jowayria Hamdy, Rokayya Aly.

**Best development-phase score on Codabench: 0.61.** It comes from zero-shot sense judgments by `Qwen2.5-14B-Instruct` with a threshold tuned on held-out words (notebook 02).

| Resource | Link |
|---|---|
| Code | this repository |
| Fine-tuned XLM-R model | https://huggingface.co/Rokayya/xlmr-semeval2027-task3-subtask2-sv |
| System paper (PDF, 5 pages) | [`paper/paper.pdf`](paper/paper.pdf) (LaTeX sources: [`paper/main.tex`](paper/main.tex)) |
| Bonus: cloud deployment and startup design (Dalala) | [`bonus/`](bonus/) |
| Bonus: live demo dashboard | https://sensetrack-dashboard.vercel.app |
| Bonus: design document (PDF) | [`bonus/design/design_document.pdf`](bonus/design/design_document.pdf) |

## The task

Each example has:
- a target word;
- a dated usage sentence, with the target span given by character offsets;
- a hypothesised sense definition.

Predict `1` if the usage expresses that sense, otherwise `0`.

**Data.** The released labelled data is Swedish (SV): 1,983 usages of 10 *development* words. The test set contains only unseen words: 40 new Swedish words plus English, Italian, Spanish, Dutch and Russian. Every model therefore has to generalise to new words, and all our main evaluations hold out whole words.

**Metric.** Codabench scores the **positive-class F1 per word**, averaged over the words of a language and then over languages. We established this by probing the leaderboard:
- an all-1 submission scores 0.47 on Codabench;
- per-word *macro* F1 would give that submission 0.236.

The task's GitHub [`evaluation.py`](https://github.com/ChangeIsKey/semeval2027-task3/blob/main/evaluation.py) uses `average="macro"`. Both notebooks have a single switch, `F1_AVERAGE` (default `"binary"`, the Codabench metric). Both also score every submission ZIP with a local replica of the official scorer before upload.

**Saved notebook outputs.** The outputs saved in notebook 01 come from one earlier Kaggle run, and that run is not on a single metric:
- **Parts I, III and IV** computed per-word macro F1.
- **Part II** computed positive-class F1.
- **Part V** has no saved outputs; its results are in `results/`.

The paper and this README use positive-class F1 throughout. The note at the top of notebook 01 gives the details. Re-running the notebook with its defaults recomputes everything under positive-class F1.

## Repository layout

```
notebooks/
  01_full_pipeline.ipynb     # Parts I-V: baselines, embeddings, XLM-R fine-tuning, temporal modelling, diagnostics
  02_llm_improvement.ipynb   # final system: zero-shot LLM yes/no scores + cross-fitted decision rule (with the outputs of the 0.61 run)
results/
  codabench_dev_submissions.csv   # every development-phase submission and its Codabench score
  llm_improvement_systems.csv     # notebook 02: all 31 candidate systems under word-grouped cross-fitting
  llm_improvement_per_word.csv    # notebook 02: per-word F1 of the selected system vs. all-1
  partV_unseen_word_cv.csv        # notebook 01, Part V: all systems under word-grouped CV (Codabench metric)
paper/                       # system paper: paper.pdf + LaTeX sources
bonus/                       # bonus: deployed API (gateway + model replicas), public dashboard, load tests, design document
requirements.txt
```

The task data is **not** included; the organisers' licence does not allow redistribution. See [Data](#data).

## Method

### Notebook 01: the team pipeline (one part per member)

| Part | Member | What it does |
|---|---|---|
| I | Lobna Khalifa | Data loading, joining and validation. Shared stratified 80/20 split (seed 42). Simple baselines: all-0, all-1, per-word majority. TF-IDF (word/char n-grams) with Logistic Regression and Linear SVM, plus feature ablations (context, target, definition, year). |
| II | Sherifa Helmy | Frozen multilingual embeddings (LaBSE, multilingual-E5 base/large): sentence, window, target-token and definition vectors, and their interactions. LR/SVM/MLP classifiers tuned with 3-fold CV. Leave-one-word-out generalisation test. |
| III | Jowayria Hamdy | `xlm-roberta-base` fine-tuned as a cross-encoder, with `<TGT> … </TGT>` marker tokens. Eight input formats compared, then a staged hyper-parameter search and a 3-seed final model. This model is the one released on the Hugging Face Hub. |
| IV | Rokayya Aly | Temporal modelling and optimisation under word-grouped 5-fold CV, where every word is unseen. Variants: year text, period token, class weighting, word-class weighting, oversampling. Cross-fitted post-processing: seed averaging, stacking, threshold tuning. Bootstrap CIs, error analysis and the submission writer. |
| V | team | Scoring diagnostics with a replica of the official scorer, and an ID-safe submission writer. Zero-shot NLI (`mDeBERTa-v3-base-xnli`) and reranker (`bge-reranker-v2-m3`) scores. Decision rules tuned for the Codabench metric. |

### Notebook 02: final system (zero-shot LLM sense judgments)

Part V showed that, on unseen words, none of the fine-tuned or embedding models ranks the usages of a word much better than chance. The best mean per-word AUC was 0.46–0.60. With rankings that weak, no system beat all-1 under the Codabench metric (see [`results/partV_unseen_word_cv.csv`](results/partV_unseen_word_cv.csv)).

Notebook 02 replaces the trained scorers with instruction-tuned LLMs, which are **never trained on the task data**:

1. **LLM scoring.** `Qwen2.5-7B-Instruct` and `Qwen2.5-14B-Instruct` run in 4-bit on a Kaggle T4. Each usage gets this prompt:
   > Text: "… [[target]] …"
   > Target word: "…" (dictionary form: …). Candidate meaning: "…"
   > Is the target word used with this meaning in the text? Answer with Yes or No only.

   The score is `log P(Yes) − log P(No)` at the first answer token. No text is generated.
2. **Candidate scores.** Each LLM alone, the LLM ensemble (mean of per-word z-scores), and the ensemble combined with the reranker and NLI scores from Part V.
3. **Decision rules:**
   - a fixed rule, `P(Yes) > P(No)`;
   - global and per-word thresholds;
   - per-word rank drop;
   - prevalence-gated rank drop;
   - **expected-F1 decoding.** Scores are calibrated into probabilities. Then, within each word, the top-*k* usages are labelled 1, where *k* maximises the expected F1 `2·Σtop-k q / (k + Σq)`. Positive rates differ widely between words (from 6% to 95%), and this rule adapts to each word.
4. **Honest selection.** Every rule parameter and calibration is fitted on held-out **words** only (word-grouped 5-fold cross-fitting). All-1 is always a candidate. The system with the best cross-fitted score is written to `submission_dev_LLM.zip`. For the test phase it is refitted on all development words and applied to the test words.

**Selected system:** Qwen2.5-14B-Instruct scores with one global threshold on `log P(Yes) − log P(No)`. The threshold is about −18 to −27 across folds, so a usage is labelled 0 only when the model is very sure the answer is "No". About 60% of usages get label 1.

## Results

### Codabench development phase (official scorer)

| Submission | System | Score |
|---|---|---|
| `submission_dev_DRYRUN.zip` | Part IV stacker, selected by macro F1 | 0.27 |
| `submission_dev_V2.zip` | Part IV per-word rank + threshold, selected by macro F1 | 0.31 |
| `submission_dev_ALL1.zip` | All-1 baseline | 0.47 |
| **`submission_dev_LLM.zip`** | **Zero-shot Qwen2.5 scores + cross-fitted decision rule (notebook 02)** | **0.61** |

The first two submissions were tuned for macro F1. That predicts many zeros, which the positive-class metric penalises. Finding the metric mismatch and then improving the per-word ranking are the two steps from 0.27 to 0.61.

### LLM system under word-grouped cross-fitting (notebook 02, Codabench metric)

Every number is for words that were held out when the rule was fitted.

| System | F1 on unseen words | Mean per-word AUC |
|---|---|---|
| **Qwen2.5-14B, global score threshold (selected)** | **0.6067** | 0.804 |
| Qwen2.5-14B, prevalence-gated rank drop | 0.5872 | 0.804 |
| LLM ensemble (7B + 14B), prevalence-gated rank drop | 0.5809 | 0.786 |
| LLM ensemble + reranker, expected-F1 decoding | 0.5734 | 0.741 |
| Qwen2.5-7B, global score threshold | 0.5105 | 0.700 |
| Qwen2.5-14B, `P(Yes) > P(No)` (no tuning) | 0.4861 | 0.804 |
| All-1 baseline | 0.4716 | 0.500 |
| Reranker / NLI (zero-shot), best rule | 0.4716 | 0.622 / 0.579 |

- **Replica check:** the official-scorer replica gives `submission_dev_LLM.zip` 0.6067. Codabench reported 0.61.
- **Breadth of the gain:** compared with all-1, the selected system improves 9 of the 10 words. The mean gain is +0.135 F1, with a word-bootstrap 95% CI of [0.018, 0.263]. The largest gains are *motiv* (0.31 → 0.86), *suga* (0.31 → 0.76) and *herre* (0.13 → 0.41).
- **Caveat:** the best of 31 candidates was chosen on only 10 words, so 0.61 is somewhat optimistic for the test words.

Full tables: [`results/llm_improvement_systems.csv`](results/llm_improvement_systems.csv) and [`results/llm_improvement_per_word.csv`](results/llm_improvement_per_word.csv).

### Word-grouped cross-validation (notebook 01, Part V, Codabench metric)

| System | F1 on unseen words | Mean per-word AUC |
|---|---|---|
| All-1 baseline | 0.4716 | 0.500 |
| Part IV final (per-word z-norm + threshold) | 0.4724 | 0.463 |
| Reranker + XLM-R, cross-fitted threshold | 0.4669 | 0.600 |
| XLM-R (Part IV), threshold 0.5 | 0.2499 | 0.463 |

The full table is in [`results/partV_unseen_word_cv.csv`](results/partV_unseen_word_cv.csv).

### Random split vs. unseen words

On the random 80/20 split (P1), the same words appear in training and validation. Scores there are much higher than on unseen words:

| Model | Random split (P1) | Unseen words |
|---|---|---|
| LaBSE target token + SVM | 0.697 | 0.223 (leave-one-word-out) |
| XLM-R, base configuration (V0, 2-seed mean) | 0.600 | 0.164 (word-grouped CV) |

All numbers are positive-class F1, as in the paper (Table 1 and Appendix C).

P1 numbers therefore measure memorisation of the 10 words, not the test condition. We report them only as an upper reference.

## Reproducing the results

### Data

Download the SemEval-2027 Task 3 train/dev data from the task page and arrange it like this:

```
<DATA_ROOT>/
  SV/
    definitions.jsonl   # {"word", "definition"}
    usages.jsonl        # {"word", "sentence_id", "text", "pos", "period_label", "start", "end", "year"}
    subtask2.jsonl      # {"word", "sentence_id", "label"}
  EN/ IT/ ES/ NL/ RU/   # optional; used automatically when present
```

Both notebooks search `/kaggle/input` recursively for these files. Outside Kaggle, set the environment variable `SEMEVAL_DATA_ROOT=<DATA_ROOT>`.

### Notebook 02: final system (about 2.5 hours on Kaggle T4 x2)

1. On Kaggle, import `notebooks/02_llm_improvement.ipynb` (File → Import Notebook).
2. Settings: Accelerator **GPU T4 x2**, Internet **On**.
3. Add Input: the data folder above.
   - *Optional:* the output of a notebook 01 run, so the NLI and reranker scores are reused. Otherwise they are recomputed.
4. **Run All.** The outputs go to `improvement_outputs/`:
   - `submission_dev_LLM.zip`, for upload to Codabench;
   - `improvement_systems.csv`, the full candidate table;
   - `improvement_summary.json`;
   - the cached LLM scores.
5. **Test phase:** set `TEST_ROOT` in the configuration cell to the test data folder and run again. This writes `submission_test_LLM.zip`.
   - The dev LLM scores are cached in `llm_scores_*_dev.csv`. Attach the previous run's output, and only the test usages are scored.
   - In our run, scoring the 1,983 dev usages took 41 minutes with the 7B model and 84 minutes with the 14B model.
   - Set `LLM_MODELS` to only `qwen14b` to roughly halve the time; the 14B model is the one selected.

### Notebook 01: full team pipeline (about 7–9 hours on one T4)

1. Import `notebooks/01_full_pipeline.ipynb`. Use **GPU T4**, Internet **On**, and attach the data.
2. **Run All.** Transformer runs are cached on disk, so a restarted session resumes where it stopped. For a 10–20 minute smoke test, first set `QUICK_RUN = True` in the Part III and Part IV config cells.
3. **Optional publishing:** add the Kaggle Secrets `HF_TOKEN` (Write access) and `GH_TOKEN` (Contents: read and write). The last cells then upload the model to the Hugging Face Hub and push the result tables. Without the secrets those cells are skipped.

### Local run (CUDA GPU)

```bash
git clone https://github.com/rokayyaaly/NLP_semeval3.git && cd NLP_semeval3
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA version
pip install -r requirements.txt
export SEMEVAL_DATA_ROOT=/path/to/DATA_ROOT            # PowerShell: $env:SEMEVAL_DATA_ROOT="D:\path\to\DATA_ROOT"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/02_llm_improvement.ipynb
```

### Seeds and determinism

- **Shared split:** `SEED = 42`, 20% validation, stratified by language × word × label.
- **Word-grouped CV:** 5 folds with fold seed 42.
  - XLM-R training seeds are 42 and 43 (Part IV), and 42/43/44 (Part III).
  - Notebook 02 uses the same fold seed for all cross-fitting.
- **LLM scoring** is deterministic: a single forward pass, no sampling.
- **GPU nondeterminism:** fp16 training on GPU is not bit-exact. Single fine-tuning runs can vary by about ±0.02–0.05 F1, so comparisons are reported as means over seeds.

### Submission format

A ZIP whose root holds one `{LANG}_subtask2.jsonl` per language. Each line is `{"word": str, "sentence_id": str, "label": 0|1}`. `sentence_id` is copied verbatim from `usages.jsonl`, because the official scorer rejects any unknown or missing ID.

## Using the released XLM-R model

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

repo = "Rokayya/xlmr-semeval2027-task3-subtask2-sv"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()
text = "Hon målade ett <TGT> motiv </TGT> från skärgården."   # target span wrapped in <TGT> ... </TGT>
with torch.no_grad():
    p = model(**tok(text, return_tensors="pt")).logits.softmax(-1)[0, 1].item()
print(f"P(usage expresses the hypothesised sense) = {p:.3f}")
```

## Fixes and changes during the project

- **Metric:** all model selection now uses the metric that Codabench actually scores (positive-class F1). It was macro F1 before, which explains the first leaderboard scores of 0.27 and 0.31.
- **Exact IDs:** JSONL files are read with the `json` module, so string `sentence_id`s are never converted to numbers. Submissions copy IDs verbatim and are checked against the raw files with a scorer replica.
- **Year regex (Part I):** `r"(18|19|20)\\d{2}"` never matched, so `year` was empty for every row. It is now `\d`, and the same bug in the whitespace regex is fixed.
- **Part II metric:** Part II now uses the same per-word metric as the other parts.
- **Removed numbers:** hard-coded comparison numbers from an earlier run are gone.
- **Released model:** the final XLM-R checkpoint is exported to the Hugging Face Hub instead of being deleted.
- **Portability:** Kaggle-only paths fall back to local folders (`SEMEVAL_DATA_ROOT`). The publish cells read tokens only from Kaggle Secrets and are non-fatal.
- **New system:** zero-shot LLM scoring with cross-fitted decision rules (notebook 02) raised the development score from 0.47 (all-1) to 0.61.

## Author contributions

| Member | Contribution |
|---|---|
| Lobna Khalifa | Data pipeline, shared split, simple baselines, TF-IDF systems and feature ablations (Part I) |
| Sherifa Helmy | Frozen multilingual embedding systems, interaction features, classifiers, leave-one-word-out study (Part II) |
| Jowayria Hamdy | XLM-R cross-encoder fine-tuning, input-format ablation, hyper-parameter search, released model (Part III) |
| Rokayya Aly | Temporal modelling, imbalance handling, word-grouped CV, cross-fitted optimisation, submission writer, scoring diagnostics and LLM system (Parts IV–V, notebook 02) |

All members took part in writing the paper and preparing the presentation.

## External resources

- **Models:**
  - `xlm-roberta-base` (Conneau et al., 2020)
  - `sentence-transformers/LaBSE` (Feng et al., 2022)
  - `intfloat/multilingual-e5-base` and `intfloat/multilingual-e5-large` (Wang et al., 2022)
  - `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`
  - `BAAI/bge-reranker-v2-m3`
  - `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-14B-Instruct` (Qwen Team, 2024), loaded as 4-bit `unsloth/*-bnb-4bit` copies
- **Libraries:** Hugging Face Transformers, PyTorch, scikit-learn, sentence-transformers, bitsandbytes.
- **Data:** SemEval-2027 Task 3 train/dev data, from the task organisers. No test labels were used.

## Declaration of AI assistance

- **Coding:** we used AI coding assistants (including Claude) for implementation support, debugging, refactoring, and preparing this repository (README, requirements, model card).
- **Writing:** we used AI assistants for text editing.
- **Responsibility:** the authors checked all experiments, code, metrics and claims, and take full responsibility for them.
