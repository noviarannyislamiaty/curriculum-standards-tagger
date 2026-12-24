# Exam Question Tagger: Standards & Bloom Level

Automatic metadata for a K-12 item bank: each math or science question gets a **learning-objective code (top-k)**, a **Bloom's taxonomy level**, a **difficulty estimate**, confidence scores, and a **human-review flag**. A coverage report shows which objectives lack items at each Bloom level.

> Portfolio demo. The client, the objective framework and all questions are fictional or synthetic.

## Client problem

*Quillmark Learning Press* (a fictional K-12 publisher) holds thousands of grade 6–9 math and science questions collected over many years. The metadata is unreliable:

* in the synthetic bank that stands in for theirs, **37 %** of the `legacy_tag` values are blank, and only **28.6 %** map to the correct objective code. The rest are partial codes (`RP.2`), free text (`Gr7 percent`), or the wrong code;
* there are no Bloom levels, so editors can't build balanced tests;
* nobody knows which objectives are missing higher-order (Analyze / Evaluate / Create) items.

## Solution

| Component | Method |
|---|---|
| Learning-objective framework | `data/standards.json`, 40 original objectives for grades 6–9 math and science, written in plain words for this demo (codes such as `M7.RP.2`, `S8.PS.1`). It is not copied from any official standard. |
| Synthetic item bank | `qtagger/generate.py`, a seeded template generator. It writes 672 questions with ground-truth objective, Bloom level and difficulty, a messy `legacy_tag` column, 5 % adjacent-level Bloom label noise (to mimic annotators who disagree) and deliberate coverage gaps. |
| Objective tagger | A hybrid of two scorers. (1) A **one-vs-rest linear SVM** on word TF-IDF (1–2 grams), char n-grams, formula pseudo-tokens (`__percent__`, `__pi__`, `__unit_force__`, …) and keyword hits. (2) **Retrieval**: cosine similarity between the question and each objective's description and keywords. Retrieval also works for objectives that have no training items. The final score is `0.7·SVM + 0.3·retrieval`, and the top-k objectives are returned. |
| Bloom tagger | A verb lexicon, with earlier verbs weighted more, combined with logistic regression on TF-IDF plus the lexicon features (`0.75·LR + 0.25·lexicon`). |
| Difficulty | Multinomial logistic regression on readability and step-count features (Flesch-Kincaid estimate, number of numbers and operators, step cues, long-word share, lexicon Bloom index). Returns easy / medium / hard and a 0–1 score. |
| Review queue | An item is flagged when objective confidence < 0.45, the top-1/top-2 margin < 0.10, Bloom confidence < 0.55, or the SVM and retrieval disagree on the top objective. |
| Coverage gaps | An objective × Bloom matrix. A cell with fewer than 2 items counts as a gap. Output is a heatmap PNG and a CSV gap list. |
| Delivery | CLI, FastAPI service, and CSV / Excel export (sheets: Tags, ReviewQueue, CoverageMatrix, CoverageGaps, Standards). |
| LLM adapter | `qtagger/llm_adapter.py`. The default is an **offline, deterministic** backend. The OpenAI-compatible HTTP backend is an **untested sketch**: its network call has never been run. |

### Architecture

```
            data/standards.json (40 objectives)          data/questions.csv (672 synthetic items)
                       |                                              |
                       v                                              v
   +---------------- QuestionTagger.fit / .tag ----------------------------------+
   |  text.py: normalise -> formula tokens -> keyword hits -> readability feats  |
   |                                                                             |
   |  ObjectiveTagger:  LinearSVC (OvR) ---\                                     |
   |                                         >-- 0.7/0.3 blend --> top-k + conf  |
   |                    TF-IDF retrieval --/                                     |
   |  BloomTagger:      verb lexicon + LogisticRegression ----> level + conf     |
   |  DifficultyEstimator: readability/steps LR -------------> easy/med/hard     |
   |  ReviewPolicy:     thresholds + disagreement ------------> needs_review     |
   +-----------------------------------------------------------------------------+
          |                    |                       |                    |
        cli.py              api.py (FastAPI)      export.py (CSV/XLSX)   coverage.py (heatmap)
```

## How to run

Requires Python 3.13 with numpy, pandas, scikit-learn, scipy, matplotlib, fastapi, httpx, pydantic, openpyxl and pytest (see `requirements.txt`).

```bash
python3 -m pip install -r requirements.txt     # if needed
python3 -m pytest -q                            # run the tests
python3 -m qtagger.cli generate                 # regenerate data/ (seeded, identical output)
python3 -m qtagger.cli demo                     # evaluation + coverage + Excel report into outputs/, model into models/
python3 -m qtagger.cli tag "Find the slope of the line through (1, 2) and (3, 8)."
python3 -m qtagger.cli tag-file data/questions.csv --out outputs/tagged.csv --xlsx outputs/tagged.xlsx
python3 -m qtagger.cli coverage --min-items 2
uvicorn qtagger.api:app --port 8000             # POST /tag, POST /tag/batch, GET /standards, GET /health
```

The zip does not include the trained model (`models/tagger.pkl`), because pickles depend on library versions. The CLI and API retrain from `data/` in a few seconds when the model file is missing, or you can run `python3 -m qtagger.cli train`.

## Measured demo results

These come from `python3 -m qtagger.cli demo` (`outputs/metrics.json`). The split is stratified by objective: 504 training items and 168 held-out test items, seed 7.

| Metric (held-out) | Hybrid | Classifier only | Retrieval / lexicon only |
|---|---|---|---|
| Objective top-1 accuracy | **0.952** | 0.952 | 0.845 |
| Objective top-3 accuracy | **0.976** | 0.976 | 0.935 |
| Bloom macro-F1 | **0.856** (acc 0.863) | 0.867 | 0.705 (lexicon) |
| Difficulty accuracy (3 classes) | **0.702** (majority baseline 0.345; within one level 0.970) | | |

**Review queue:** 33.3 % of test items (56 of 168) were flagged. Objective accuracy was **1.000** on auto-accepted items and 0.857 on queued items, so the flags catch the uncertain items.

**Coverage:** 71 of 240 objective × Bloom cells hold fewer than 2 items, and 30 cells are empty. Filling them takes 101 new items. 36 of 40 objectives have at least one gap, mostly at Evaluate and Create.

**New questions not in the bank** (`outputs/demo_new_questions_tagged.csv`): 3 of 6 hand-written questions went to the review queue with very low confidence (≤ 0.08). One of them is a heat-conduction question that no objective in the framework covers, so that flag is correct. The other two had unreliable top picks: a smoothie-ratio problem that belongs to M6.RP.1 was tagged M8.SP.1, and a dripping-tap estimate was tagged S6.ES.1. This shows how far the model drops on wording it has not seen. The other 3 got sensible tags (negative-number game → M7.NS.1 / Create, slope critique → M8.F.1 / Evaluate, organelle → S7.LS.1 / Remember).

### Honest caveats

* **These numbers are inflated by synthetic, templated data.** Train and test questions come from the same templates and vocabulary, so ~95 % top-1 accuracy is an upper bound. Expect much lower accuracy on a real, varied bank until the model is retrained on the client's own reviewed items. The tests on new questions above already show this.
* On this data the hybrid blend did not beat the SVM alone on top-1 (both 0.952). Retrieval mainly helps with zero-shot coverage for objectives that have no training items, and as a second opinion that drives the review queue.
* The Bloom ceiling is below 1.0 on purpose: 5 % of labels were moved to an adjacent level. The "classifier only" Bloom F1 (0.867) is slightly higher than the hybrid (0.856), so the lexicon blend costs about 1 point of F1 here in exchange for being easier to explain.
* SVM "confidences" are temperature-softmaxed margins, **not calibrated probabilities**.
* Difficulty labels come from a synthetic formula (Bloom level, steps, grade, length, noise), not from real student response data such as IRT p-values.

## Outputs (all produced by running the code)

| File | Content |
|---|---|
| `outputs/coverage_heatmap.png` | Objective × Bloom item counts. Hatched red cells are gaps. |
| `outputs/bloom_confusion_matrix.png` | Bloom confusion matrix on the held-out set |
| `outputs/objective_confusion_matrix.png` | 40 × 40 objective confusion matrix (top-1) |
| `outputs/metrics.json`, `outputs/demo_summary.json` | All measured metrics |
| `outputs/test_predictions.csv` | Per-item predictions, confidences and review reasons |
| `outputs/quillmark_tagging_report.xlsx` | Excel report with Tags, ReviewQueue, CoverageMatrix, CoverageGaps and Standards sheets |
| `outputs/coverage_gaps.csv` | Gap list with the number of items needed per cell |
| `outputs/demo_new_questions_tagged.csv`, `outputs/cli_tag_example.json` | Tagging of questions outside the bank |

## What is tested / not tested

**Tested** (`python3 -m pytest -q`, 116 tests, all passing):
* Framework validation: code format, grade and subject consistency, duplicate codes, missing keywords. Also legacy-tag normalisation.
* The generator: determinism for a given seed, that the committed CSV matches the generator, label validity, coverage of every objective and Bloom level, and the noise rate.
* Text features: unicode normalisation, formula pseudo-tokens, keyword matrix, Bloom lexicon (including word boundaries), readability and step features.
* Models: probability shapes and sums, top-k ordering and clamping, obvious-item predictions, zero-shot retrieval on objective descriptions, errors on unfitted models and bad labels.
* Pipeline: review-policy rules, that a stricter policy queues more items, queue sorting and summary, and the save/load round trip.
* Evaluation: split disjointness, metric ranges, regression floors, hybrid ≥ retrieval-only, Bloom hybrid > lexicon-only, difficulty > majority baseline, and that auto-accepted items are at least as accurate as queued ones. Also that a perfect Bloom score is flagged as leakage.
* Coverage matrix, gaps and summary. PNG files are checked for valid headers. Excel sheets, header styling and row counts.
* FastAPI endpoints via `TestClient` (including validation errors), and the CLI commands `generate`, `coverage`, `tag` and `tag-file`.
* The LLM adapter's offline backend, prompt builder and JSON response parser (valid and invalid replies).

**Not tested:**
* `OpenAICompatibleBackend.tag_one`: the network call has never been run, and no API key was used.
* Accuracy on real, human-written exam items. All metrics come from synthetic data.
* `uvicorn` serving in a live process (the API is tested in-process only). Performance on banks of 100k+ items. How the chart PNGs look (only that the files are written).
* Multi-label items (questions that truly cover two objectives). Each question gets one ground-truth objective here.

## Project layout

```
qtagger/      framework_spec.py  generate.py  standards.py  text.py  models.py  pipeline.py
              coverage.py  evaluate.py  export.py  llm_adapter.py  api.py  cli.py  paths.py
data/         standards.json  questions.csv
outputs/      demo artefacts (PNGs, CSV, XLSX, JSON)
tests/        pytest suite
```
