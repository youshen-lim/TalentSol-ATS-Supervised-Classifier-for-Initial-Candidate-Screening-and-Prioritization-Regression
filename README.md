# TalentSol - Applicant Tracking System Learning Project (Machine Learning Component)

This repository contains the machine learning component of the TalentSol project. It studies whether a logistic regression model can help prioritize applicants for a job role, using a public Kaggle recruitment dataset. It is a learning project. TalentSol is not deployed for real hiring.

> **Current version: v3.0.0 (December 2026), a research release. Do not use this model for real hiring decisions.**
> On 2,001 held-out rows the saved model had a ROC AUC of 0.528, where 0.5 is chance. That is close to chance and is not evidence of practical usefulness. The higher v1 headline scores were computed on fitted rows, so they are optimistically biased and are not held-out performance estimates. See [Results](#results) and [Why the numbers dropped](#why-the-numbers-dropped).

## Versions

| Version | What it is | Where |
|---|---|---|
| **v3.0.0**, December 2026 | This page. Held-out test, no protected attributes as scoring inputs, group fairness audit | `main` |
| **v1.0**, snapshot from November 2026; tag added December 23, 2026 | The original notebook, model and data, with a corrected README | Tag [`v1.0`](https://github.com/youshen-lim/TalentSol-ATS-Supervised-Classifier-for-Initial-Candidate-Screening-and-Prioritization-Regression/tree/v1.0). Its README is kept word for word in [docs/v1.0/README.md](docs/v1.0/README.md) |
| "v2.0.0", July 4, 2025 | An earlier version of the v1 notebook, which also used Race as a scoring input. Despite its number, it is older than v1.0 | Release tag `AI/ML` |

The version names are out of order for a historical reason. The July 4, 2025 release was titled "v2.0.0". The notebook was then revised on July 21, 2025 to stop using Race as a scoring input, and the `v1.0` tag was added later to mark that revised notebook with its audited README. On this page, "v1" means the notebook at tag `v1.0`. The new version is v3.0.0 because v2.0.0 was already taken and because the model's inputs changed, so v1 code cannot use it.

Every change from v1, with the reason for it, is in [CHANGELOG.md](CHANGELOG.md).

## What changed, in short

| | v1 | v3.0.0 | Why |
|---|---|---|---|
| Scoring inputs | Resume, Job Description, Job Roles, **Ethnicity** | Resume, Job Description, Job Roles | A screening model must not score people on a protected characteristic |
| Test data | None. Five of six models were scored on their own training rows | 2,001 held-out rows, split before any modeling | Scores on training rows are too optimistic |
| Class balance | "Best Match" rows oversampled before cross validation | No oversampling before the split | Copies of a row fell in both the training and validation folds |
| Models | Six TF-IDF, Word2Vec and hybrid configurations | One TF-IDF family: a baseline and two ways of balancing Gender against the label | One question answered properly instead of six that could not be compared |
| Model choice | Best precision, F1 and ROC AUC at about 70% recall, mostly on training rows, then simplicity | A rule written down before any result | Prevents choosing by hindsight |
| Fairness | Not tested | Selection rates and true positive rates by Ethnicity, Race, Gender and age band | Evidence instead of a statement |

## Dataset

The project uses `job_applicant_dataset.csv` from Kaggle: [Recruitment Dataset](https://www.kaggle.com/datasets/surendra365/recruitement-dataset). It has 10,000 rows, 48.5% of them labeled "Best Match".

- Kaggle describes it as "compiled from synthetic and publicly available job application data". I did not verify where each row came from or how the "Best Match" labels were made.
- Kaggle lists the license as "Database: Open Database, Contents: Database Contents".
- The dataset is not included here. The run used the file with SHA-256 `c2da2d07db70ef1e2ce71a838acb2eff5060132d01922ecfdc1bfbae83680c05`.
- The label differs strongly by Gender: 35.4% of Female rows and 61.3% of Male rows are labeled "Best Match".

## Metric of choice: recall

Recall is the share of real "Best Match" applicants the model selects. It is the priority metric, because missing a suitable applicant is the costlier mistake at first screening. The target is at least 70%, the same as in v1.

Recall is used to set the cut-off, not to pick the settings, because selecting everyone would give 100% recall. Precision, selection rate and ROC AUC are therefore reported beside it.

## How it works

1. **Split first.** Rows with identical model inputs are grouped, and a group never crosses the split: 7,999 rows for training and 2,001 for the test.
2. **Features.** TF-IDF on the job description and the resume (up to 2,000 terms each), each scaled separately, plus one hot encoded Job Roles.
3. **Search.** 42 settings of regularization strength, L1 or L2 penalty, and n-gram range, with 5-fold grouped cross validation on training rows only, choosing by average precision.
4. **Two balancing methods.** Inside each training fold, *reweighting* gives each Gender equal total weight on each label. *Resampling* aims for the same balance by repeating and dropping rows. Gender is used only for this step. It is never a scoring input.
5. **Rule set in advance.** Reweighting is the default. Resampling replaces it only if it wins by a set margin, with a significant test, on a selection part of the training data.
6. **Threshold.** The cut-off is the highest score that reaches 70% recall on out-of-fold training predictions.
7. **Test once.** The test rows confirm the choice. They never change it.

## Results

Test split, 2,001 rows, 48.7% of them "Best Match", each model at its own threshold:

| | Baseline | **Reweighted (saved model)** | Resampled |
|---|---|---|---|
| **Recall** (target 0.70) [95% interval] | 0.711 [0.682, 0.741] | **0.743 [0.715, 0.768]** | 0.668 [0.640, 0.698] |
| Recall expected from picking the same share at random | 0.676 | **0.722** | 0.652 |
| ROC AUC (0.5 = chance) | 0.540 | **0.528** | 0.530 |
| Average precision (0.487 = chance) | 0.503 | **0.495** | 0.498 |
| Precision | 0.512 | **0.501** | 0.499 |
| Specificity | 0.357 | **0.298** | 0.364 |
| F1 | 0.596 | **0.599** | 0.572 |
| Share of applicants selected | 67.6% | **72.2%** | 65.2% |

- **The saved model meets the recall target but adds very little.** It finds 74.3% of "Best Match" applicants by selecting 72.2% of everyone. Picking 72.2% at random would find about 72.2% of them, so the gain is about 2 percentage points. Of the applicants it selects, 50.1% are "Best Match", against 48.7% if applicants were picked at random. Selecting everyone would give a higher F1 (0.655).
- **Reweighting was chosen by default, not because it won.** Resampling did not meet either condition of the rule.
- **Reweighting was not better than the baseline.** Its recall was not significantly higher, its specificity was significantly lower (Holm-adjusted p = 0.007), and the Gender gap was about the same.
- **The cut-off is fragile.** 85% of test rows score within 0.02 of the threshold, so small score changes can flip many decisions. The scores are not calibrated probabilities. Treat them only as rankings.

### Why the numbers dropped

| | v1, Optimized TF-IDF | v3.0.0, saved model |
|---|---|---|
| ROC AUC | 0.735 | 0.528 |
| Scored on | The same oversampled rows the model was fit on | 2,001 rows kept out of training |
| Used Ethnicity as an input | Yes | No |

These two numbers measure different things, so they do not show that the model became worse. The v1 score was computed on the oversampled rows used to fit the model, so it does not estimate performance on new rows. v1's own 5-fold cross validation gave 0.60, and that was optimistic too, because copies of a row fell in both the training and validation folds. The v1 results table is kept in the [v1 README](docs/v1.0/README.md#results).

## Fairness

I audited the test split by Ethnicity (21 groups), Race (3), Gender (2) and age band (4). For the saved model:

| Attribute | Selection rate ratio, lowest ÷ highest [95% interval] | p | TPR gap, highest − lowest [95% interval] | p |
|---|---|---|---|---|
| Ethnicity | 0.804 [0.577, 1.126] | 0.706 | 0.240 [-0.068, 0.547] | 0.552 |
| Race | 0.930 [0.860, 1.006] | 0.079 | 0.070 [-0.007, 0.146] | 0.101 |
| Gender | 0.977 [0.924, 1.032] | 0.402 | 0.070 [0.014, 0.125] | 0.020 |
| Age band | 0.955 [0.859, 1.061] | 0.672 | 0.029 [-0.071, 0.129] | 0.896 |

TPR (true positive rate) is the share of real "Best Match" applicants the model selects.

- **None of the eight tests passes the adjusted cut-off of 0.05 / 8 = 0.00625. That does not show the model is fair.** Some groups are small and the tests have limited power, so real gaps can be missed.
- **Gender needs the most attention.** The model finds 70.0% of Female and 76.9% of Male "Best Match" applicants.
- **Resampling had a larger Gender gap (0.174) with the main random seed.** Four other seeds gave 0.053 to 0.109, so the size depends on the seed.
- **Age can be partly recovered from the text.** A simple probe guessed the age band with 49.9% balanced accuracy, against 25% by chance. Leaving a column out does not remove its signal. The same probe was at chance for Ethnicity, Race and Gender, which does not prove there is no signal.
- **Gender was used in training,** to compute the balancing weights, and the legal status of that step in hiring is unresolved. It would need legal advice before any real use.

These figures can be checked. Join `row_index` in the run output file `predictions/arms_test.csv` to the zero-based row position in the Kaggle CSV. Doing this with the notebook's own functions reproduced every value in the fairness summary tables for all three models.

## Files

| File | What it is |
|---|---|
| `TalentSol_Supervised_Classifier_for_Initial_Candidate_Screening_Public.ipynb` | The executed notebook, exactly as run on Google Colab |
| `model/lr_talentsol_logreg_no_protected_attributes.joblib` | The saved pipeline (reweighted). The file name refers to its scoring inputs |
| `model/lr_decision_threshold.json` | The threshold, with the SHA-256 of the model it belongs to |
| `model/lr_model_card.json` | The full record of settings, evidence, results and limits |
| `CHANGELOG.md` | Every change from v1, with reasons |
| `docs/v1.0/README.md` | The v1 README, unchanged |

The complete run output is kept out of `main` and belongs to the v3.0.0 GitHub release. If that release is not yet on the [releases page](https://github.com/youshen-lim/TalentSol-ATS-Supervised-Classifier-for-Initial-Candidate-Screening-and-Prioritization-Regression/releases), it is still being prepared. The output contains predictions, search results, fairness tables, figures, the baseline model and a manifest with a SHA-256 for every generated artifact.

## Using the saved model

For study only. Install `requirements.txt`, and only load joblib files you trust.

```python
import json, joblib, pandas as pd

model = joblib.load("model/lr_talentsol_logreg_no_protected_attributes.joblib")
threshold = json.load(open("model/lr_decision_threshold.json"))["threshold"]

applicants = pd.DataFrame([{"Job Description": "...", "Resume": "...", "Job Roles": "Data Scientist"}])
score = model.predict_proba(applicants)[:, 1]
best_match = score >= threshold
```

Do not call `model.predict()`. It uses 0.5 instead of the saved threshold. In v1 the prediction script was a cell in the notebook, needed an Ethnicity column and had the threshold typed into the code.

## Running the notebook

Open it in Google Colab. No GPU or TPU is needed. Put the CSV in `MyDrive/TalentSol/` or upload it when asked. Set `FAST_MODE = True` for a quick check. The full run took 13 minutes. That run was on a Colab v6e-1 TPU runtime with High-RAM, but the code did not use the TPU. I have not timed a standard CPU runtime.

## Limitations

- **Performance is close to chance.** The results do not show practical usefulness.
- **One dataset, partly synthetic.** Results may not carry over to real applicants. The label's meaning is not verified.
- **One split.** A different random split would give somewhat different numbers.
- **The test rows were also used for the fairness audit and method comparisons.** None of these changed the model, but further tuning against this test split would make the results less trustworthy.
- **Scores are not calibrated,** and the threshold is fragile.
- **Text can carry protected information,** as the age probe shows. Resumes that copy words from the job description may also score higher without fitting better.
- **No legal review, no latency or cost measurement, and no testing with real applicants.**

A production system would also need an independent bias audit, validation on its own applicants, legal review, monitoring, human review of every recommendation, and a way for applicants to ask for a human review.

### Notes on the notebook's wording

The notebook is published exactly as it ran, so its text was not edited afterwards. Please read these with it:

- It calls the dataset and its labels "synthetic", as does the model card. Kaggle's description is "synthetic and publicly available job application data".
- Its legal notes are dated and are not legal advice. Check the current status before relying on them.

## License

The code is under the [MIT License](LICENSE). The dataset has its own license, shown above.
