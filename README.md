# TalentSol - Applicant Tracking System Learning Project (Machine Learning Component)

This repository contains the machine learning component of the TalentSol project. The project studies whether a logistic regression model can help prioritize applicants for a job role. It uses a public recruitment dataset from Kaggle. This is a learning project, and I have not deployed TalentSol for real hiring.

> **Current version: version 3.0.0 (v3.0.0), December 2026, a research release. Do not use this model for real hiring decisions.**
> I tested the saved model on 2,001 held-out rows. Its area under the receiver operating characteristic curve (ROC AUC) was 0.528, where 0.5 is chance. That is close to chance and does not show practical usefulness. Version 1 (v1) reported higher headline scores, but it computed them on the rows used to fit the models. Those scores are optimistically biased and do not estimate held-out performance. See [Results](#results) and [Why the numbers dropped](#why-the-numbers-dropped).

## Versions

| Version | What it is | Where |
|---|---|---|
| **v3.0.0**, December 2026 | The version on this page. It adds a held-out test and a group fairness audit, and it does not score applicants on protected attributes | `main` |
| **Version 1.0 (v1.0)**, snapshot from November 2026; tag added December 23, 2026 | The original notebook, model and data, with a corrected README | Tag [`v1.0`](https://github.com/youshen-lim/TalentSol-ATS-Supervised-Classifier-for-Initial-Candidate-Screening-and-Prioritization-Regression/tree/v1.0). [docs/v1.0/README.md](docs/v1.0/README.md) keeps its README word for word |
| Version 2.0.0 (titled "v2.0.0"), July 4, 2025 | An earlier version of the v1 notebook, which also used Race as a scoring input. Despite its number, it is older than v1.0 | Release tag `AI/ML` |

The version names are out of order for a historical reason. I titled the July 4, 2025 release "v2.0.0". On July 21, 2025, I revised the notebook to stop using Race as a scoring input. I later added the `v1.0` tag to mark that revised notebook with its audited README. On this page, "v1" means the notebook at tag `v1.0`. I chose v3.0.0 for the new version for two reasons. The name v2.0.0 already belongs to the July 2025 release, and the model's inputs changed, so v1 code cannot use it.

[CHANGELOG.md](CHANGELOG.md) lists every change from v1 and gives the reason for it.

## What changed, in short

| | v1 | v3.0.0 | Why |
|---|---|---|---|
| Scoring inputs | Resume, Job Description, Job Roles, **Ethnicity** | Resume, Job Description, Job Roles | A screening model must not score people on a protected characteristic |
| Test data | None. v1 scored five of six models on their own training rows | 2,001 held-out rows, which I split off before any modeling | Scores on training rows are too optimistic |
| Class balance | v1 oversampled "Best Match" rows before cross-validation | No oversampling before the split | Copies of a row fell in both the training and validation folds |
| Models | Six configurations of term frequency-inverse document frequency (TF-IDF), Word2Vec and hybrid features | One TF-IDF family: a baseline and two ways of balancing Gender against the label | It answers one question properly instead of comparing six models that v1 did not score the same way |
| Model choice | Best precision, F1 score (the harmonic mean of precision and recall) and ROC AUC at about 70% recall, mostly on training rows, then simplicity | A rule I wrote down before seeing any result | It prevents choosing by hindsight |
| Fairness | v1 did not test it | Selection rates and true positive rates by Ethnicity, Race, Gender and age band | The audit gives evidence instead of a statement |

## Dataset

The project uses `job_applicant_dataset.csv`, a comma-separated values (CSV) file from Kaggle: [Recruitment Dataset](https://www.kaggle.com/datasets/surendra365/recruitement-dataset). It has 10,000 rows, and 48.5% of them carry the label "Best Match".

- Kaggle describes it as "compiled from synthetic and publicly available job application data". I did not verify where each row came from or how the "Best Match" labels originated.
- Kaggle lists the license as "Database: Open Database, Contents: Database Contents".
- This repository does not include the dataset. The run used the file with this 256-bit Secure Hash Algorithm (SHA-256) value: `c2da2d07db70ef1e2ce71a838acb2eff5060132d01922ecfdc1bfbae83680c05`.
- The label differs strongly by Gender. "Best Match" applies to 35.4% of Female rows and 61.3% of Male rows.

## Metric of choice: recall

Recall is the share of real "Best Match" applicants the model selects. It is the priority metric, because missing a suitable applicant is the costlier mistake at first screening. The target is at least 70%, the same as in v1.

I use recall to set the cut-off, not to pick the settings, because selecting everyone would give 100% recall. I therefore report precision, selection rate and ROC AUC beside it.

## How it works

1. **Split first.** I group rows with identical model inputs, and a group never crosses the split. The split leaves 7,999 rows for training and 2,001 for the test.
2. **Features.** The pipeline applies TF-IDF to the job description and the resume, with up to 2,000 terms each. It scales each text field separately. It also adds one-hot encoded columns for Job Roles.
3. **Search.** The search compares 42 settings. They combine the regularization strength, the penalty type and the length of word sequences (the n-gram range). The penalty uses the sum of either absolute coefficient values (L1) or squared coefficient values (L2). The search uses 5-fold grouped cross-validation on training rows only and chooses by average precision.
4. **Two balancing methods.** Both methods work inside each training fold. *Reweighting* gives each Gender equal total weight on each label. *Resampling* aims for the same balance by repeating and dropping rows. Only this step uses Gender. The model never takes it as a scoring input.
5. **Rule set in advance.** Reweighting is the default. To replace it, resampling must win by a set margin with a statistically significant result. The rule makes this comparison on a selection part of the training data.
6. **Threshold.** The cut-off is the highest score that reaches 70% recall on out-of-fold training predictions.
7. **Test once.** The test rows confirm the choice. They never change it.

## Modeling and Evaluation

### Models in v3.0.0

All three models use TF-IDF text features and logistic regression. They differ in how they balance Gender against the label during training.

| Model | Balancing | Chosen settings | Role |
|---|---|---|---|
| Baseline | None. The labels are already close to even | `C` = 0.03, L1 penalty, sequences of 1 to 3 words | Reference for comparison |
| **Reweighted** | Gender against the label, by row weights | `C` = 0.01, L1 penalty, single words | **The saved model** |
| Resampled | Gender against the label, by repeating and dropping rows | `C` = 0.01, L1 penalty, sequences of 1 or 2 words | Challenger to the default |

`C` controls the regularization strength. A smaller value means a stronger penalty. I also train one model with Ethnicity added back, only to measure its effect. I never save it.

### Models compared in v1

v1 trained and compared six models. v3.0.0 does not retrain them. I list them here as a record of the earlier comparison. Every one used logistic regression with one-hot encoded Job Roles and Ethnicity, plus these text features:

| # | v1 model | Text features | Chosen settings |
|---|---|---|---|
| 1 | Tuned TF-IDF | TF-IDF on single words | `C` = 10, L1 |
| 2 | Tuned Word2Vec | Word2Vec, which learns a list of 100 numbers for each word. v1 averaged them over each text | `C` = 0.1, L1 |
| 3 | **Optimized TF-IDF (v1's saved model)** | TF-IDF on sequences of 1 or 2 words | `C` = 10, L1 |
| 4 | Hybrid | TF-IDF on single words, plus Word2Vec | `C` = 100, L2 |
| 5 | Optimized Hybrid | The TF-IDF features of model 3, plus Word2Vec | `C` = 100, L2 |
| 6 | Weighted Hybrid | None of its own. It averages the scores of models 1 and 3 equally | The settings of models 1 and 3 |

**What each part means:**

- **TF-IDF** gives a word more weight when it is frequent in one text but rare across all texts. It can also score short word sequences, such as "project manager".
- **Word2Vec** learns number lists that are similar for words used in similar ways ([Mikolov and others, 2013](https://arxiv.org/abs/1301.3781)).
- **Hybrid** models join the TF-IDF and Word2Vec columns side by side and train one model on both.
- The **Weighted Hybrid** trains two models separately, then averages their scores.
- **Logistic regression** multiplies each input by a learned weight, adds the results, and turns the total into a score between 0 and 1.

v1 reported these scores, with each cut-off set to reach about 70% recall:

| # | v1 model | Precision | F1 score | ROC AUC | Rows scored | Cross-validation ROC AUC |
|---|---|---|---|---|---|---|
| 1 | Tuned TF-IDF | 0.621 | 0.658 | 0.687 | Training rows | 0.58 |
| 2 | Tuned Word2Vec | 0.555 | 0.619 | 0.604 | Training rows | 0.56 |
| 3 | **Optimized TF-IDF** | 0.663 | 0.681 | 0.735 | Training rows | 0.60 |
| 4 | Hybrid | 0.629 | 0.662 | 0.700 | Training rows | 0.59 |
| 5 | Optimized Hybrid | 0.667 | 0.683 | 0.745 | Training rows | 0.60 |
| 6 | Weighted Hybrid | 0.553 | 0.618 | 0.594 | Out-of-fold rows | Same as the ROC AUC column |

**Do not compare these scores with the v3.0.0 results, and do not use them to rank the six models.**

- Every v1 model used Ethnicity as an input.
- v1 scored models 1 to 5 on the rows it used to fit them, which makes those scores too high.
- The cross-validation scores are fairer, and they are all between 0.56 and 0.60. They are still likely too high, because copies of a row fell in both the training and validation folds.
- I kept TF-IDF because it was v1's saved approach and is simpler than the hybrids, not because these tables prove it is best.

### How I evaluated the models

| | v1 | v3.0.0 |
|---|---|---|
| Rows for the main scores | The training rows for five models, and out-of-fold rows for the Weighted Hybrid | 2,001 held-out test rows |
| Cross-validation | 5 folds, stratified by label, after oversampling | 5 folds, stratified by label, with rows that share identical model inputs kept together |
| Tuning | Grid search by ROC AUC | Grid search by average precision |
| Cut-off | 70% recall, from precision-recall curves on the rows in the first line of this table | 70% recall, from out-of-fold training scores |
| Measures | Accuracy, precision, recall, F1 score and ROC AUC | The same, plus average precision, specificity, selection rate, balanced accuracy and two calibration measures |
| Uncertainty | Spread across folds only | 95% intervals, and significance tests adjusted for multiple comparisons |
| Fairness | Not tested | Selection rates and true positive rates by group |
| Charts of model results | Confusion matrices and precision-recall curves | The same, plus receiver operating characteristic curves and selection rates by Ethnicity |

## Results

The test split has 2,001 rows, and 48.7% of them are "Best Match". Each model uses its own threshold.

| | Baseline | **Reweighted (saved model)** | Resampled |
|---|---|---|---|
| **Recall** (target 0.70) [95% interval] | 0.711 [0.682, 0.741] | **0.743 [0.715, 0.768]** | 0.668 [0.640, 0.698] |
| Recall expected from picking the same share at random | 0.676 | **0.722** | 0.652 |
| ROC AUC (0.5 = chance) | 0.540 | **0.528** | 0.530 |
| Average precision (0.487 = chance) | 0.503 | **0.495** | 0.498 |
| Precision | 0.512 | **0.501** | 0.499 |
| Specificity | 0.357 | **0.298** | 0.364 |
| F1 score | 0.596 | **0.599** | 0.572 |
| Share of applicants selected | 67.6% | **72.2%** | 65.2% |

- **The saved model meets the recall target but adds very little.** It finds 74.3% of "Best Match" applicants by selecting 72.2% of everyone. Picking 72.2% at random would find about 72.2% of them, so the gain is about 2 percentage points. Of the applicants the model selects, 50.1% are "Best Match". Random picking would give 48.7%. Selecting everyone would give a higher F1 score (0.655).
- **The rule chose reweighting by default, not because it won.** Resampling did not meet either condition of the rule.
- **Reweighting was not better than the baseline.** Its recall was not significantly higher, and the Gender gap was about the same. Its specificity was significantly lower, with a probability value (p-value) of 0.007 after the Holm adjustment for multiple tests.
- **The cut-off is fragile.** 85% of test rows score within 0.02 of the threshold, so small score changes can flip many decisions. The scores are not calibrated probabilities. Treat them only as rankings.

### Why the numbers dropped

| | v1, Optimized TF-IDF | v3.0.0, saved model |
|---|---|---|
| ROC AUC | 0.735 | 0.528 |
| Scored on | The same oversampled rows v1 used to fit the model | 2,001 rows kept out of training |
| Used Ethnicity as an input | Yes | No |

These two numbers measure different things, so they do not show that the model became worse. v1 computed its score on the oversampled rows it used to fit the model. That score does not estimate performance on new rows. v1's own 5-fold cross-validation gave 0.60. That was optimistic too, because copies of a row fell in both the training and validation folds. The [v1 README](docs/v1.0/README.md#results) keeps the v1 results table.

## Fairness

I audited the test split by Ethnicity (21 groups), Race (3), Gender (2) and age band (4). The true positive rate (TPR) is the share of real "Best Match" applicants the model selects. The table shows the saved model.

| Attribute | Selection rate ratio, lowest ÷ highest [95% interval] | p-value | TPR gap, highest − lowest [95% interval] | p-value |
|---|---|---|---|---|
| Ethnicity | 0.804 [0.577, 1.126] | 0.706 | 0.240 [-0.068, 0.547] | 0.552 |
| Race | 0.930 [0.860, 1.006] | 0.079 | 0.070 [-0.007, 0.146] | 0.101 |
| Gender | 0.977 [0.924, 1.032] | 0.402 | 0.070 [0.014, 0.125] | 0.020 |
| Age band | 0.955 [0.859, 1.061] | 0.672 | 0.029 [-0.071, 0.129] | 0.896 |

- **None of the eight tests passes the adjusted cut-off of 0.05 / 8 = 0.00625. That does not show the model is fair.** Some groups are small and the tests have limited power, so they can miss real gaps.
- **Gender needs the most attention.** The model finds 70.0% of Female and 76.9% of Male "Best Match" applicants.
- **Resampling had a larger Gender gap (0.174) with the main random seed.** Four other seeds gave 0.053 to 0.109, so the size depends on the seed.
- **The text partly reveals age.** A simple probe guessed the age band with 49.9% balanced accuracy, against 25% by chance. Leaving a column out does not remove its signal. The same probe was at chance for Ethnicity, Race and Gender. That does not prove the text carries no signal for them.
- **Training used Gender** to compute the balancing weights. The legal status of that step in hiring is unresolved. It would need legal advice before any real use.

You can check these figures. Join `row_index` in the run output file `predictions/arms_test.csv` to the zero-based row position in the Kaggle CSV file. Running the notebook's own functions on the joined data reproduced every value in the fairness summary tables for all three models.

## Files

| File | What it is |
|---|---|
| `TalentSol_Supervised_Classifier_for_Initial_Candidate_Screening_Public.ipynb` | The executed notebook, exactly as it ran on Google Colab |
| [`docs/v3.0.0/TalentSol_Regression_Candidate_Screening_v3.0.0_executed_notebook.pdf`](docs/v3.0.0/TalentSol_Regression_Candidate_Screening_v3.0.0_executed_notebook.pdf) | A Portable Document Format (PDF) copy of the executed notebook for easy reading. It shows all code and output from run `20261224T224237Z-a9d00751`. The notebook file remains the official record |
| `model/lr_talentsol_logreg_no_protected_attributes.joblib` | The saved pipeline (reweighted). The file name refers to its scoring inputs |
| `model/lr_decision_threshold.json` | The threshold, with the SHA-256 value of the model it belongs to |
| `model/lr_model_card.json` | The full record of settings, evidence, results and limits |
| `CHANGELOG.md` | Every change from v1, with reasons |
| `docs/v1.0/README.md` | The v1 README, unchanged |

I keep the complete run output out of `main`. It belongs to the v3.0.0 GitHub release. If the [releases page](https://github.com/youshen-lim/TalentSol-ATS-Supervised-Classifier-for-Initial-Candidate-Screening-and-Prioritization-Regression/releases) does not list that release yet, I am still preparing it. The output contains predictions, search results, fairness tables, figures and the baseline model. It also contains a manifest with a SHA-256 value for every generated artifact.

## Using the saved model

Use the model for study only. Install `requirements.txt`, and only load joblib files you trust.

```python
import json, joblib, pandas as pd

model = joblib.load("model/lr_talentsol_logreg_no_protected_attributes.joblib")
threshold = json.load(open("model/lr_decision_threshold.json"))["threshold"]

applicants = pd.DataFrame([{"Job Description": "...", "Resume": "...", "Job Roles": "Data Scientist"}])
score = model.predict_proba(applicants)[:, 1]
best_match = score >= threshold
```

Do not call `model.predict()`. It uses 0.5 instead of the saved threshold. In v1, the prediction script was a cell in the notebook. It needed an Ethnicity column, and its code contained a fixed threshold.

## Running the notebook

Open the notebook in Google Colab. It does not need a graphics processing unit (GPU) or a tensor processing unit (TPU). Put the CSV file in `MyDrive/TalentSol/` or upload it when the notebook asks. Set `FAST_MODE = True` for a quick check. The full run took 13 minutes. I ran it on a Colab v6e-1 TPU runtime with high random access memory (High-RAM), but the code did not use the TPU. I have not timed a standard central processing unit (CPU) runtime.

## Limitations

- **Performance is close to chance.** The results do not show practical usefulness.
- **One dataset, partly synthetic.** Results may not carry over to real applicants. I did not verify what the label means.
- **One split.** A different random split would give somewhat different numbers.
- **The fairness audit and method comparisons also used the test rows.** None of these changed the model. Further tuning against this test split would make the results less trustworthy.
- **Scores are not calibrated,** and the threshold is fragile.
- **Text can carry protected information,** as the age probe shows. Resumes that copy words from the job description may also score higher without fitting better.
- **Gaps in testing.** I have not done a legal review, measured latency or cost, or tested with real applicants.

A production system would also need an independent bias audit, validation on its own applicants, legal review and monitoring. A person would need to review every recommendation. Applicants would need a way to ask for a human review.

### Notes on the notebook

I published the notebook exactly as it ran and did not edit its text afterwards. Please read these notes with it:

- The notebook and the model card call the dataset and its labels "synthetic". Kaggle's description is "synthetic and publicly available job application data".
- GitHub's preview shows the notebook's first table as raw text. It also hides 53 lines of code in Section 5. The notebook file itself is complete. The [PDF copy](docs/v3.0.0/TalentSol_Regression_Candidate_Screening_v3.0.0_executed_notebook.pdf) and Google Colab show the hidden code.
- The notebook's legal notes are dated and are not legal advice. Check the current status before relying on them.

## License

The [Massachusetts Institute of Technology (MIT) License](LICENSE) covers the code. The dataset has its own license, shown above.
