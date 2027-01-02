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

### What the label follows

The "Best Match" label closely follows Job Role and Gender together. Those two columns alone predict it correctly for 89.7% of the test rows. I found no clear link to resume content. Scores on this page measure agreement with this label, not whether an applicant is suitable.

| Job Role | Female rows labelled "Best Match" | Male rows labelled "Best Match" |
|---|---|---|
| Nurse | 89.9% | 9.8% |
| Teacher | 86.4% | 19.1% |
| Software Engineer | 13.4% | 94.0% |
| Electrician | 6.6% | 91.2% |

In the full dataset, 32 of the 51 job roles strongly favor Male rows and 17 strongly favor Female rows. The other two, AI Researcher and Legal Consultant, have low rates for both. For the 89.7% figure, I learned the rate for each job role and Gender from the training rows, then scored the test rows.

The saved model does not take Gender as an input, which helps explain why its scores are close to chance. Adding Gender would raise the scores by copying this pattern. The two balancing methods even out Gender across the whole dataset, not within each job role.

## Metric of choice: recall

Recall is the share of real "Best Match" applicants the model selects. It is the priority metric, because I treat missing an applicant labelled "Best Match" as the costlier mistake at first screening. The target is at least 70%, the same as in v1.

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

The test split has 2,001 rows, and 48.7% of them are "Best Match". Each model uses its own threshold. The main scores come first, then the [charts](#charts). The [full tables](#all-metrics-and-tables) are at the end of this section.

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

### Charts

Unless a caption says otherwise, these charts come straight from the notebook run `20261224T224237Z-a9d00751`. All of them use the 2,001 test rows.

![Confusion matrices of the three models on the test rows](docs/v3.0.0/figures/arms_test_confusion_matrices.png)

**Confusion matrices.** Each row of a matrix is the real label, and each column is the decision. The saved (reweighted) model finds 724 of 974 "Best Match" applicants and misses 250. It also selects 721 of 1,027 applicants who are not a "Best Match".

<img src="docs/v3.0.0/figures/arms_test_pr_curves.png" alt="Precision-recall curves of the three models on the test rows" width="600">

**Precision-recall curves.** The dotted line is the precision of random picking (0.487). All three curves stay close to it. The dashed line marks the 70% recall target, and the dots mark the cut-offs in use.

<img src="docs/v3.0.0/figures/arms_test_roc_curves.png" alt="Receiver operating characteristic curves of the three models on the test rows" width="600">

**Receiver operating characteristic (ROC) curves.** These plot the true positive rate against the false positive rate. The dotted diagonal is chance. All three curves stay close to it, which matches the ROC AUC values of 0.540, 0.528 and 0.530.

<img src="docs/v3.0.0/figures/selection_rate_by_ethnicity_saved_model.png" alt="Selection rate by Ethnicity for the saved model, with 95% intervals, and for the baseline" width="700">

**Selection rate by Ethnicity: saved model and baseline.** The saved model selects between 64.8% (French) and 80.6% (English) of a group. The lowest rate divided by the highest is 0.804. The groups are small, so the intervals are wide. Each interval covers one group only, so do not use overlap to judge differences. See [Fairness](#fairness) for the test across all groups (p-value 0.706, against an adjusted cut-off of 0.00625). I drew this chart from the run's output files with [`docs/v3.0.0/ethnicity_chart.py`](docs/v3.0.0/ethnicity_chart.py), because the notebook does not draw one for the saved model.

![Selection rate by Ethnicity for the baseline and for the comparison model that uses Ethnicity](docs/v3.0.0/figures/selection_rate_by_ethnicity.png)

**Selection rate by Ethnicity: baseline and comparison model.** This is the notebook's own chart. It does not show the saved model. The orange bars, labelled "without protected attributes", are the **baseline**. The blue bars, labelled "with Ethnicity", are the comparison model that I never save. The bars are equal because that model gave Ethnicity no weight.

![Confusion matrix and precision-recall curve of the baseline on the test rows](docs/v3.0.0/figures/test_confusion_matrix_and_pr_curve.png)

**Confusion matrix and precision-recall curve of the baseline.** This is the same information as the baseline parts of the charts above.

### Why the numbers dropped

| | v1, Optimized TF-IDF | v3.0.0, saved model |
|---|---|---|
| ROC AUC | 0.735 | 0.528 |
| Scored on | The same oversampled rows v1 used to fit the model | 2,001 rows kept out of training |
| Used Ethnicity as an input | Yes | No |

These two numbers measure different things, so they do not show that the model became worse. v1 computed its score on the oversampled rows it used to fit the model. That score does not estimate performance on new rows. v1's own 5-fold cross-validation gave 0.60. That was optimistic too, because copies of a row fell in both the training and validation folds. The [v1 README](docs/v1.0/README.md#results) keeps the v1 results table.

### All metrics and tables

Select a heading to open its table. The values come from the output files of run `20261224T224237Z-a9d00751`, rounded for reading. Square brackets hold 95% intervals.

Some terms used below:

- **Balanced accuracy** is the average of recall and specificity. Chance is 0.5.
- **Calibration error** sorts the rows into 10 score bands and compares the average score in each band with the real share of "Best Match" rows. It is the average size of the difference, ignoring its direction, with each band weighted by its share of the rows. Lower is better.
- **Gender recall gap** is the distance between recall for Female and for Male applicants. Zero is best.
- **Gender selection ratio** is the lower selection rate divided by the higher one. One is best.
- **Selection part** means training rows set aside to choose between the two balancing methods.

<details>
<summary><b>Test scores with 95% intervals, at each model's own cut-off</b></summary>

| Measure | Baseline | Reweighted (saved) | Resampled |
|---|---|---|---|
| Cut-off | 0.4777 | 0.5109 | 0.5105 |
| Accuracy | 0.530 [0.508, 0.552] | 0.515 [0.493, 0.537] | 0.512 [0.490, 0.535] |
| Balanced accuracy | 0.534 [0.515, 0.555] | 0.521 [0.500, 0.540] | 0.516 [0.494, 0.536] |
| Precision | 0.512 [0.486, 0.539] | 0.501 [0.475, 0.526] | 0.499 [0.470, 0.527] |
| Recall | 0.711 [0.682, 0.741] | 0.743 [0.715, 0.768] | 0.668 [0.640, 0.698] |
| F1 score | 0.596 [0.573, 0.620] | 0.599 [0.575, 0.621] | 0.572 [0.547, 0.596] |
| Specificity | 0.357 [0.327, 0.387] | 0.298 [0.270, 0.328] | 0.364 [0.336, 0.396] |
| ROC AUC | 0.540 [0.515, 0.566] | 0.528 [0.502, 0.552] | 0.530 [0.504, 0.556] |
| Average precision | 0.503 [0.473, 0.536] | 0.495 [0.467, 0.527] | 0.498 [0.467, 0.532] |
| Brier score | 0.246 [0.242, 0.250] | 0.242 [0.240, 0.245] | 0.243 [0.240, 0.246] |
| Calibration error | 0.060 [0.040, 0.082] | 0.015 [0.009, 0.036] | 0.026 [0.013, 0.048] |
| Selection rate | 0.676 [0.654, 0.696] | 0.722 [0.702, 0.741] | 0.652 [0.632, 0.671] |

</details>

<details>
<summary><b>Test scores at the default cut-off of 0.5</b></summary>

I show these for comparison only. No model uses this cut-off.

| Measure | Baseline | Reweighted | Resampled |
|---|---|---|---|
| Accuracy | 0.518 | 0.527 | 0.521 |
| Balanced accuracy | 0.519 | 0.537 | 0.527 |
| Precision | 0.504 | 0.508 | 0.506 |
| Recall | 0.578 | 0.924 | 0.752 |
| F1 score | 0.538 | 0.655 | 0.604 |
| Specificity | 0.461 | 0.150 | 0.303 |
| ROC AUC | 0.540 | 0.528 | 0.530 |
| Average precision | 0.503 | 0.495 | 0.498 |
| Brier score | 0.246 | 0.242 | 0.243 |
| Calibration error | 0.060 | 0.015 | 0.026 |
| Selection rate | 0.558 | 0.886 | 0.724 |

</details>

<details>
<summary><b>Confusion matrix counts</b></summary>

| Model | Correctly selected | Wrongly selected | Missed | Correctly not selected |
|---|---|---|---|---|
| Baseline | 693 | 660 | 281 | 367 |
| Reweighted | 724 | 721 | 250 | 306 |
| Resampled | 651 | 653 | 323 | 374 |

</details>

<details>
<summary><b>Settings search: all 42 settings</b></summary>

Each value is the mean average precision over 5 folds of training rows, ± the standard deviation between folds. The best value in each column is in bold. The baseline search used all training rows. The other two used the development part (about 75%), so do not compare columns.

| `C` | Penalty | Words in a sequence | Baseline | Reweighted | Resampled |
|---|---|---|---|---|---|
| 0.001 | L1 | 1 | 0.4846 ± 0.0107 | 0.4842 ± 0.0051 | 0.4842 ± 0.0051 |
| 0.003 | L1 | 1 | 0.4984 ± 0.0108 | 0.4865 ± 0.0065 | 0.4856 ± 0.0074 |
| 0.01 | L1 | 1 | 0.5006 ± 0.0135 | **0.5087 ± 0.0100** | 0.5069 ± 0.0182 |
| 0.03 | L1 | 1 | 0.5027 ± 0.0106 | 0.4969 ± 0.0169 | 0.4977 ± 0.0110 |
| 0.1 | L1 | 1 | 0.4980 ± 0.0122 | 0.4975 ± 0.0138 | 0.4973 ± 0.0143 |
| 1.0 | L1 | 1 | 0.5003 ± 0.0113 | 0.4987 ± 0.0154 | 0.5013 ± 0.0153 |
| 10.0 | L1 | 1 | 0.5017 ± 0.0116 | 0.4992 ± 0.0156 | 0.5017 ± 0.0159 |
| 0.001 | L2 | 1 | 0.4995 ± 0.0100 | 0.4963 ± 0.0150 | 0.4988 ± 0.0138 |
| 0.003 | L2 | 1 | 0.4980 ± 0.0108 | 0.4962 ± 0.0147 | 0.4986 ± 0.0140 |
| 0.01 | L2 | 1 | 0.4982 ± 0.0109 | 0.4969 ± 0.0146 | 0.4994 ± 0.0146 |
| 0.03 | L2 | 1 | 0.4996 ± 0.0114 | 0.4980 ± 0.0152 | 0.5002 ± 0.0150 |
| 0.1 | L2 | 1 | 0.5005 ± 0.0114 | 0.4989 ± 0.0156 | 0.5008 ± 0.0157 |
| 1.0 | L2 | 1 | 0.5017 ± 0.0115 | 0.4991 ± 0.0158 | 0.5014 ± 0.0159 |
| 10.0 | L2 | 1 | 0.5019 ± 0.0116 | 0.4993 ± 0.0157 | 0.5017 ± 0.0158 |
| 0.001 | L1 | 1 to 2 | 0.4846 ± 0.0107 | 0.4842 ± 0.0051 | 0.4842 ± 0.0051 |
| 0.003 | L1 | 1 to 2 | 0.4930 ± 0.0125 | 0.4865 ± 0.0065 | 0.4856 ± 0.0074 |
| 0.01 | L1 | 1 to 2 | 0.4990 ± 0.0161 | 0.5085 ± 0.0051 | **0.5121 ± 0.0103** |
| 0.03 | L1 | 1 to 2 | 0.5007 ± 0.0130 | 0.4975 ± 0.0107 | 0.5015 ± 0.0051 |
| 0.1 | L1 | 1 to 2 | 0.4947 ± 0.0104 | 0.4963 ± 0.0061 | 0.4990 ± 0.0075 |
| 1.0 | L1 | 1 to 2 | 0.4921 ± 0.0087 | 0.4937 ± 0.0062 | 0.4954 ± 0.0072 |
| 10.0 | L1 | 1 to 2 | 0.4927 ± 0.0081 | 0.4936 ± 0.0071 | 0.4941 ± 0.0099 |
| 0.001 | L2 | 1 to 2 | 0.4965 ± 0.0099 | 0.4961 ± 0.0110 | 0.4991 ± 0.0106 |
| 0.003 | L2 | 1 to 2 | 0.4953 ± 0.0095 | 0.4966 ± 0.0080 | 0.4990 ± 0.0083 |
| 0.01 | L2 | 1 to 2 | 0.4938 ± 0.0089 | 0.4956 ± 0.0061 | 0.4977 ± 0.0073 |
| 0.03 | L2 | 1 to 2 | 0.4927 ± 0.0087 | 0.4946 ± 0.0057 | 0.4963 ± 0.0069 |
| 0.1 | L2 | 1 to 2 | 0.4921 ± 0.0086 | 0.4936 ± 0.0063 | 0.4956 ± 0.0079 |
| 1.0 | L2 | 1 to 2 | 0.4927 ± 0.0079 | 0.4937 ± 0.0068 | 0.4947 ± 0.0093 |
| 10.0 | L2 | 1 to 2 | 0.4937 ± 0.0081 | 0.4943 ± 0.0078 | 0.4949 ± 0.0107 |
| 0.001 | L1 | 1 to 3 | 0.4846 ± 0.0107 | 0.4842 ± 0.0051 | 0.4842 ± 0.0051 |
| 0.003 | L1 | 1 to 3 | 0.4930 ± 0.0125 | 0.4865 ± 0.0065 | 0.4856 ± 0.0074 |
| 0.01 | L1 | 1 to 3 | 0.4967 ± 0.0188 | 0.5086 ± 0.0075 | 0.5082 ± 0.0107 |
| 0.03 | L1 | 1 to 3 | **0.5069 ± 0.0124** | 0.4992 ± 0.0164 | 0.5018 ± 0.0108 |
| 0.1 | L1 | 1 to 3 | 0.5029 ± 0.0104 | 0.5028 ± 0.0116 | 0.5026 ± 0.0107 |
| 1.0 | L1 | 1 to 3 | 0.5044 ± 0.0100 | 0.5029 ± 0.0120 | 0.5033 ± 0.0127 |
| 10.0 | L1 | 1 to 3 | 0.5030 ± 0.0089 | 0.5005 ± 0.0110 | 0.5008 ± 0.0142 |
| 0.001 | L2 | 1 to 3 | 0.5050 ± 0.0086 | 0.5032 ± 0.0119 | 0.5038 ± 0.0115 |
| 0.003 | L2 | 1 to 3 | 0.5050 ± 0.0085 | 0.5042 ± 0.0102 | 0.5051 ± 0.0097 |
| 0.01 | L2 | 1 to 3 | 0.5051 ± 0.0094 | 0.5041 ± 0.0100 | 0.5056 ± 0.0101 |
| 0.03 | L2 | 1 to 3 | 0.5049 ± 0.0101 | 0.5032 ± 0.0114 | 0.5046 ± 0.0115 |
| 0.1 | L2 | 1 to 3 | 0.5042 ± 0.0100 | 0.5022 ± 0.0117 | 0.5033 ± 0.0127 |
| 1.0 | L2 | 1 to 3 | 0.5033 ± 0.0094 | 0.5006 ± 0.0114 | 0.5012 ± 0.0141 |
| 10.0 | L2 | 1 to 3 | 0.5024 ± 0.0086 | 0.5002 ± 0.0112 | 0.5001 ± 0.0143 |

</details>

<details>
<summary><b>How balancing changed the training rows</b></summary>

| Gender and label | Rows before | Target | Weight per row (reweighted) | Rows after (resampled) |
|---|---|---|---|---|
| Female, not "Best Match" | 2,551 | 1,969.5 | 0.772 | 1,970 |
| Female, "Best Match" | 1,388 | 1,969.5 | 1.419 | 1,969 |
| Male, not "Best Match" | 1,572 | 2,030.0 | 1.291 | 2,030 |
| Male, "Best Match" | 2,488 | 2,030.0 | 0.816 | 2,030 |

Resampling kept 6,960 different rows, dropped 1,039 and added 1,039 repeats. Both methods end with a total of 7,999.

</details>

<details>
<summary><b>Choosing between the two balancing methods</b></summary>

This comparison used the selection part, not the test rows. Only the first two rows decided the choice. Resampling could win in one of two ways:

- It raises average precision by at least 0.01, and the upper one-sided limit for the change in the Gender recall gap is below 0.02.
- It cuts the Gender recall gap by at least 0.02, and the lower one-sided limit for the change in average precision is above -0.01.

Either way, the adjusted p-value had to be below 0.05. Resampling did neither, so the default (reweighting) stayed.

| Measure | Resampled | Reweighted | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.508 | 0.509 | -0.001 [-0.019, 0.018] | 0.908 | 0.908 |
| Gender recall gap | 0.131 | 0.158 | -0.026 [-0.094, 0.036] | 0.446 | 0.892 |
| ROC AUC | 0.541 | 0.540 | 0.001 [-0.024, 0.025] | 0.943 | - |
| F1 score | 0.590 | 0.640 | -0.050 [-0.068, -0.032] | 0.0001 | - |
| Precision | 0.504 | 0.498 | 0.006 [-0.007, 0.020] | 0.381 | - |
| Recall | 0.713 | 0.897 | -0.184 [-0.213, -0.155] | 0.0001 | - |
| Specificity | 0.337 | 0.146 | 0.191 [0.166, 0.218] | 0.0001 | - |
| Accuracy | 0.519 | 0.510 | 0.009 [-0.012, 0.031] | 0.431 | - |
| Balanced accuracy | 0.525 | 0.521 | 0.004 [-0.015, 0.024] | 0.747 | - |
| Brier score | 0.245 | 0.245 | 0.000 [-0.001, 0.001] | 0.832 | - |
| Selection rate | 0.687 | 0.875 | -0.188 [-0.209, -0.168] | 0.0001 | - |
| Gender selection ratio | 0.963 | 0.985 | -0.022 [-0.085, 0.034] | 0.0001 | - |

The rule also used one-sided 95% limits:

| Measure | Lower limit | Upper limit |
|---|---|---|
| Average precision | -0.0159 | 0.0149 |
| Gender recall gap | -0.0828 | 0.0267 |

</details>

<details>
<summary><b>Significance tests between the models (36 tests)</b></summary>

The adjusted p-value uses the Holm method, which allows for running many tests. I adjusted the first table on its own, and the other two together. 7 of the 36 adjusted p-values are below 0.05: F1 score, resampled against reweighted (0.040); Recall, resampled against reweighted (0.0012); Specificity, resampled against reweighted (0.0012); Selection rate, resampled against reweighted (0.0012); Gender recall gap, resampled against reweighted (0.013); Specificity, reweighted against baseline (0.0069); Selection rate, reweighted against baseline (0.0024).

**Resampled against reweighted**

| Measure | Resampled | Reweighted | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.498 | 0.495 | 0.003 [-0.010, 0.016] | 0.743 | 1.000 |
| ROC AUC | 0.530 | 0.528 | 0.003 [-0.016, 0.022] | 0.814 | 1.000 |
| F1 score | 0.572 | 0.599 | -0.027 [-0.045, -0.008] | 0.0050 | 0.040 |
| Precision | 0.499 | 0.501 | -0.002 [-0.016, 0.013] | 0.840 | 1.000 |
| Recall | 0.668 | 0.743 | -0.075 [-0.103, -0.045] | 0.0001 | 0.0012 |
| Specificity | 0.364 | 0.298 | 0.066 [0.041, 0.093] | 0.0001 | 0.0012 |
| Accuracy | 0.512 | 0.515 | -0.002 [-0.022, 0.017] | 0.840 | 1.000 |
| Balanced accuracy | 0.516 | 0.521 | -0.004 [-0.023, 0.015] | 0.667 | 1.000 |
| Brier score | 0.243 | 0.242 | 0.001 [0.000, 0.002] | 0.055 | 0.386 |
| Selection rate | 0.652 | 0.722 | -0.070 [-0.089, -0.051] | 0.0001 | 0.0012 |
| Gender selection ratio | 0.985 | 0.977 | 0.008 [-0.042, 0.047] | 0.764 | 1.000 |
| Gender recall gap | 0.174 | 0.070 | 0.104 [0.049, 0.162] | 0.0014 | 0.013 |

**Reweighted against baseline**

| Measure | Reweighted | Baseline | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.495 | 0.503 | -0.008 [-0.031, 0.013] | 0.590 | 1.000 |
| ROC AUC | 0.528 | 0.540 | -0.012 [-0.037, 0.014] | 0.403 | 1.000 |
| F1 score | 0.599 | 0.596 | 0.003 [-0.018, 0.023] | 0.771 | 1.000 |
| Precision | 0.501 | 0.512 | -0.011 [-0.028, 0.005] | 0.173 | 1.000 |
| Recall | 0.743 | 0.711 | 0.032 [-0.003, 0.063] | 0.057 | 0.907 |
| Specificity | 0.298 | 0.357 | -0.059 [-0.091, -0.029] | 0.0003 | 0.0069 |
| Accuracy | 0.515 | 0.530 | -0.015 [-0.039, 0.007] | 0.201 | 1.000 |
| Balanced accuracy | 0.521 | 0.534 | -0.014 [-0.038, 0.008] | 0.226 | 1.000 |
| Brier score | 0.242 | 0.246 | -0.004 [-0.007, -0.001] | 0.012 | 0.244 |
| Selection rate | 0.722 | 0.676 | 0.046 [0.023, 0.066] | 0.0001 | 0.0024 |
| Gender selection ratio | 0.977 | 0.964 | 0.013 [-0.040, 0.062] | 0.689 | 1.000 |
| Gender recall gap | 0.070 | 0.071 | -0.002 [-0.066, 0.067] | 0.948 | 1.000 |

**Resampled against baseline**

| Measure | Resampled | Baseline | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.498 | 0.503 | -0.005 [-0.028, 0.018] | 0.715 | 1.000 |
| ROC AUC | 0.530 | 0.540 | -0.009 [-0.036, 0.015] | 0.490 | 1.000 |
| F1 score | 0.572 | 0.596 | -0.024 [-0.047, -0.001] | 0.028 | 0.526 |
| Precision | 0.499 | 0.512 | -0.013 [-0.032, 0.006] | 0.146 | 1.000 |
| Recall | 0.668 | 0.711 | -0.043 [-0.077, -0.008] | 0.012 | 0.244 |
| Specificity | 0.364 | 0.357 | 0.007 [-0.027, 0.040] | 0.725 | 1.000 |
| Accuracy | 0.512 | 0.530 | -0.017 [-0.042, 0.008] | 0.147 | 1.000 |
| Balanced accuracy | 0.516 | 0.534 | -0.018 [-0.044, 0.007] | 0.120 | 1.000 |
| Brier score | 0.243 | 0.246 | -0.003 [-0.006, 0.000] | 0.034 | 0.614 |
| Selection rate | 0.652 | 0.676 | -0.024 [-0.048, -0.002] | 0.040 | 0.671 |
| Gender selection ratio | 0.985 | 0.964 | 0.021 [-0.047, 0.066] | 0.548 | 1.000 |
| Gender recall gap | 0.174 | 0.071 | 0.103 [0.037, 0.169] | 0.0039 | 0.086 |

</details>

<details>
<summary><b>How much the resampled model depends on the random seed</b></summary>

Resampling picks rows at random. I repeated it with 5 seeds: 1 = `1587909317`, 2 = `2587068805`, 3 = `2848154552`, 4 = `3087798466`, 5 = `2396126936`.

**Selection part**

| Measure | Reweighted (reference) | Seed 1 (main) | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Lowest | Highest | Standard deviation |
|---|---|---|---|---|---|---|---|---|---|
| Cut-off | 0.509 | 0.511 | 0.507 | 0.512 | 0.509 | 0.511 | 0.507 | 0.512 | 0.0018 |
| Precision | 0.498 | 0.504 | 0.504 | 0.506 | 0.501 | 0.500 | 0.500 | 0.506 | 0.0023 |
| Recall | 0.897 | 0.713 | 0.837 | 0.723 | 0.759 | 0.698 | 0.698 | 0.837 | 0.0557 |
| Specificity | 0.146 | 0.337 | 0.223 | 0.333 | 0.287 | 0.341 | 0.223 | 0.341 | 0.0507 |
| F1 score | 0.640 | 0.590 | 0.629 | 0.595 | 0.604 | 0.583 | 0.583 | 0.629 | 0.0179 |
| Accuracy | 0.510 | 0.519 | 0.521 | 0.522 | 0.516 | 0.514 | 0.514 | 0.522 | 0.0034 |
| Balanced accuracy | 0.521 | 0.525 | 0.530 | 0.528 | 0.523 | 0.520 | 0.520 | 0.530 | 0.0041 |
| Selection rate | 0.875 | 0.687 | 0.806 | 0.694 | 0.736 | 0.678 | 0.678 | 0.806 | 0.0530 |
| ROC AUC | 0.540 | 0.541 | 0.528 | 0.532 | 0.531 | 0.524 | 0.524 | 0.541 | 0.0063 |
| Average precision | 0.509 | 0.508 | 0.499 | 0.505 | 0.504 | 0.498 | 0.498 | 0.508 | 0.0042 |
| Brier score | 0.245 | 0.245 | 0.245 | 0.245 | 0.246 | 0.245 | 0.245 | 0.246 | 0.0002 |
| Calibration error | 0.018 | 0.014 | 0.017 | 0.017 | 0.020 | 0.026 | 0.014 | 0.026 | 0.0044 |
| Gender selection ratio | 0.985 | 0.963 | 0.993 | 0.966 | 0.955 | 0.983 | 0.955 | 0.993 | 0.0155 |
| Gender recall gap | 0.158 | 0.131 | 0.084 | 0.030 | 0.085 | 0.091 | 0.030 | 0.131 | 0.0362 |

**Test rows**

| Measure | Reweighted (reference) | Seed 1 (main) | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Lowest | Highest | Standard deviation |
|---|---|---|---|---|---|---|---|---|---|
| Cut-off | 0.511 | 0.510 | 0.515 | 0.510 | 0.512 | 0.512 | 0.510 | 0.515 | 0.0018 |
| Precision | 0.501 | 0.499 | 0.503 | 0.506 | 0.504 | 0.497 | 0.497 | 0.506 | 0.0038 |
| Recall | 0.743 | 0.668 | 0.568 | 0.688 | 0.588 | 0.609 | 0.568 | 0.688 | 0.0518 |
| Specificity | 0.298 | 0.364 | 0.468 | 0.364 | 0.451 | 0.416 | 0.364 | 0.468 | 0.0481 |
| F1 score | 0.599 | 0.572 | 0.534 | 0.583 | 0.543 | 0.547 | 0.534 | 0.583 | 0.0209 |
| Accuracy | 0.515 | 0.512 | 0.517 | 0.522 | 0.518 | 0.510 | 0.510 | 0.522 | 0.0047 |
| Balanced accuracy | 0.521 | 0.516 | 0.518 | 0.526 | 0.520 | 0.512 | 0.512 | 0.526 | 0.0050 |
| Selection rate | 0.722 | 0.652 | 0.549 | 0.661 | 0.568 | 0.596 | 0.549 | 0.661 | 0.0497 |
| ROC AUC | 0.528 | 0.530 | 0.535 | 0.534 | 0.542 | 0.524 | 0.524 | 0.542 | 0.0068 |
| Average precision | 0.495 | 0.498 | 0.503 | 0.510 | 0.508 | 0.496 | 0.496 | 0.510 | 0.0060 |
| Brier score | 0.242 | 0.243 | 0.243 | 0.243 | 0.243 | 0.243 | 0.243 | 0.243 | 0.0002 |
| Calibration error | 0.015 | 0.026 | 0.029 | 0.031 | 0.022 | 0.028 | 0.022 | 0.031 | 0.0036 |
| Gender selection ratio | 0.977 | 0.985 | 0.960 | 0.981 | 0.985 | 0.982 | 0.960 | 0.985 | 0.0106 |
| Gender recall gap | 0.070 | 0.174 | 0.066 | 0.108 | 0.077 | 0.053 | 0.053 | 0.174 | 0.0484 |

</details>

<details>
<summary><b>Results by Gender for each model</b></summary>

| Model | Gender | Rows | "Best Match" rows | Share "Best Match" | Selection rate | Recall | False positive rate | Precision |
|---|---|---|---|---|---|---|---|---|
| Baseline | Female | 1,002 | 363 | 0.362 | 0.664 | 0.667 | 0.662 | 0.364 |
| Baseline | Male | 999 | 611 | 0.612 | 0.689 | 0.738 | 0.611 | 0.656 |
| Reweighted | Female | 1,002 | 363 | 0.362 | 0.714 | 0.700 | 0.721 | 0.355 |
| Reweighted | Male | 999 | 611 | 0.612 | 0.731 | 0.769 | 0.670 | 0.644 |
| Resampled | Female | 1,002 | 363 | 0.362 | 0.647 | 0.559 | 0.696 | 0.313 |
| Resampled | Male | 999 | 611 | 0.612 | 0.657 | 0.733 | 0.536 | 0.683 |

</details>

<details>
<summary><b>Fairness summary for all three models</b></summary>

The "four-fifths" column shows whether the lowest selection rate is at least 80% of the highest. It is a rule of thumb and not a legal finding. "Typical by chance" is the middle value when group labels are shuffled at random. Each model has 8 tests, so the adjusted cut-off is 0.05 / 8 = 0.00625.

**Selection rates**

| Model | Attribute | Groups | Lowest ÷ highest [95% interval] | Typical by chance | p-value | Passes four-fifths | Lowest group | Highest group |
|---|---|---|---|---|---|---|---|---|
| Baseline | Ethnicity | 21 | 0.698 [0.476, 1.028] | 0.765 | 0.066 | No | Irish | Filipino |
| Baseline | Race | 3 | 0.983 [0.898, 1.077] | 0.958 | 0.910 | Yes | Black | Caucasian |
| Baseline | Gender | 2 | 0.964 [0.906, 1.025] | 0.981 | 0.220 | Yes | Female | Male |
| Baseline | Age band | 4 | 0.881 [0.786, 0.989] | 0.938 | 0.033 | Yes | 40-49 | <30 |
| Reweighted | Ethnicity | 21 | 0.804 [0.577, 1.126] | 0.788 | 0.706 | Yes | French | English |
| Reweighted | Race | 3 | 0.930 [0.860, 1.006] | 0.963 | 0.079 | Yes | Asian | Black |
| Reweighted | Gender | 2 | 0.977 [0.924, 1.032] | 0.982 | 0.402 | Yes | Female | Male |
| Reweighted | Age band | 4 | 0.955 [0.859, 1.061] | 0.944 | 0.672 | Yes | 50+ | 30-39 |
| Resampled | Ethnicity | 21 | 0.752 [0.496, 1.145] | 0.753 | 0.489 | No | German | Japanese |
| Resampled | Race | 3 | 0.963 [0.873, 1.062] | 0.956 | 0.605 | Yes | Caucasian | Black |
| Resampled | Gender | 2 | 0.985 [0.923, 1.051] | 0.979 | 0.680 | Yes | Female | Male |
| Resampled | Age band | 4 | 0.939 [0.825, 1.067] | 0.933 | 0.572 | Yes | <30 | 30-39 |

**Recall (true positive rate)**

| Model | Attribute | Highest − lowest [95% interval] | Typical by chance | p-value | Lowest group | Highest group |
|---|---|---|---|---|---|---|
| Baseline | Ethnicity | 0.231 [-0.123, 0.586] | 0.252 | 0.669 | Irish | Dutch |
| Baseline | Race | 0.021 [-0.059, 0.101] | 0.040 | 0.830 | Black | Caucasian |
| Baseline | Gender | 0.071 [0.013, 0.130] | 0.021 | 0.021 | Female | Male |
| Baseline | Age band | 0.063 [-0.049, 0.174] | 0.059 | 0.460 | 40-49 | <30 |
| Reweighted | Ethnicity | 0.240 [-0.068, 0.547] | 0.244 | 0.552 | Thai | Italian |
| Reweighted | Race | 0.070 [-0.007, 0.146] | 0.039 | 0.101 | Asian | Black |
| Reweighted | Gender | 0.070 [0.014, 0.125] | 0.021 | 0.020 | Female | Male |
| Reweighted | Age band | 0.029 [-0.071, 0.129] | 0.060 | 0.896 | 30-39 | 50+ |
| Resampled | Ethnicity | 0.234 [-0.136, 0.605] | 0.265 | 0.724 | Polish | Dutch |
| Resampled | Race | 0.018 [-0.067, 0.103] | 0.042 | 0.889 | Asian | Black |
| Resampled | Gender | 0.174 [0.115, 0.233] | 0.020 | 0.0010 | Female | Male |
| Resampled | Age band | 0.068 [-0.063, 0.199] | 0.062 | 0.426 | <30 | 50+ |

</details>

<details>
<summary><b>Technical columns of the fairness summary</b></summary>

The notebook audits the baseline twice, in Sections 9 and 9c. The two audits use different random draws, so their intervals and p-values differ slightly. "Share ratio" is the lowest share of "Best Match" labels divided by the highest, before any model is involved. "Resampling range" is the 95% range of the lowest-to-highest statistic over repeated samples. It leans toward larger gaps and is not a confidence interval. "Multiplier" is the number of standard errors used for the intervals.

**Selection rate ratio**

| Model | Attribute | Share ratio | Ratio [95% interval] | p-value | Multiplier | Resampling range |
|---|---|---|---|---|---|---|
| Main baseline audit (Section 9) | Ethnicity | 0.667 | 0.698 [0.480, 1.022] | 0.066 | 3.635 | 0.556 to 0.758 |
| Main baseline audit (Section 9) | Race | 0.974 | 0.983 [0.897, 1.078] | 0.910 | 2.351 | 0.901 to 0.990 |
| Main baseline audit (Section 9) | Gender | 0.592 | 0.964 [0.906, 1.025] | 0.220 | 1.949 | 0.904 to 0.998 |
| Main baseline audit (Section 9) | Age band | 0.928 | 0.881 [0.781, 0.995] | 0.033 | 2.635 | 0.802 to 0.937 |
| Baseline (Section 9c) | Ethnicity | 0.667 | 0.698 [0.476, 1.028] | 0.066 | 3.562 | 0.545 to 0.752 |
| Baseline (Section 9c) | Race | 0.974 | 0.983 [0.898, 1.077] | 0.910 | 2.391 | 0.900 to 0.991 |
| Baseline (Section 9c) | Gender | 0.592 | 0.964 [0.906, 1.025] | 0.220 | 1.973 | 0.906 to 0.998 |
| Baseline (Section 9c) | Age band | 0.928 | 0.881 [0.786, 0.989] | 0.033 | 2.556 | 0.804 to 0.938 |
| Reweighted (Section 9c) | Ethnicity | 0.667 | 0.804 [0.577, 1.126] | 0.706 | 3.610 | 0.628 to 0.796 |
| Reweighted (Section 9c) | Race | 0.974 | 0.930 [0.860, 1.006] | 0.079 | 2.408 | 0.872 to 0.978 |
| Reweighted (Section 9c) | Gender | 0.592 | 0.977 [0.924, 1.032] | 0.402 | 1.963 | 0.926 to 0.999 |
| Reweighted (Section 9c) | Age band | 0.928 | 0.955 [0.859, 1.061] | 0.672 | 2.642 | 0.863 to 0.979 |
| Resampled (Section 9c) | Ethnicity | 0.667 | 0.752 [0.496, 1.145] | 0.489 | 3.599 | 0.559 to 0.765 |
| Resampled (Section 9c) | Race | 0.974 | 0.963 [0.873, 1.062] | 0.605 | 2.384 | 0.878 to 0.991 |
| Resampled (Section 9c) | Gender | 0.592 | 0.985 [0.923, 1.051] | 0.680 | 1.983 | 0.921 to 0.999 |
| Resampled (Section 9c) | Age band | 0.928 | 0.939 [0.825, 1.067] | 0.572 | 2.578 | 0.830 to 0.965 |

**Recall gap**

| Model | Attribute | Gap [95% interval] | p-value | Multiplier | Resampling range |
|---|---|---|---|---|---|
| Main baseline audit (Section 9) | Ethnicity | 0.231 [-0.094, 0.557] | 0.669 | 3.544 | 0.247 to 0.465 |
| Main baseline audit (Section 9) | Race | 0.021 [-0.061, 0.103] | 0.830 | 2.277 | 0.008 to 0.102 |
| Main baseline audit (Section 9) | Gender | 0.071 [0.010, 0.133] | 0.021 | 2.013 | 0.012 to 0.134 |
| Main baseline audit (Section 9) | Age band | 0.063 [-0.052, 0.177] | 0.460 | 2.598 | 0.027 to 0.158 |
| Baseline (Section 9c) | Ethnicity | 0.231 [-0.123, 0.586] | 0.669 | 3.592 | 0.243 to 0.477 |
| Baseline (Section 9c) | Race | 0.021 [-0.059, 0.101] | 0.830 | 2.263 | 0.008 to 0.098 |
| Baseline (Section 9c) | Gender | 0.071 [0.013, 0.130] | 0.021 | 1.962 | 0.013 to 0.129 |
| Baseline (Section 9c) | Age band | 0.063 [-0.049, 0.174] | 0.460 | 2.564 | 0.030 to 0.160 |
| Reweighted (Section 9c) | Ethnicity | 0.240 [-0.068, 0.547] | 0.552 | 3.562 | 0.236 to 0.469 |
| Reweighted (Section 9c) | Race | 0.070 [-0.007, 0.146] | 0.101 | 2.299 | 0.022 to 0.143 |
| Reweighted (Section 9c) | Gender | 0.070 [0.014, 0.125] | 0.020 | 1.930 | 0.016 to 0.125 |
| Reweighted (Section 9c) | Age band | 0.029 [-0.071, 0.129] | 0.896 | 2.561 | 0.020 to 0.125 |
| Resampled (Section 9c) | Ethnicity | 0.234 [-0.136, 0.605] | 0.724 | 3.551 | 0.249 to 0.493 |
| Resampled (Section 9c) | Race | 0.018 [-0.067, 0.103] | 0.889 | 2.290 | 0.008 to 0.104 |
| Resampled (Section 9c) | Gender | 0.174 [0.115, 0.233] | 0.0010 | 1.946 | 0.115 to 0.232 |
| Resampled (Section 9c) | Age band | 0.068 [-0.063, 0.199] | 0.426 | 2.582 | 0.024 to 0.170 |

</details>

<details>
<summary><b>Results for every group (30 groups)</b></summary>

Small groups have wide intervals, so read single differences with care.

**Selection rate**

| Attribute | Group | Rows | "Best Match" rows | Baseline | Reweighted | Resampled |
|---|---|---|---|---|---|---|
| Ethnicity | African | 102 | 48 | 0.69 [0.59, 0.77] | 0.78 [0.70, 0.86] | 0.72 [0.62, 0.80] |
| Ethnicity | Caribbean | 89 | 44 | 0.64 [0.54, 0.74] | 0.73 [0.64, 0.82] | 0.61 [0.51, 0.71] |
| Ethnicity | Chinese | 94 | 49 | 0.73 [0.64, 0.82] | 0.71 [0.62, 0.80] | 0.67 [0.58, 0.76] |
| Ethnicity | Dutch | 83 | 36 | 0.70 [0.59, 0.80] | 0.72 [0.62, 0.82] | 0.65 [0.54, 0.75] |
| Ethnicity | English | 72 | 27 | 0.68 [0.57, 0.79] | 0.81 [0.71, 0.89] | 0.67 [0.56, 0.78] |
| Ethnicity | Ethiopian | 92 | 43 | 0.62 [0.51, 0.72] | 0.70 [0.61, 0.79] | 0.60 [0.49, 0.70] |
| Ethnicity | Filipino | 104 | 51 | 0.78 [0.70, 0.86] | 0.71 [0.62, 0.80] | 0.64 [0.55, 0.73] |
| Ethnicity | French | 105 | 56 | 0.70 [0.61, 0.79] | 0.65 [0.55, 0.73] | 0.61 [0.52, 0.70] |
| Ethnicity | German | 98 | 49 | 0.69 [0.61, 0.78] | 0.69 [0.60, 0.78] | 0.54 [0.44, 0.64] |
| Ethnicity | Ghanaian | 94 | 37 | 0.65 [0.55, 0.75] | 0.70 [0.61, 0.79] | 0.67 [0.58, 0.76] |
| Ethnicity | Indian | 88 | 45 | 0.65 [0.55, 0.75] | 0.66 [0.56, 0.76] | 0.64 [0.53, 0.73] |
| Ethnicity | Irish | 103 | 54 | 0.54 [0.45, 0.64] | 0.71 [0.62, 0.79] | 0.67 [0.57, 0.75] |
| Ethnicity | Italian | 84 | 41 | 0.74 [0.64, 0.83] | 0.77 [0.68, 0.86] | 0.71 [0.61, 0.81] |
| Ethnicity | Jamaican | 105 | 59 | 0.67 [0.57, 0.76] | 0.78 [0.70, 0.86] | 0.71 [0.63, 0.80] |
| Ethnicity | Japanese | 89 | 40 | 0.65 [0.55, 0.75] | 0.71 [0.61, 0.80] | 0.72 [0.63, 0.82] |
| Ethnicity | Kenyan | 98 | 48 | 0.70 [0.61, 0.79] | 0.78 [0.69, 0.86] | 0.62 [0.53, 0.72] |
| Ethnicity | Korean | 112 | 51 | 0.62 [0.52, 0.71] | 0.71 [0.63, 0.80] | 0.65 [0.56, 0.74] |
| Ethnicity | Nigerian | 97 | 52 | 0.71 [0.62, 0.80] | 0.75 [0.66, 0.83] | 0.69 [0.60, 0.78] |
| Ethnicity | Polish | 100 | 46 | 0.72 [0.63, 0.81] | 0.75 [0.66, 0.83] | 0.63 [0.54, 0.71] |
| Ethnicity | Thai | 98 | 47 | 0.69 [0.60, 0.78] | 0.66 [0.57, 0.75] | 0.65 [0.55, 0.75] |
| Ethnicity | Vietnamese | 94 | 51 | 0.63 [0.52, 0.72] | 0.69 [0.60, 0.78] | 0.62 [0.52, 0.71] |
| Race | Asian | 679 | 334 | 0.68 [0.64, 0.71] | 0.70 [0.66, 0.73] | 0.66 [0.62, 0.69] |
| Race | Black | 677 | 331 | 0.67 [0.63, 0.71] | 0.75 [0.71, 0.78] | 0.66 [0.63, 0.70] |
| Race | Caucasian | 645 | 309 | 0.68 [0.65, 0.72] | 0.72 [0.69, 0.76] | 0.64 [0.60, 0.67] |
| Gender | Female | 1,002 | 363 | 0.66 [0.63, 0.69] | 0.71 [0.69, 0.74] | 0.65 [0.62, 0.67] |
| Gender | Male | 999 | 611 | 0.69 [0.66, 0.72] | 0.73 [0.70, 0.76] | 0.66 [0.63, 0.68] |
| Age band | 30-39 | 639 | 303 | 0.70 [0.66, 0.73] | 0.74 [0.71, 0.78] | 0.67 [0.63, 0.70] |
| Age band | 40-49 | 635 | 321 | 0.64 [0.60, 0.67] | 0.71 [0.68, 0.75] | 0.67 [0.63, 0.70] |
| Age band | 50+ | 401 | 197 | 0.67 [0.62, 0.71] | 0.71 [0.66, 0.75] | 0.63 [0.58, 0.67] |
| Age band | <30 | 326 | 153 | 0.72 [0.68, 0.77] | 0.72 [0.67, 0.77] | 0.63 [0.58, 0.68] |

**Recall (true positive rate)**

| Attribute | Group | Rows | "Best Match" rows | Baseline | Reweighted | Resampled |
|---|---|---|---|---|---|---|
| Ethnicity | African | 102 | 48 | 0.79 [0.66, 0.91] | 0.81 [0.70, 0.92] | 0.75 [0.63, 0.86] |
| Ethnicity | Caribbean | 89 | 44 | 0.66 [0.52, 0.80] | 0.80 [0.67, 0.91] | 0.61 [0.45, 0.76] |
| Ethnicity | Chinese | 94 | 49 | 0.71 [0.59, 0.83] | 0.76 [0.63, 0.88] | 0.73 [0.61, 0.85] |
| Ethnicity | Dutch | 83 | 36 | 0.81 [0.66, 0.93] | 0.72 [0.57, 0.86] | 0.78 [0.62, 0.91] |
| Ethnicity | English | 72 | 27 | 0.70 [0.52, 0.88] | 0.85 [0.71, 0.97] | 0.70 [0.54, 0.88] |
| Ethnicity | Ethiopian | 92 | 43 | 0.63 [0.47, 0.77] | 0.72 [0.58, 0.85] | 0.60 [0.46, 0.75] |
| Ethnicity | Filipino | 104 | 51 | 0.76 [0.65, 0.88] | 0.69 [0.57, 0.82] | 0.69 [0.56, 0.82] |
| Ethnicity | French | 105 | 56 | 0.77 [0.65, 0.88] | 0.77 [0.65, 0.87] | 0.70 [0.58, 0.82] |
| Ethnicity | German | 98 | 49 | 0.76 [0.63, 0.87] | 0.73 [0.61, 0.86] | 0.55 [0.41, 0.69] |
| Ethnicity | Ghanaian | 94 | 37 | 0.65 [0.49, 0.81] | 0.68 [0.52, 0.81] | 0.65 [0.49, 0.80] |
| Ethnicity | Indian | 88 | 45 | 0.67 [0.52, 0.81] | 0.67 [0.53, 0.80] | 0.64 [0.50, 0.78] |
| Ethnicity | Irish | 103 | 54 | 0.57 [0.45, 0.70] | 0.74 [0.61, 0.85] | 0.69 [0.55, 0.80] |
| Ethnicity | Italian | 84 | 41 | 0.76 [0.62, 0.88] | 0.88 [0.76, 0.97] | 0.73 [0.59, 0.86] |
| Ethnicity | Jamaican | 105 | 59 | 0.64 [0.52, 0.77] | 0.80 [0.69, 0.90] | 0.76 [0.65, 0.87] |
| Ethnicity | Japanese | 89 | 40 | 0.72 [0.58, 0.86] | 0.68 [0.53, 0.81] | 0.72 [0.59, 0.86] |
| Ethnicity | Kenyan | 98 | 48 | 0.75 [0.61, 0.87] | 0.81 [0.70, 0.91] | 0.69 [0.55, 0.82] |
| Ethnicity | Korean | 112 | 51 | 0.61 [0.48, 0.74] | 0.71 [0.58, 0.83] | 0.63 [0.50, 0.76] |
| Ethnicity | Nigerian | 97 | 52 | 0.79 [0.67, 0.89] | 0.73 [0.60, 0.84] | 0.65 [0.53, 0.77] |
| Ethnicity | Polish | 100 | 46 | 0.74 [0.61, 0.86] | 0.72 [0.58, 0.84] | 0.54 [0.39, 0.67] |
| Ethnicity | Thai | 98 | 47 | 0.72 [0.59, 0.84] | 0.64 [0.50, 0.77] | 0.60 [0.45, 0.73] |
| Ethnicity | Vietnamese | 94 | 51 | 0.75 [0.62, 0.85] | 0.75 [0.62, 0.87] | 0.63 [0.50, 0.76] |
| Race | Asian | 679 | 334 | 0.71 [0.66, 0.76] | 0.70 [0.65, 0.74] | 0.66 [0.61, 0.71] |
| Race | Black | 677 | 331 | 0.70 [0.65, 0.75] | 0.77 [0.72, 0.81] | 0.68 [0.63, 0.73] |
| Race | Caucasian | 645 | 309 | 0.72 [0.68, 0.78] | 0.77 [0.72, 0.81] | 0.66 [0.61, 0.71] |
| Gender | Female | 1,002 | 363 | 0.67 [0.62, 0.72] | 0.70 [0.65, 0.74] | 0.56 [0.51, 0.61] |
| Gender | Male | 999 | 611 | 0.74 [0.71, 0.77] | 0.77 [0.73, 0.80] | 0.73 [0.70, 0.76] |
| Age band | 30-39 | 639 | 303 | 0.73 [0.68, 0.78] | 0.73 [0.69, 0.78] | 0.67 [0.62, 0.72] |
| Age band | 40-49 | 635 | 321 | 0.68 [0.63, 0.73] | 0.74 [0.69, 0.79] | 0.67 [0.62, 0.72] |
| Age band | 50+ | 401 | 197 | 0.71 [0.65, 0.77] | 0.76 [0.70, 0.82] | 0.70 [0.63, 0.76] |
| Age band | <30 | 326 | 153 | 0.75 [0.68, 0.81] | 0.75 [0.67, 0.81] | 0.63 [0.55, 0.70] |

**Precision**

| Attribute | Group | Share "Best Match" | Baseline | Reweighted | Resampled |
|---|---|---|---|---|---|
| Ethnicity | African | 0.47 | 0.54 | 0.49 | 0.49 |
| Ethnicity | Caribbean | 0.49 | 0.51 | 0.54 | 0.50 |
| Ethnicity | Chinese | 0.52 | 0.51 | 0.55 | 0.57 |
| Ethnicity | Dutch | 0.43 | 0.50 | 0.43 | 0.52 |
| Ethnicity | English | 0.38 | 0.39 | 0.40 | 0.40 |
| Ethnicity | Ethiopian | 0.47 | 0.47 | 0.48 | 0.47 |
| Ethnicity | Filipino | 0.49 | 0.48 | 0.47 | 0.52 |
| Ethnicity | French | 0.53 | 0.58 | 0.63 | 0.61 |
| Ethnicity | German | 0.50 | 0.54 | 0.53 | 0.51 |
| Ethnicity | Ghanaian | 0.39 | 0.39 | 0.38 | 0.38 |
| Ethnicity | Indian | 0.51 | 0.53 | 0.52 | 0.52 |
| Ethnicity | Irish | 0.52 | 0.55 | 0.55 | 0.54 |
| Ethnicity | Italian | 0.49 | 0.50 | 0.55 | 0.50 |
| Ethnicity | Jamaican | 0.56 | 0.54 | 0.57 | 0.60 |
| Ethnicity | Japanese | 0.45 | 0.50 | 0.43 | 0.45 |
| Ethnicity | Kenyan | 0.49 | 0.52 | 0.51 | 0.54 |
| Ethnicity | Korean | 0.46 | 0.45 | 0.45 | 0.44 |
| Ethnicity | Nigerian | 0.54 | 0.59 | 0.52 | 0.51 |
| Ethnicity | Polish | 0.46 | 0.47 | 0.44 | 0.40 |
| Ethnicity | Thai | 0.48 | 0.50 | 0.46 | 0.44 |
| Ethnicity | Vietnamese | 0.54 | 0.64 | 0.58 | 0.55 |
| Race | Asian | 0.49 | 0.51 | 0.49 | 0.50 |
| Race | Black | 0.49 | 0.51 | 0.50 | 0.50 |
| Race | Caucasian | 0.48 | 0.51 | 0.51 | 0.50 |
| Gender | Female | 0.36 | 0.36 | 0.36 | 0.31 |
| Gender | Male | 0.61 | 0.66 | 0.64 | 0.68 |
| Age band | 30-39 | 0.47 | 0.49 | 0.47 | 0.47 |
| Age band | 40-49 | 0.51 | 0.54 | 0.53 | 0.51 |
| Age band | 50+ | 0.49 | 0.52 | 0.53 | 0.55 |
| Age band | <30 | 0.47 | 0.48 | 0.49 | 0.47 |

</details>

<details>
<summary><b>Words with the largest weights (baseline model)</b></summary>

The notebook shows these for the **baseline**, not the saved model. 492 of its 4,051 weights are not zero. All 51 Job Roles weights are zero. These are patterns in this dataset, not causes, and with a model this close to chance they may be noise.

**Job Description**

| Raises the score | Weight | Lowers the score | Weight |
|---|---|---|---|
| and | 0.0244 | researchers | -0.1548 |
| requires strong analytical | 0.0155 | expert | -0.0728 |
| this role demands | 0.0116 | advice | -0.0564 |
| processes and | 0.0095 | must have deep | -0.0492 |
| and other | 0.0091 | ai systems | -0.0379 |
| you will diagnose | 0.0083 | working | -0.0280 |
| will diagnose | 0.0057 | collaborating with | -0.0201 |
| business operations | 0.0040 | communication and | -0.0189 |
| economic | 0.0023 | compliance | -0.0179 |
| diagnose | 0.0020 | vision | -0.0170 |

**Resume**

| Raises the score | Weight | Lowers the score | Weight |
|---|---|---|---|
| vulnerability analysis | 0.0541 | care with senior | -0.0542 |
| proficient in seo | 0.0517 | in client relations | -0.0445 |
| communication skills | 0.0435 | therapy with | -0.0420 |
| excel with | 0.0395 | encryption | -0.0384 |
| statistics with | 0.0390 | lead generation | -0.0384 |
| pedagogy | 0.0344 | engineering professional | -0.0382 |
| control systems | 0.0336 | professional in | -0.0371 |
| graphic | 0.0335 | learning with | -0.0367 |
| user research | 0.0324 | research | -0.0353 |
| git | 0.0300 | interior | -0.0326 |

</details>

<details>
<summary><b>Can the text reveal a protected attribute?</b></summary>

A separate probe model tries to guess each attribute from the same inputs. A score near chance does not prove that the text carries no signal.

| Attribute | Groups | Chance | Balanced accuracy [95% interval] | Times chance |
|---|---|---|---|---|
| Ethnicity | 21 | 0.048 | 0.047 [0.038, 0.057] | 0.98 |
| Race | 3 | 0.333 | 0.320 [0.300, 0.341] | 0.96 |
| Gender | 2 | 0.500 | 0.491 [0.468, 0.511] | 0.98 |
| Age band | 4 | 0.250 | 0.499 [0.482, 0.514] | 1.99 |

</details>

<details>
<summary><b>What happens when Ethnicity is added back</b></summary>

I trained this comparison model only to measure the effect of Ethnicity. I never save it.

| Measure | With Ethnicity | Baseline (without) |
|---|---|---|
| Cut-off | 0.4778 | 0.4777 |
| Accuracy | 0.530 | 0.530 |
| Balanced accuracy | 0.534 | 0.534 |
| Precision | 0.512 | 0.512 |
| Recall | 0.711 | 0.711 |
| F1 score | 0.596 | 0.596 |
| ROC AUC | 0.540 | 0.540 |
| Average precision | 0.503 | 0.503 |
| Selection rate | 0.676 | 0.676 |
| Ethnicity selection ratio, lowest ÷ highest | 0.698 | 0.698 |

I then gave every test applicant the same Ethnicity, one value at a time, and changed nothing else. The decision changed for 0 of 2,001 applicants (0.0%) for at least one value. The largest change in one applicant's score was 0.000, and the average was 0.000.

The selection rate was 0.676 for every one of the 21 values, because this model gave Ethnicity no weight.

</details>

<details>
<summary><b>Example predictions from the saved model</b></summary>

The notebook scores five test applicants to show how to use the saved model. The cut-off is 0.5109. Five rows say nothing about quality.

| Job role | Score | Decision |
|---|---|---|
| Financial Analyst | 0.5324 | Best Match |
| Supply Chain Manager | 0.5158 | Best Match |
| Supply Chain Manager | 0.5133 | Best Match |
| Database Administrator | 0.5123 | Best Match |
| Database Administrator | 0.5143 | Best Match |

</details>

I left out supporting details: fitting times, iteration counts, the number of group pairs compared and the scores of individual folds. The complete files are in the release zip.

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
| [`docs/v3.0.0/figures`](docs/v3.0.0/figures) | The five charts from the notebook run, and one chart of the saved model by Ethnicity, as Portable Network Graphics (PNG) files |
| [`docs/v3.0.0/ethnicity_chart.py`](docs/v3.0.0/ethnicity_chart.py) | A short script that draws the saved-model chart from the run output |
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

- **The label does not show who is suitable.** The "Best Match" label closely follows Job Role and Gender together. Those two columns alone predict it correctly for 89.7% of the test rows. I found no clear link to resume content. Scores on this page measure agreement with this label, not whether an applicant is suitable. See [What the label follows](#what-the-label-follows).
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
- **One label in the notebook is unclear.** In Sections 9 and 11, "without protected attributes" means the baseline, not the saved model. The saved model also takes no protected attributes as inputs. The Ethnicity chart in Section 11 leaves the saved model out, so I added [one that includes it](#charts).
- **The notebook calculates some baseline intervals twice.** Sections 8 to 11 use one set of 1,000 random samples of the test rows, except that Section 9c uses another. The scores are the same, but the ends of the intervals differ slightly, by up to 0.003 for the five scores that appear in both. The score tables on this page use Section 9c, which treats all three models the same way.
- The notebook's legal notes are dated and are not legal advice. Check the current status before relying on them.

## License

The [Massachusetts Institute of Technology (MIT) License](LICENSE) covers the code. The dataset has its own license, shown above.
