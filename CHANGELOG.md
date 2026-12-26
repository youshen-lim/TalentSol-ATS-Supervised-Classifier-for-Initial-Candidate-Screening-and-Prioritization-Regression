# Changelog

## v3.0.0 (December 2026): changes from v1

"v1" means the original notebook, kept unchanged at tag `v1.0`. Each entry gives what v1 did, what v3.0.0 does, why, and what the change costs. Section numbers refer to the v3.0.0 notebook. Evidence file names refer to the run output that belongs to the v3.0.0 GitHub release, not to files on `main`.

**The main idea.** v1 asked "which of six models scores best?" but measured most of them on their own training rows. v3.0.0 asks a narrower question, "how well does one simple model work on rows it has not seen, and how does it treat different groups?", and sets up the data so the answer can be trusted.

**Metric of choice.** Recall is still the priority, with the same target of at least 70%, because missing a suitable applicant is the costlier mistake at first screening. As in v1, recall sets the cut-off rather than choosing the hyperparameters. Two things changed: hyperparameters are now chosen by average precision instead of ROC AUC (C7), and every cut-off is now set on out-of-fold scores. v1 used training-row scores for five models and out-of-fold scores for the Weighted Hybrid (E2).

### A. Data

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| A1 | Read the CSV from a fixed Colab path | Finds it in Colab or on Google Drive, or asks for an upload (Section 2) | Works without editing the code | More setup code |
| A2 | Printed summaries and checked for missing values | Stops if any of the nine expected columns or any value is missing, and records the row count and the file's SHA-256 | Ties the results to one exact file | Does not check whether the content is correct |
| A3 | Created an applicant ID, then dropped it with the name | Drops the name and creates no ID | The ID had no use | None |
| A4 | Kept **Ethnicity** as a scoring input "for diversity hiring considerations" | Ethnicity, Race, Gender and Age are never scoring inputs | A screening model must not score people on a protected characteristic | Removing a column does not remove its signal from the text (see E5) |
| A5 | Dropped Age, Gender and Race and never used them again | Keeps them beside the data for the audit. Gender also sets training weights (see D) | You cannot measure group differences without knowing the groups | Protected data must be handled carefully in training |
| A6 | Split Race on "/" into Race1 and Race2, then dropped both | Keeps the second label as one audit value | In this dataset the two parts name the same group, so they are not two races | Relies on how this dataset writes Race |
| A7 | Age dropped | Grouped into under 30, 30-39, 40-49 and 50+ for the audit only | Group rates need groups | Hides differences inside a band |

### B. Split, balance and leakage

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| B1 | **No test split** | 7,999 training and 2,001 test rows, split before any modeling (Section 4) | Gives an estimate of performance on unseen rows, which v1 did not have | Fewer training rows, and one split has some luck in it |
| B2 | Rows with the same content could be in any fold | Rows with identical inputs share a `group_id`, and a group never crosses a split or a fold | An exact copy in training would give away the answer | Similar but not identical text can still cross |
| B3 | Oversampled "Best Match" from 4,850 to 5,150 rows with replacement, before cross validation | No oversampling before the split. The baseline uses `class_weight="balanced"` | The classes were already 48.5% / 51.5%. Oversampling repeated some rows, dropped 1,740 real ones, and put copies in both training and validation folds | Class weights change the score scale, so scores are not probabilities |
| B4 | Saved the oversampled training CSV in the repository | Not produced. The file is removed from `main` | It is not a faithful copy of the data, and v3.0.0 does not use it | Still available at tag `v1.0` |
| B5 | Did not check for repeated content | Reports rows with identical inputs (8), groups with conflicting labels (1), and test resumes that also appear in training with another job (0) | Shows how clean the split is | Finds exact matches only |

### C. Features and models

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| C1 | One scaler over TF-IDF **and** the one hot columns | A separate scaler for each text field. Job Roles are not scaled | Scaling rare 0/1 columns inflates rare roles | Weights cannot be compared with v1 |
| C2 | Word2Vec (100 dimensions) trained once on the full 10,300-row oversampled table, outside cross validation | Removed | It had seen the text of every validation row, and its training was not seeded. Its v1 score was the lowest of the five models scored on training rows | v3.0.0 does not test any semantic embedding |
| C3 | Hybrid and Optimized Hybrid models (TF-IDF plus Word2Vec) | Removed | They depend on the Word2Vec step above. The best was 0.60 in v1's cross validation, the same as TF-IDF alone | The hybrid idea has not been tested on held-out rows |
| C4 | Weighted Hybrid: the average of two TF-IDF models | Removed | It was scored differently from the other five, so it could not be compared, and it was never saved | No ensemble is tested |
| C5 | Tuned C and penalty first, then n-grams using the first result | One search over all three together: 42 settings (Section 5) | The best n-gram range can depend on the penalty. It also runs top to bottom without earlier session state | A longer search. Both text fields must share one n-gram range |
| C6 | C from 0.01 to 100 | C from 0.001 to 10, with finer steps at the low end | With little signal, stronger regularization is the region to search. The saved model chose C = 0.01 | Values above 10 are not tried |
| C7 | Chose settings by ROC AUC | Chooses by average precision | It looks at the top of the ranking, which matters when shortlisting | Depends on the share of positives |
| C8 | Stratified 5-fold cross validation on oversampled rows | Stratified and **grouped** 5-fold, on training rows only | Follows from B1 and B2 | None |
| C9 | Fixed `liblinear` and `penalty` settings | Checks which spelling the installed scikit-learn supports | Newer versions rename these settings | More code. Different versions can give slightly different numbers |

### D. Balancing Gender against the label (new)

**Why it was added.** In this dataset 61.3% of Male rows but only 35.4% of Female rows are labeled "Best Match". A model can learn that pattern through the text. This part tests whether correcting for it during training changes accuracy or the Gender gap.

| # | What v3.0.0 does | Why | Trade-off |
|---|---|---|---|
| D1 | **Reweighting:** each training row gets weight N_g / (2 × N_gy), where N_g is the number of rows of that Gender and N_gy the number with that Gender and label | Each Gender then has equal weight on each label. Every row is kept and there is no randomness | Rows in small cells count for more |
| D2 | **Resampling:** rows are repeated or dropped to reach the same balance | A fair comparison, because both methods aim at the same target | Adds randomness and loses some rows. Five seeds measure this |
| D3 | Both run inside each training fold only. Validation and test rows are never changed | Balancing before the split was one of v1's mistakes | A custom wrapper is needed, with its own checks (Section 4b) |
| D4 | Gender is passed only while training. The saved file is a plain scikit-learn pipeline without the wrapper | Scoring an applicant never needs their Gender | Training is still sex-conscious, and its legal status in hiring is unresolved |
| D5 | The choice is made by a **rule fixed before any result**. Reweighting is the default. Resampling must gain at least 0.01 average precision or cut the Gender gap by at least 0.02, with adjusted p < 0.05, without being worse on the other measure | Stops the choice from following the results | The margins are judgment calls |
| D6 | The choice uses a selection part of the training data (about 25%), not the test rows | Keeps the test rows independent | The two methods are tuned on fewer rows than the baseline |

**Outcome.** Resampling met neither condition (average precision -0.001, adjusted p = 0.91; Gender gap -0.026, adjusted p = 0.89), so the default, reweighting, was saved. This is not evidence that reweighting is better.

### E. Evaluation and fairness

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| E1 | Five models scored on their training rows, one on cross validated scores | All models scored on the same held-out rows (Sections 8 and 9c) | Makes the numbers meaningful and comparable | The scores are much lower |
| E2 | Threshold chosen on training-row scores for five models, and on out-of-fold scores for the Weighted Hybrid | Threshold chosen on out-of-fold training scores to reach 70% recall (Section 6) | A threshold set on remembered rows does not carry over | Slightly optimistic, because the same folds chose the settings |
| E3 | Accuracy, precision, recall, F1, ROC AUC | Adds balanced accuracy, specificity, average precision, Brier score, calibration error, selection rate and 95% intervals | Shows the cost of high recall and how uncertain each number is | More to read |
| E4 | No fairness testing | Selection rate ratio and true positive rate gap for four attributes, with simultaneous intervals and permutation tests (Section 9) | The lowest and highest of 21 groups look far apart by chance alone, so ordinary intervals would mislead | Low power for small groups. Not significant does not mean fair |
| E5 | Proxies not tested | A probe tries to predict each protected attribute from the text (Section 10) | Checks whether the text stands in for a removed column. It does, in part, for age | One simple probe can miss signals |
| E6 | Effect of Ethnicity unknown | A separate model with Ethnicity is trained, compared and never saved (Section 11) | Measures what v1's choice does. In this run Ethnicity got no weight and no decision changed | True for this model only. It does not show Ethnicity never matters |
| E7 | Methods compared by looking at the scores | 36 paired tests with Holm adjustment for multiple tests (Section 9c) | Separates real differences from noise | Not significant does not mean equal |
| E8 | No view of what the model learned | Every weight is saved and the largest are shown (Section 8b) | Makes the model easier to inspect | A weight is an association, not a cause |
| E9 | No legal or policy benchmark mentioned | Compares each selection rate ratio with 0.80, the "four-fifths" benchmark, as a description only | It is a familiar reference point | It is not a legal test, and the EEOC has approved removing it from its regulations. Check the current status |
| E10 | No test rows to reuse | The test rows are also used for the fairness audit, the proxy probe, the comparison with Ethnicity and the paired tests | One held-out set serves the whole audit. None of these uses tunes or chooses a model | Many looks at the same rows weaken broad conclusions |

### F. Saved files and engineering

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| F1 | `optimized_tfidf_logistic_regression_pipeline.joblib`, which needs an Ethnicity column | `model/lr_talentsol_logreg_no_protected_attributes.joblib`, which takes three inputs. The old file is removed from `main` | The old model should not be the one people find first | Code written for v1 will not work. This is why the major version changed |
| F2 | Threshold 0.4996 typed into the prediction script | Threshold in `lr_decision_threshold.json`, with the model's SHA-256 | Checking the hash shows if the model and threshold do not belong together | Two files must stay together |
| F3 | `predict.py` as a notebook cell. In the saved v1 run it stopped because it had no input file | Removed. Section 13 reloads both files and scores five training rows | It required Ethnicity and a fixed threshold | No command line tool |
| F4 | No model card | `lr_model_card.json` with settings, evidence, results and limits | One place to check any claim | Long |
| F5 | Files saved to the session | One folder per run on Google Drive. Each file is written under a temporary name, then renamed, and listed in a manifest with its SHA-256. The last cell zips the folder and unmounts Drive. On Colab the run stops at the start if Drive is not available | A Colab disconnect does not lose finished work, and results can be verified | More code |
| F6 | Checks printed messages and continued | Built-in checks stop the run early if the balancing, metrics, tests or decision rule are wrong | Stops the run when a checked invariant fails and makes calculation or contract errors visible | Not a full test suite |
| F7 | Cells depended on earlier session state | The recorded run executed all 28 code cells from top to bottom, with random seeds derived from one number | The run can be audited and repeated | Exact repeats need compatible package versions and the same runtime behavior |
| F8 | Class histogram and plots for six models | Confusion matrices, precision-recall and ROC curves, and selection rates by Ethnicity, all on test rows | Shows held-out behavior | None |
| F9 | `requirements.txt` was one line with the characters `\n` in it, so `pip install -r` could not read it | Real line breaks. `gensim` and `seaborn` removed, `scipy` added | It never worked | The run did not record its joblib and matplotlib versions, so those have ranges |
| F10 | Installed `gensim` during the run and did not check versions | Checks minimum versions, stops if the loaded and installed versions differ, and records the main versions | Old or mixed packages can change results without warning | joblib and matplotlib versions were not recorded |
| F11 | Settings spread through the cells | One settings block, with `FAST_MODE` for a quick check | Easier to review and test | Quick mode results are not findings |
| F12 | Saved only the chosen model | Also saves the baseline model as a reference, in the run output only | Lets others check the comparison | Must not be mistaken for the main model |
| F13 | Notebook settings show a Google Colab T4 GPU runtime with High-RAM. The README did not mention it | Google Colab v6e-1 TPU runtime with High-RAM, 13 minutes. The code runs on the CPU and does not use the TPU | Honest record of the run. The hardware type was not a modeling choice | A standard CPU runtime was not timed |

### What did not change

The dataset, the prediction target, TF-IDF with up to 2,000 terms per text field, logistic regression, recall as the priority metric with a target of at least 70%, seed 42 and the goal of the project.

## Earlier versions

- **v1.0** (snapshot from November 2026; tag added December 23, 2026): the original work with a README corrected after an audit. The full list of corrections is in [docs/v1.0/README.md](docs/v1.0/README.md#corrections).
- **"v2.0.0"** (July 4, 2025, release tag `AI/ML`): an earlier version of the v1 notebook, which also used Race (Race1 and Race2) as scoring inputs. Despite its number, it is older than v1.0. The July 21, 2025 revision, now at `v1.0`, removed Race.
