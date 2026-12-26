# Changelog

## Version 3.0.0 (v3.0.0), December 2026: changes from version 1 (v1)

"v1" means the original notebook at tag `v1.0`. That notebook has not changed. Each entry gives what v1 did, what v3.0.0 does, why, and what the change costs. Section numbers refer to the v3.0.0 notebook. Evidence file names refer to the run output that belongs to the v3.0.0 GitHub release, not to files on `main`.

**The main idea.** v1 asked "which of six models scores best?" but measured most of them on their own training rows. v3.0.0 asks a narrower question: "how well does one simple model work on rows it has not seen, and how does it treat different groups?" It sets up the data to support a trustworthy answer.

**Metric of choice.** Recall is still the priority, with the same target of at least 70%, because missing a suitable applicant is the costlier mistake at first screening. As in v1, recall sets the cut-off rather than choosing the hyperparameters. Two things changed. First, v3.0.0 chooses hyperparameters by average precision instead of the area under the receiver operating characteristic curve (ROC AUC) (C7). Second, it sets every cut-off on out-of-fold scores. v1 used training-row scores for five models and out-of-fold scores for the Weighted Hybrid (E2).

### A. Data

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| A1 | Read the comma-separated values (CSV) file from a fixed Google Colab path | Finds it in Colab or on Google Drive, or asks for an upload (Section 2) | Works without editing the code | More setup code |
| A2 | Printed summaries and checked for missing values | Stops if any of the nine expected columns or any value is missing. Records the row count and the file's 256-bit Secure Hash Algorithm (SHA-256) value | Ties the results to one exact file | Does not check whether the content is correct |
| A3 | Created an applicant identifier, then dropped it with the name | Drops the name and creates no identifier | The identifier had no use | None |
| A4 | Kept **Ethnicity** as a scoring input "for diversity hiring considerations" | Never uses Ethnicity, Race, Gender or Age as scoring inputs | A screening model must not score people on a protected characteristic | Removing a column does not remove its signal from the text (see E5) |
| A5 | Dropped Age, Gender and Race and never used them again | Keeps them beside the data for the audit. Gender also sets training weights (see D) | You cannot measure group differences without knowing the groups | Training needs careful handling of protected data |
| A6 | Split Race on "/" into Race1 and Race2, then dropped both | Keeps the second label as one audit value | In this dataset the two parts name the same group, so they are not two races | Relies on how this dataset writes Race |
| A7 | Dropped Age | Groups Age into under 30, 30-39, 40-49 and 50+ for the audit only | Group rates need groups | Hides differences inside a band |

### B. Split, balance and leakage

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| B1 | **No test split** | Splits the data into 7,999 training and 2,001 test rows before any modeling (Section 4) | Gives an estimate of performance on unseen rows, which v1 did not have | Fewer training rows, and one split has some luck in it |
| B2 | Rows with the same content could be in any fold | Rows with identical inputs share a `group_id`, and a group never crosses a split or a fold | An exact copy in training would give away the answer | Similar but not identical text can still cross |
| B3 | Oversampled "Best Match" from 4,850 to 5,150 rows with replacement, before cross-validation | No oversampling before the split. The baseline uses `class_weight="balanced"` | The classes were already 48.5% / 51.5%. Oversampling repeated some rows and dropped 1,740 real ones. It also put copies in both training and validation folds | Class weights change the score scale, so scores are not probabilities |
| B4 | Saved the oversampled training CSV in the repository | Does not produce the file. `main` no longer contains it | It is not a faithful copy of the data, and v3.0.0 does not use it | Still available at tag `v1.0` |
| B5 | Did not check for repeated content | Reports rows with identical inputs (8), groups with conflicting labels (1), and test resumes that also appear in training with another job (0) | Shows how clean the split is | Finds exact matches only |

### C. Features and models

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| C1 | Used one scaler over the term frequency-inverse document frequency (TF-IDF) features **and** the one-hot encoded columns | Uses a separate scaler for each text field and does not scale Job Roles | Scaling rare 0/1 columns inflates rare roles | You cannot compare the weights with v1 |
| C2 | Trained Word2Vec (100 dimensions) once on the full 10,300-row oversampled table, outside cross-validation | Removed | It had seen the text of every validation row, and v1 did not seed its training. It also had the lowest score of the five models that v1 scored on training rows | v3.0.0 does not test any semantic embedding |
| C3 | Tested Hybrid and Optimized Hybrid models (TF-IDF plus Word2Vec) | Removed | They depend on the Word2Vec step above. The best scored 0.60 in v1's cross-validation, the same as TF-IDF alone | v3.0.0 does not test the hybrid idea on held-out rows |
| C4 | Tested a Weighted Hybrid, the average of two TF-IDF models | Removed | v1 scored it differently from the other five, so the results did not support a comparison. v1 also never saved it | v3.0.0 does not test any ensemble |
| C5 | Tuned the regularization setting (C) and the penalty first. Then used that result to tune the length of word sequences (the n-gram range) | Searches all three together, with 42 settings (Section 5) | The best n-gram range can depend on the penalty. One search also needs no earlier session state | A longer search. Both text fields must share one n-gram range |
| C6 | Tried C from 0.01 to 100 | Tries C from 0.001 to 10, with finer steps at the low end | With little signal, stronger regularization is the region to search. The saved model chose C = 0.01 | v3.0.0 does not try values above 10 |
| C7 | Chose settings by ROC AUC | Chooses by average precision | It looks at the top of the ranking, which matters when shortlisting | Depends on the share of positives |
| C8 | Used stratified 5-fold cross-validation on oversampled rows | Uses stratified and **grouped** 5-fold cross-validation on training rows only | Follows from B1 and B2 | None |
| C9 | Used fixed `liblinear` and `penalty` settings | Checks which setting names the installed scikit-learn supports | Newer versions rename these settings | More code. Different versions can give slightly different numbers |

### D. Balancing Gender against the label (new)

**Why I added it.** In this dataset, 61.3% of Male rows but only 35.4% of Female rows carry the label "Best Match". A model can learn that pattern through the text. This part tests whether correcting for it during training changes accuracy or the Gender gap.

| # | What v3.0.0 does | Why | Trade-off |
|---|---|---|---|
| D1 | **Reweighting:** each training row gets weight N_g / (2 × N_gy). N_g is the number of rows with that Gender. N_gy is the number with that Gender and label | Each Gender then has equal weight on each label. The method keeps every row and has no randomness | Rows in small cells count for more |
| D2 | **Resampling:** this method repeats or drops rows to reach the same balance | A fair comparison, because both methods aim at the same target | Adds randomness and loses some rows. Five seeds measure this |
| D3 | Both run inside each training fold only. They never change validation or test rows | Balancing before the split was one of v1's mistakes | This needs a custom wrapper with its own checks (Section 4b) |
| D4 | The pipeline receives Gender only during training. The saved file is a plain scikit-learn pipeline without the wrapper | Scoring an applicant never needs their Gender | Training is still sex-conscious, and its legal status in hiring is unresolved |
| D5 | A **rule I fixed before seeing any result** makes the choice. Reweighting is the default. To replace it, resampling must gain at least 0.01 average precision or cut the Gender gap by at least 0.02. Either improvement needs an adjusted probability value (p-value) below 0.05. Resampling must also not be worse on the other measure | Stops the choice from following the results | The margins are judgment calls |
| D6 | The choice uses a selection part of the training data (about 25%), not the test rows | Keeps the test rows independent | The two methods have fewer tuning rows than the baseline |

**Outcome.** Resampling met neither condition. Compared with reweighting, the difference was -0.001 in average precision (adjusted p-value 0.91) and -0.026 in the Gender gap (adjusted p-value 0.89). The notebook therefore saved the default, reweighting. This is not evidence that reweighting is better.

### E. Evaluation and fairness

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| E1 | Scored five models on their training rows and one on cross-validated scores | Scores all models on the same held-out rows (Sections 8 and 9c) | Makes the numbers meaningful and comparable | The scores are much lower |
| E2 | Chose the threshold on training-row scores for five models, and on out-of-fold scores for the Weighted Hybrid | Chooses the threshold on out-of-fold training scores to reach 70% recall (Section 6) | A threshold set on training rows does not carry over | Slightly optimistic, because the same folds chose the settings |
| E3 | Reported accuracy, precision, recall, F1 score (the harmonic mean of precision and recall) and ROC AUC | Adds balanced accuracy, specificity, average precision, Brier score, calibration error, selection rate and 95% intervals | Shows the cost of high recall and how uncertain each number is | More to read |
| E4 | Did not test fairness | Reports the selection rate ratio and true positive rate gap for four attributes. Adds simultaneous intervals and permutation tests (Section 9) | The lowest and highest of 21 groups look far apart by chance alone, so ordinary intervals would mislead | Low power for small groups. Not significant does not mean fair |
| E5 | Did not test proxies | A probe tries to predict each protected attribute from the text (Section 10) | Checks whether the text stands in for a removed column. It does, in part, for age | One simple probe can miss signals |
| E6 | Did not measure the effect of Ethnicity | Trains and compares a separate model with Ethnicity, but never saves it (Section 11) | Measures what v1's choice does. In this run Ethnicity got no weight and no decision changed | True for this model only. It does not show Ethnicity never matters |
| E7 | Compared methods by looking at the scores | Runs 36 paired tests with Holm adjustment for multiple tests (Section 9c) | Separates real differences from noise | Not significant does not mean equal |
| E8 | Did not show what the model learned | Saves every weight and shows the largest (Section 8b) | Makes the model easier to inspect | A weight is an association, not a cause |
| E9 | Did not mention a legal or policy benchmark | Compares each selection rate ratio with 0.80, the "four-fifths" benchmark, as a description only | It is a familiar reference point | It is not a legal test. The United States Equal Employment Opportunity Commission (EEOC) has approved removing it from its regulations. Check the current status |
| E10 | Had no test rows to reuse | Also uses the test rows for the fairness audit, the proxy probe, the comparison with Ethnicity and the paired tests | One held-out set serves the whole audit. None of these analyses tunes or chooses a model | Many looks at the same rows weaken broad conclusions |

### F. Saved files and engineering

| # | v1 | v3.0.0 | Why | Trade-off |
|---|---|---|---|---|
| F1 | `optimized_tfidf_logistic_regression_pipeline.joblib`, which needs an Ethnicity column | `model/lr_talentsol_logreg_no_protected_attributes.joblib`, which takes three inputs. `main` no longer contains the old file | The old model should not be the one people find first | Code written for v1 will not work. This is why the major version changed |
| F2 | Typed the threshold 0.4996 into the prediction script | Keeps the threshold in `lr_decision_threshold.json`, with the model's SHA-256 value | Checking the hash shows if the model and threshold do not belong together | Two files must stay together |
| F3 | Kept `predict.py` as a notebook cell. In the saved v1 run, it stopped because it had no input file | v3.0.0 has no `predict.py`. Section 13 of the notebook reloads both files and scores five training rows | It required Ethnicity and a fixed threshold | v3.0.0 has no command line tool |
| F4 | Had no model card | Adds `lr_model_card.json` with settings, evidence, results and limits | One place to check any claim | Long |
| F5 | Saved files to the session | Creates one folder per run on Google Drive. Writes each file under a temporary name, then renames it and lists it in a manifest with its SHA-256 value. The last cell zips the folder and unmounts Drive. On Colab, the run stops at the start if Drive is not available | A Colab disconnect does not lose finished work, and you can verify the results | More code |
| F6 | Printed messages when a check failed, and continued | Stops the run when a built-in check of the balancing, metrics, tests or decision rule fails | This exposes calculation errors and broken input or output contracts | Not a full test suite |
| F7 | Cells depended on earlier session state | The recorded run executed all 28 code cells from top to bottom. One number sets all the random seeds | Supports auditing and repetition | Exact repeats need compatible package versions and the same runtime behavior |
| F8 | Plotted a class histogram and charts for six models | Plots confusion matrices, precision-recall and receiver operating characteristic curves, and selection rates by Ethnicity, all on test rows | Shows held-out behavior | None |
| F9 | Had a one-line `requirements.txt` with the characters `\n` in it, so `pip install -r` could not read it | Uses real line breaks, removes `gensim` and `seaborn`, and adds `scipy` | The old file never worked | The run did not record its joblib and matplotlib versions, so those have ranges |
| F10 | Installed `gensim` during the run and did not check versions | Checks minimum versions, stops if the loaded and installed versions differ, and records the main versions | Old or mixed packages can change results without warning | The run did not record its joblib and matplotlib versions |
| F11 | Spread its settings through the cells | Uses one settings block, with `FAST_MODE` for a quick check | Easier to review and test | Quick mode results are not findings |
| F12 | Saved only the chosen model | Also saves the baseline model as a reference, in the run output only | Lets others check the comparison | Risk of mistaking it for the main model |
| F13 | Its notebook settings show a Google Colab T4 graphics processing unit (GPU) runtime with high random access memory (High-RAM). The README did not mention it | Ran for 13 minutes on a Google Colab v6e-1 tensor processing unit (TPU) runtime with High-RAM. The code runs on the central processing unit (CPU) and does not use the TPU | Honest record of the run. The hardware type was not a modeling choice | I have not timed a standard CPU runtime |

### What did not change

These parts are the same as in v1:

- the dataset, the prediction target and the goal of the project
- TF-IDF with up to 2,000 terms per text field, and logistic regression
- recall as the priority metric, with a target of at least 70%
- the random seed, 42

## Earlier versions

- **Version 1.0 (v1.0)**, snapshot from November 2026; tag added December 23, 2026. This is the original work, with a README I corrected after an audit. [docs/v1.0/README.md](docs/v1.0/README.md#corrections) has the full list of corrections.
- **Version 2.0.0 (titled "v2.0.0")**, July 4, 2025, release tag `AI/ML`. This is an earlier version of the v1 notebook, which also used Race (Race1 and Race2) as scoring inputs. Despite its number, it is older than v1.0. The July 21, 2025 revision, now at `v1.0`, removed Race.
