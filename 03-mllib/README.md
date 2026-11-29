# Assignment 3: Machine learning pipeline using Spark MLlib

**Big Data Analytics (23AID302) · Ritesh Roshan Sahoo · Roll No. 24036**

*Healthcare Disease Prediction Using Apache Spark MLlib*

```bash
python diabetes.py           # full run: 165 cross-validation fits, ~4 min on 4 cores
python diabetes.py --fast    # 1 config per model (what CI runs), ~1 min
```

Outputs: [`out/output.txt`](out/output.txt) (full log), [`out/metrics.json`](out/metrics.json) (every number below), [`out/roc_pr.png`](out/roc_pr.png) (ROC and precision–recall curves). The tuned pipeline is saved to `out/best_model/` and reloaded before it scores new patients.

## dataset

**Pima Indians Diabetes Database** (National Institute of Diabetes and Digestive and Kidney Diseases; originally published in the UCI Machine Learning Repository). The file was downloaded from [this public mirror](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv) (headerless CSV); `data/diabetes.csv` is the same 768 rows with column names added. It has 768 female patients of Pima heritage aged 21 or older, 8 clinical features, and a binary `Outcome`. 268 patients (34.9%) are diabetic.

## methodology

```
CSV ─► DataFrame ─► impossible zeros → null ─► stratified 80/20 split (sampleBy, seed 42)
                                                      │
                     train (645) ──────────────────────┤                test (123)
                        │                                                   │
   Pipeline: Imputer(median) → VectorAssembler → StandardScaler → model     │
                        │                                                   │
   CrossValidator, 5 folds, metric = ROC AUC, grid per model                │
                        │                                                   │
   threshold = argmax F1 on out-of-fold predictions                         │
                        │                                                   │
   best pipeline ──────────────────────── evaluated once ───────────────────┘
                                            (+ bootstrap 95% CIs, B = 1000)
```

| decision | why |
|---|---|
| treat 0 as missing for Glucose, BloodPressure, SkinThickness, Insulin, BMI | physiologically impossible values: 5 / 35 / 227 / 374 / 11 rows. Pregnancies = 0 is real and is left alone |
| `Imputer` **inside** the pipeline | the medians are learned per training fold, so validation and test rows never leak into preprocessing |
| stratified split with `sampleBy` | with only 768 rows, `randomSplit` can drift the class ratio; the train and test sets both stay close to 35% positive |
| tune every model with 5-fold CV | one train/test split on 123 test rows is too noisy to choose between models; CV uses all 645 training rows |
| select by **CV AUC**, report test metrics | the test set plays no part in any choice, so its numbers are an honest estimate |
| threshold from **out-of-fold** predictions | 0.5 is arbitrary; screening values recall, so each model gets the F1-maximising threshold, learned without touching test |
| bootstrap confidence intervals | 123 patients is small, and the intervals show how much of a gap between models is noise |

**Search space (55 configurations, 165 fits).** LR: `regParam` ∈ {0, 0.01, 0.1} × `elasticNetParam` ∈ {0, 0.5, 1}. DT: `maxDepth` ∈ {3, 4, 5, 7} × `minInstancesPerNode` ∈ {1, 10, 20}. RF: `numTrees` ∈ {100, 300} × `maxDepth` ∈ {4, 6, 8} × `featureSubsetStrategy` ∈ {sqrt, onethird}.

## results

**Model selection, 5-fold CV on train:**

| Model | CV ROC AUC | best hyperparameters |
|---|---|---|
| **Random Forest** | **0.849 ± 0.022** | 100 trees, depth 6, sqrt features |
| Logistic Regression | 0.846 ± 0.030 | regParam 0.01, L1 (elasticNet 1.0) |
| Decision Tree | 0.711 ± 0.070 | depth 4, min 10 rows per leaf |

**Held-out test set** (123 patients, 37.4% positive; positive class = diabetic):

| Model | threshold | Accuracy | Precision | Recall | F1 (95% CI) | ROC AUC (95% CI) |
|---|---|---|---|---|---|---|
| **Random Forest** | 0.39 | **0.764** | **0.655** | 0.783 | **0.713** (0.60–0.80) | **0.825** (0.75–0.89) |
| Logistic Regression | 0.26 | 0.732 | 0.600 | **0.848** | 0.703 (0.60–0.79) | 0.806 (0.72–0.88) |
| Decision Tree | 0.38 | 0.707 | 0.596 | 0.674 | 0.633 (0.51–0.74) | 0.740 (0.65–0.83) |
| *majority-class baseline* | – | 0.626 | – | 0 | 0 | 0.5 |

Confusion matrices (rows actual 0/1, columns predicted 0/1): RF `[[58 19] [10 36]]`, LR `[[51 26] [7 39]]`, DT `[[56 21] [15 31]]`.

![ROC and PR curves](out/roc_pr.png)

## interpretation

- **Best model: Random Forest.** It has the highest CV AUC, which is the selection criterion, and it also leads on test accuracy, precision, F1 and AUC. Logistic regression is statistically tied with it: the CV AUCs are within one standard deviation and the test confidence intervals overlap almost completely. The honest conclusion is "RF ≈ LR, both clearly better than a single tree".
- **The threshold matters as much as the model.** At the default 0.5, RF catches only 52% of diabetics (F1 0.571). At the CV-chosen threshold of 0.39 it catches **78%** (F1 0.713), at a cost of 19 false alarms out of 77 non-diabetics. For a screening tool that's the right trade, since a missed diabetic costs more than a follow-up test. LR at 0.26 reaches 85% recall if missing fewer cases matters more than precision.
- **The single Decision Tree is unstable.** Its CV standard deviation (±0.070) is 3x that of RF. Averaging hundreds of de-correlated trees, as a random forest does, removes most of that variance.
- **What drives the predictions.** Both models agree: **Glucose** dominates (RF importance 0.39, LR standardised coefficient +1.08), followed by **BMI** and **Age**. Blood pressure and skin thickness add almost nothing. LR's L1 penalty drives BloodPressure's coefficient to 0. This matches the clinical picture, where plasma glucose is the diagnostic criterion itself.
- **Limitations.** The dataset is small (768 rows) and comes from one specific population, and Insulin is 49% imputed. These are good numbers for a teaching dataset, not a clinical tool.

## predictions for new patients (saved and reloaded RF pipeline, threshold 0.39)

| Patient | Glucose | BMI | Age | P(diabetic) | Prediction |
|---|---|---|---|---|---|
| P-001 | 89 | 28.1 | 21 | 0.031 | Not diabetic |
| P-002 | 168 | 38.2 | 40 | 0.857 | Diabetic |
| P-003 | 120 | 31.5 | 33 | 0.429 | Diabetic |
| P-004 | 183 | 23.3 | 52 | 0.713 | Diabetic |
| P-005 | 102 | 22.4 | 24 | 0.037 | Not diabetic |

P-003 and P-004 have insulin and skin thickness missing (entered as 0). The saved pipeline imputes them with the training medians automatically, which is why preprocessing ships inside the model.

## how MLlib scales

- The training DataFrame is split into partitions (4 here), and every pipeline stage runs per partition on the executors. Fitting `Imputer` and `StandardScaler` each takes one distributed aggregation pass (`approxQuantile`, and mean/variance via `treeAggregate`).
- **Logistic regression (L-BFGS):** in each iteration, every executor computes loss and gradient on its own partitions, and the driver combines them with a tree reduction. Only an 8-dimensional vector crosses the network, never the data.
- **Trees and forests:** features are binned once. Executors build per-partition histograms of label statistics for candidate splits, and the driver picks the best split per node. A forest grows many trees in the same passes over the data.
- `CrossValidator(parallelism=4)` trains several (configuration, fold) models concurrently on the same cluster.
- The `Pipeline` is the unit of deployment: saved, reloaded and applied to new rows unchanged. The same code runs on `local[4]` or a YARN or Kubernetes cluster just by changing `--master`.
