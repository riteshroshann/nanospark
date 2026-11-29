# 03-mllib: diabetes prediction with a Spark MLlib pipeline

```bash
python diabetes.py
```

The full run log is in [`out/output.txt`](out/output.txt).

## dataset

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) from the National Institute of Diabetes and Digestive and Kidney Diseases. It covers 768 female patients aged 21 or older, with 8 numeric features and a binary `Outcome` (1 = diabetic). 268 patients (35%) are positive. The copy here is `data/diabetes.csv` (24 KB).

## pipeline

```
CSV → DataFrame → zeros→null → randomSplit(80/20, seed 42)
                                   │
          Pipeline: Imputer(median) → VectorAssembler → StandardScaler → Classifier
                                   │
                    LogisticRegression | DecisionTree | RandomForest(200 trees)
```

**Preprocessing.** In Pima, missing measurements are stored as `0`. That's physiologically impossible for Glucose, BloodPressure, SkinThickness, Insulin and BMI. Counting them turns up 5 / 35 / 227 / 374 / 11 such zeros. They're converted to null and then filled with the **median**. The `Imputer` sits *inside* the pipeline, so its medians are learned from the training split only and nothing leaks from the test set. Pregnancies = 0 is a real value and is left alone. `VectorAssembler` packs the 8 columns into the single `features` vector that MLlib expects, and `StandardScaler` puts them on the same scale, which logistic regression needs.

## results (test set, 123 patients, positive = diabetic)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7967 | **0.7812** | 0.5814 | 0.6667 | **0.8640** |
| **Decision Tree (depth 5)** | **0.8049** | 0.6939 | **0.7907** | **0.7391** | 0.8265 |
| Random Forest (200 trees) | 0.7724 | 0.7027 | 0.6047 | 0.6500 | 0.8430 |

**Best model: Decision Tree**, picked on F1. With imbalanced classes, F1 says more than accuracy, and for screening a missed diabetic (false negative) costs more than a false alarm. The tree catches 79% of the diabetics in the test set, against 58–60% for the other two models.

**How to read the results.**
- Logistic regression has the best AUC (0.864), so it *ranks* patients best. At the default 0.5 threshold, though, it's conservative: high precision, low recall. Lowering the threshold would raise its recall.
- The random forest usually generalizes better than one tree, but on 123 test patients the differences are a few patients either way. A cross-validated comparison (`CrossValidator`) would be the next step.
- Feature importances from the random forest: **Glucose 0.29**, BMI 0.16, Age 0.15, DiabetesPedigree 0.11. Blood pressure and skin thickness carry little signal. This matches the clinical picture.

## predictions for new patients (best model)

| Patient | Glucose | BMI | Age | P(diabetic) | Prediction |
|---|---|---|---|---|---|
| P-001 | 89 | 28.1 | 21 | 0.009 | Not diabetic |
| P-002 | 168 | 38.2 | 40 | 0.870 | Diabetic |
| P-003 | 120 | 31.5 | 33 | 0.600 | Diabetic |
| P-004 | 183 | 23.3 | 52 | 0.765 | Diabetic |
| P-005 | 102 | 22.4 | 24 | 0.009 | Not diabetic |

P-003 and P-004 have missing insulin and skin thickness. The fitted pipeline imputes them automatically, which shows why it's useful to package preprocessing together with the model.

## how MLlib scales

- The training DataFrame is split into partitions (4 here), and every pipeline stage works per partition on the executors.
- `Imputer` and `StandardScaler` each fit with one distributed aggregation pass (approximate quantiles, and mean/variance via `treeAggregate`).
- **Logistic regression (L-BFGS):** in each iteration, every executor computes the gradient on its own partitions and the driver sums those gradients with a tree reduction and updates the weights. The data itself never moves to the driver.
- **Trees and forests:** features are binned once. Executors build per-partition histograms of label statistics for each candidate split, and the driver picks the best split from the merged histograms. A random forest grows many trees in the same passes over the data.
- The `Pipeline` is just a description of the steps, so the same code runs on a laptop (`local[4]`) or on a cluster (YARN / Kubernetes) by changing `--master`.
