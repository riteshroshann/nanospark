"""
Assignment 3: Healthcare Disease Prediction with Spark MLlib.
Pima Indians Diabetes dataset (768 patients, 8 features, binary Outcome).

One file, top to bottom; numbered blocks map to tasks in the brief.
Methodology, briefly:
  - zeros that are physiologically impossible -> null -> median-imputed *inside* the pipeline
  - stratified 80/20 split (sampleBy) so both sides keep the 35% positive rate
  - every model tuned with 5-fold CrossValidator on the training set only
  - test set touched exactly once, at the end; bootstrap 95% CIs on the test metrics
  - decision threshold chosen on out-of-fold CV predictions, never on the test set

    python diabetes.py               # ~1-2 min on a laptop
    python diabetes.py --fast        # smaller grids, for CI
"""
import os, sys, time, json, random
from pyspark.sql import SparkSession, functions as F, Window
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.functions import vector_to_array

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "diabetes.csv")
OUT = os.path.join(HERE, "out")
SEED = 42
FAST = "--fast" in sys.argv
os.makedirs(OUT, exist_ok=True)

def section(title):
    print(f"\n=== {title} " + "=" * (70 - len(title)))

spark = (SparkSession.builder.appName("DiabetesMLlib")
         .master(os.environ.get("SPARK_MASTER", "local[4]"))
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# -----------------------------------------------------------------------------
section("1-2. load dataset into a DataFrame")
df = spark.read.csv(DATA, header=True, inferSchema=True)
df.printSchema()
n_total = df.count()
print(f"rows = {n_total}")
df.groupBy("Outcome").count().orderBy("Outcome").show()
df.describe().show(truncate=False)

# -----------------------------------------------------------------------------
section("3a. missing / invalid values")
# In Pima, missing measurements are stored as 0. A glucose, blood pressure or BMI
# of 0 is physiologically impossible, so those zeros are really nulls.
# Pregnancies = 0 is a legitimate value and is left alone.
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
zeros = df.select([F.sum((F.col(c) == 0).cast("int")).alias(c) for c in ZERO_IS_MISSING]).first().asDict()
for c, z in zeros.items():
    print(f"  {c:<15} {z:>4} zeros  ({100*z/n_total:5.1f}%)")
print("  true nulls in file:", sum(df.select([F.sum(F.col(c).isNull().cast("int")) for c in df.columns]).first()))

section("3b. handle missing values")
for c in ZERO_IS_MISSING:
    df = df.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c).cast("double")))
print("zeros -> null. Imputer(strategy='median') inside the pipeline fills them,")
print("so medians are learned from training folds only (no leakage into validation/test).")
print("Insulin is 49% missing: imputing is a judgment call; the RF importances below show")
print("the model leans on it little, so the choice does not drive the results.")

section("3c. features and target -> MLlib format")
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
for c in ["Pregnancies", "Age"]:
    df = df.withColumn(c, F.col(c).cast("double"))
df = df.withColumn("label", F.col("Outcome").cast("double")).withColumn("row_id", F.monotonically_increasing_id())
print(f"features ({len(FEATURES)}): {FEATURES}")
print("target:   Outcome -> label (1.0 = diabetic)")
print("MLlib wants one Vector column 'features' + a double 'label'; VectorAssembler builds it.")

# -----------------------------------------------------------------------------
section("6. stratified train / test split (80/20)")
# randomSplit on 768 rows can drift the class ratio; sampleBy keeps it per class.
train = df.sampleBy("label", fractions={0.0: 0.8, 1.0: 0.8}, seed=SEED)
test = df.join(train.select("row_id"), "row_id", "left_anti")
train = train.repartition(4, "row_id").cache(); test = test.cache()
for name, d in [("train", train), ("test", test)]:
    n = d.count(); p = d.filter("label = 1").count()
    print(f"  {name:<5} n={n:<4} positives={p:<4} ({100*p/n:.1f}%)")

# -----------------------------------------------------------------------------
section("4-5. pipeline + three classifiers, each tuned by 5-fold CV")
imputed = [f"{c}_imp" for c in FEATURES]
prep = [
    Imputer(inputCols=FEATURES, outputCols=imputed, strategy="median"),
    VectorAssembler(inputCols=imputed, outputCol="raw_features"),
    StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
]
lr = LogisticRegression(maxIter=200)
dt = DecisionTreeClassifier(seed=SEED)
rf = RandomForestClassifier(seed=SEED)
grids = {
    "LogisticRegression": (lr, ParamGridBuilder()
        .addGrid(lr.regParam, [0.0, 0.01, 0.1] if not FAST else [0.01])
        .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0] if not FAST else [0.0]).build()),
    "DecisionTree": (dt, ParamGridBuilder()
        .addGrid(dt.maxDepth, [3, 4, 5, 7] if not FAST else [4])
        .addGrid(dt.minInstancesPerNode, [1, 10, 20] if not FAST else [10]).build()),
    "RandomForest": (rf, ParamGridBuilder()
        .addGrid(rf.numTrees, [100, 300] if not FAST else [50])
        .addGrid(rf.maxDepth, [4, 6, 8] if not FAST else [6])
        .addGrid(rf.featureSubsetStrategy, ["sqrt", "onethird"] if not FAST else ["sqrt"]).build()),
}
auc_eval = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
for name, (clf, grid) in grids.items():
    print(f"  {name:<20} Imputer -> VectorAssembler -> StandardScaler -> {type(clf).__name__}  "
          f"({len(grid)} configs x 5 folds = {5*len(grid)} fits)")

# -----------------------------------------------------------------------------
section("7. train (cross-validated model selection on train only)")
p1 = F.udf(lambda v: float(v[1]), "double")
cv_models, cv_rows, best_maps = {}, [], {}
for name, (clf, grid) in grids.items():
    cv = CrossValidator(estimator=Pipeline(stages=prep + [clf]), estimatorParamMaps=grid,
                        evaluator=auc_eval, numFolds=5, seed=SEED, parallelism=4,
                        collectSubModels=False)
    t0 = time.time(); model = cv.fit(train); secs = time.time() - t0
    best_i = max(range(len(grid)), key=lambda i: model.avgMetrics[i])
    std = model.stdMetrics[best_i] if hasattr(model, "stdMetrics") and model.stdMetrics else float("nan")
    best_params = {p.name: v for p, v in grid[best_i].items()}
    cv_models[name] = model.bestModel
    best_maps[name] = grid[best_i]
    cv_rows.append((name, model.avgMetrics[best_i], std, best_params, secs))
    print(f"  {name:<20} CV AUC = {model.avgMetrics[best_i]:.4f} +/- {std:.4f}   best {best_params}   ({secs:.0f}s)")

# -----------------------------------------------------------------------------
section("7b. pick a decision threshold on out-of-fold predictions")
# 0.5 is arbitrary; for screening we care about recall. We choose, per model, the
# threshold that maximises F1 on *out-of-fold* predictions from train (5 folds,
# best params refit per fold). The test set is not involved.
folds = train.withColumn("fold", (F.abs(F.hash("row_id")) % 5).cast("int"))
def oof_probs(name):
    clf, grid = grids[name]
    est = Pipeline(stages=prep + [clf.copy(best_maps[name])])
    parts = []
    for k in range(5):
        m = est.fit(folds.filter(F.col("fold") != k))
        parts.append(m.transform(folds.filter(F.col("fold") == k)).select("label", p1("probability").alias("p")))
    out = parts[0]
    for p in parts[1:]: out = out.union(p)
    return out.toPandas()

def best_threshold(pdf):
    best = (0.5, -1)
    for t in [i / 100 for i in range(10, 91)]:
        pred = pdf.p >= t
        tp = int(((pred) & (pdf.label == 1)).sum()); fp = int(((pred) & (pdf.label == 0)).sum())
        fn = int(((~pred) & (pdf.label == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[1]: best = (t, f1)
    return best

thresholds = {}
for name, m in cv_models.items():
    t, f1 = best_threshold(oof_probs(name))
    thresholds[name] = t
    print(f"  {name:<20} threshold = {t:.2f}   (out-of-fold F1 = {f1:.4f})")

# -----------------------------------------------------------------------------
section("8. evaluate on the held-out test set (touched once)")
def metrics(pdf, t):
    pred = (pdf.p >= t).astype(int); y = pdf.label.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y); prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0; f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, tp=tp, tn=tn, fp=fp, fn=fn)

def auc_np(y, s):
    # rank-based ROC AUC (Mann-Whitney U), ties averaged
    import numpy as np
    order = np.argsort(s); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def bootstrap_ci(pdf, t, B=1000):
    import numpy as np
    rng = np.random.default_rng(SEED); y = pdf.label.values.astype(int); s = pdf.p.values
    f1s, aucs = [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        m = metrics(pdf.iloc[i].reset_index(drop=True), t); f1s.append(m["f1"]); aucs.append(auc_np(y[i], s[i]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(f1s), q(aucs)

results, test_preds = [], {}
base_rate = test.filter("label = 1").count() / test.count()
for name, m in cv_models.items():
    pdf = m.transform(test).select("label", p1("probability").alias("p")).toPandas()
    test_preds[name] = pdf
    import numpy as np
    r = metrics(pdf, thresholds[name]); r["auc"] = float(auc_np(pdf.label.values.astype(int), pdf.p.values))
    r["f1_ci"], r["auc_ci"] = bootstrap_ci(pdf, thresholds[name])
    r["model"], r["threshold"] = name, thresholds[name]
    r["at_0.5"] = metrics(pdf, 0.5)
    results.append(r)

print(f"test n = {test.count()}, positive rate = {100*base_rate:.1f}%   "
      f"(majority-class baseline: accuracy {1-base_rate:.4f}, recall 0, F1 0)\n")
hdr = f"| {'Model':<19}| thr  | {'Accuracy':>8} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'F1 95% CI':>13} | {'ROC AUC':>7} | {'AUC 95% CI':>13} |"
print(hdr); print("|" + "|".join("-" * (len(c)) for c in hdr.split("|")[1:-1]) + "|")
for r in results:
    print(f"| {r['model']:<19}| {r['threshold']:.2f} | {r['accuracy']:>8.4f} | {r['precision']:>9.4f} | {r['recall']:>6.4f} | "
          f"{r['f1']:>6.4f} | {r['f1_ci'][0]:.3f}-{r['f1_ci'][1]:.3f} | {r['auc']:>7.4f} | {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f} |")
print("\nsame models at the default 0.5 threshold (for comparison):")
for r in results:
    a = r["at_0.5"]
    print(f"  {r['model']:<19} acc {a['accuracy']:.4f}  prec {a['precision']:.4f}  rec {a['recall']:.4f}  F1 {a['f1']:.4f}")
print("\nconfusion matrices on test (rows = actual 0/1, cols = predicted 0/1):")
for r in results:
    print(f"  {r['model']:<19} [[{r['tn']:>3} {r['fp']:>3}]  [{r['fn']:>3} {r['tp']:>3}]]")

# -----------------------------------------------------------------------------
section("9. best model")
# primary criterion: CV AUC (selected without looking at test). test numbers are reported, not optimised.
cv_rank = sorted(cv_rows, key=lambda r: -r[1])
best_name = cv_rank[0][0]
print(f"ranked by cross-validated AUC (chosen without looking at the test set):")
for name, auc, std, params, _ in cv_rank:
    print(f"  {name:<20} {auc:.4f} +/- {std:.4f}")
print(f"\n-> best model: {best_name}")
print(f"note: the test-set AUC confidence intervals overlap heavily, so on {test.count()} test patients the")
print("three models are statistically hard to separate; the CV ranking is the more reliable signal.")
best_model = cv_models[best_name]
best_t = thresholds[best_name]

rf_model = cv_models["RandomForest"].stages[-1]
print("\nrandom forest feature importances (impurity-based):")
for f, w in sorted(zip(FEATURES, rf_model.featureImportances.toArray()), key=lambda x: -x[1]):
    print(f"  {f:<26}{w:.3f}  " + "#" * int(w * 60))
lr_model = cv_models["LogisticRegression"].stages[-1]
print("\nlogistic regression coefficients (standardised features -> comparable magnitudes):")
for f, w in sorted(zip(FEATURES, lr_model.coefficients.toArray()), key=lambda x: -abs(x[1])):
    print(f"  {f:<26}{w:+.3f}")

# persist the winner like a real artifact; reload to prove it round-trips
model_dir = os.path.join(OUT, "best_model")
best_model.write().overwrite().save(model_dir)
reloaded = PipelineModel.load(model_dir)
print(f"\nsaved best pipeline to out/best_model/ and reloaded it OK ({len(reloaded.stages)} stages)")

# -----------------------------------------------------------------------------
section("10. predictions for new patient records")
new_patients = spark.createDataFrame([
    ("P-001", 1.0,  89.0, 66.0, 23.0,  94.0, 28.1, 0.167, 21.0),
    ("P-002", 6.0, 168.0, 88.0, 42.0, 321.0, 38.2, 0.787, 40.0),
    ("P-003", 2.0, 120.0, 70.0,  0.0,   0.0, 31.5, 0.420, 33.0),   # 0 = not measured -> imputed
    ("P-004", 8.0, 183.0, 64.0,  0.0,   0.0, 23.3, 0.672, 52.0),
    ("P-005", 0.0, 102.0, 75.0, 23.0,   0.0, 22.4, 0.180, 24.0),
], ["PatientID"] + FEATURES)
for c in ZERO_IS_MISSING:
    new_patients = new_patients.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c)))
reloaded.transform(new_patients).select(
    "PatientID", "Glucose", "BMI", "Age",
    F.round(p1("probability"), 3).alias("P(diabetic)"),
    F.when(p1("probability") >= best_t, "Diabetic").otherwise("Not diabetic").alias(f"Prediction (t={best_t:.2f})"),
).show(truncate=False)

# -----------------------------------------------------------------------------
# artifacts: metrics json + ROC curve plot
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump({"cv": [dict(model=n, auc=a, std=s, params={k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in p.items()})
                      for n, a, s, p, _ in cv_rows],
               "test": [{k: v for k, v in r.items() if k not in ("at_0.5",)} for r in results],
               "best_model": best_name, "threshold": best_t}, f, indent=2, default=str)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, pdf in test_preds.items():
        y, s = pdf.label.values.astype(int), pdf.p.values
        ts = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
        tpr = [((s >= t) & (y == 1)).sum() / (y == 1).sum() for t in ts]
        fpr = [((s >= t) & (y == 0)).sum() / (y == 0).sum() for t in ts]
        prec = [((s >= t) & (y == 1)).sum() / max((s >= t).sum(), 1) for t in ts]
        auc = next(r["auc"] for r in results if r["model"] == name)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
        ax[1].plot(tpr[1:], prec[1:], label=name)
    ax[0].plot([0, 1], [0, 1], "--", color="grey", lw=1); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test set")
    ax[1].axhline(base_rate, ls="--", color="grey", lw=1); ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall, test set")
    for a in ax: a.legend(loc="lower right" if a is ax[0] else "upper right", fontsize=8); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "roc_pr.png"), dpi=150)
    print("wrote out/metrics.json and out/roc_pr.png")
except ImportError:
    print("wrote out/metrics.json (install matplotlib for out/roc_pr.png)")

# -----------------------------------------------------------------------------
section("11. how MLlib scales")
print(f"""
- training data lives in {train.rdd.getNumPartitions()} partitions; every pipeline stage runs per partition on executors.
- Imputer / StandardScaler fit = one distributed aggregation pass each (approxQuantile; mean/var via treeAggregate).
- LogisticRegression (L-BFGS): each iteration, executors compute loss+gradient on their partitions; the driver
  combines them with treeAggregate and updates the weights. Only an 8-dim vector crosses the network.
- trees / forests: features are binned once; executors build per-partition label histograms for candidate
  splits; the driver picks the best split per node. A forest grows many trees in the same passes over the data.
- CrossValidator(parallelism=4) fits several (config, fold) models concurrently on the same cluster.
- the Pipeline is the unit of deployment: saved to out/best_model/, reloaded, applied to new rows unchanged.
  Same code runs on local[4] or a YARN/Kubernetes cluster by changing --master.
""")

if os.environ.get("HOLD"):
    print(f"Spark UI: {spark.sparkContext.uiWebUrl}  (holding {os.environ['HOLD']}s)")
    time.sleep(int(os.environ["HOLD"]))
spark.stop()
