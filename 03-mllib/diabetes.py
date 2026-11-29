"""
Assignment 3: Healthcare Disease Prediction with Spark MLlib.
Pima Indians Diabetes dataset (768 patients, 8 features, binary Outcome).
One file, top to bottom; numbered blocks map to tasks in the brief.

    python diabetes.py
"""
import os, time
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "diabetes.csv")
SEED = 42

def section(title):
    print(f"\n=== {title} " + "=" * (70 - len(title)))

spark = (SparkSession.builder.appName("DiabetesMLlib")
         .master(os.environ.get("SPARK_MASTER", "local[4]"))
         .config("spark.sql.shuffle.partitions", "8").config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("WARN")

# -----------------------------------------------------------------------------
# 1-2. load
section("1-2. load dataset into a DataFrame")
df = spark.read.csv(DATA, header=True, inferSchema=True)
df.printSchema()
print(f"rows = {df.count()}")
df.groupBy("Outcome").count().orderBy("Outcome").show()

# -----------------------------------------------------------------------------
# 3. preprocessing
section("3a. missing / invalid values")
# in Pima, missing measurements are encoded as 0. a glucose / BP / BMI of 0 is
# physiologically impossible, so those zeros are really nulls.
# (Pregnancies = 0 is legit, so it's left alone.)
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df.select([F.sum((F.col(c) == 0).cast("int")).alias(c) for c in ZERO_IS_MISSING]).show()
df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show()  # true nulls: none

section("3b. handle missing values")
for c in ZERO_IS_MISSING:
    df = df.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c).cast("double")))
print("zeros -> null; an Imputer(strategy='median') inside the pipeline fills them.")
print("(median is fit on the training split only, so no test-set leakage)")

section("3c. features and target")
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
LABEL = "Outcome"
df = df.withColumn("Pregnancies", F.col("Pregnancies").cast("double")) \
       .withColumn("Age", F.col("Age").cast("double")) \
       .withColumn("label", F.col(LABEL).cast("double"))
print(f"features ({len(FEATURES)}): {FEATURES}")
print(f"target: {LABEL} (1 = diabetic, 0 = not)")
print("MLlib format = one Vector column 'features' + a double 'label' column (built by the pipeline below)")

# -----------------------------------------------------------------------------
# 6. split (done before fitting anything)
section("6. train / test split (80/20, stratified-ish via seed)")
train, test = df.randomSplit([0.8, 0.2], seed=SEED)
train = train.repartition(4).cache(); test.cache()
print(f"train = {train.count()}, test = {test.count()}")

# -----------------------------------------------------------------------------
# 4-5. pipeline: impute -> assemble -> scale -> model
section("4-5. pipeline + three classifiers")
imputed = [f"{c}_imp" for c in FEATURES]
prep = [
    Imputer(inputCols=FEATURES, outputCols=imputed, strategy="median"),
    VectorAssembler(inputCols=imputed, outputCol="raw_features"),
    StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
]
models = {
    "LogisticRegression":     LogisticRegression(maxIter=100, regParam=0.01),
    "DecisionTreeClassifier": DecisionTreeClassifier(maxDepth=5, seed=SEED),
    "RandomForestClassifier": RandomForestClassifier(numTrees=200, maxDepth=8, seed=SEED),
}
for name in models:
    print(f"  Imputer -> VectorAssembler -> StandardScaler -> {name}")

# -----------------------------------------------------------------------------
# 7-8. train + evaluate
section("7-8. train and evaluate")
ev = lambda m: MulticlassClassificationEvaluator(labelCol="label", metricName=m)
auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
results, fitted = [], {}
for name, clf in models.items():
    t0 = time.time()
    model = Pipeline(stages=prep + [clf]).fit(train)
    secs = time.time() - t0
    pred = model.transform(test)
    row = dict(model=name,
               accuracy=ev("accuracy").evaluate(pred),
               precision=ev("precisionByLabel").setMetricLabel(1.0).evaluate(pred),
               recall=ev("recallByLabel").setMetricLabel(1.0).evaluate(pred),
               f1=ev("fMeasureByLabel").setMetricLabel(1.0).evaluate(pred),
               auc=auc.evaluate(pred), secs=secs)
    results.append(row); fitted[name] = model
    print(f"\n{name}  (trained in {secs:.1f}s)  confusion matrix on test:")
    pred.groupBy("label").pivot("prediction", [0.0, 1.0]).count().orderBy("label") \
        .withColumnRenamed("0.0", "pred_0").withColumnRenamed("1.0", "pred_1").na.fill(0).show()

section("performance comparison (test set, positive class = diabetic)")
hdr = f"| {'Model':<24}| {'Accuracy':>8} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'AUC':>6} |"
print(hdr); print("|" + "-" * 25 + "|" + "-" * 10 + "|" + "-" * 11 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 8 + "|")
for r in results:
    print(f"| {r['model']:<24}| {r['accuracy']:>8.4f} | {r['precision']:>9.4f} | {r['recall']:>6.4f} | {r['f1']:>6.4f} | {r['auc']:>6.4f} |")

# -----------------------------------------------------------------------------
# 9. best model
section("9. best model")
best = max(results, key=lambda r: (r["f1"], r["auc"]))
print(f"best by F1 (tie-break AUC): {best['model']}  F1={best['f1']:.4f}  AUC={best['auc']:.4f}")
print("F1 is the headline metric: the classes are imbalanced (~35% diabetic) and a")
print("missed diabetic (false negative) matters, so accuracy alone would flatter the models.")
best_model = fitted[best["model"]]

rf = fitted["RandomForestClassifier"].stages[-1]
print("\nrandom forest feature importances:")
for f, w in sorted(zip(FEATURES, rf.featureImportances.toArray()), key=lambda x: -x[1]):
    print(f"  {f:<26}{w:.3f}  " + "#" * int(w * 60))

# -----------------------------------------------------------------------------
# 10. predict new patients
section("10. predictions for new patient records")
cols = FEATURES
new_patients = spark.createDataFrame([
    ("P-001", 1.0,  89.0, 66.0, 23.0,  94.0, 28.1, 0.167, 21.0),
    ("P-002", 6.0, 168.0, 88.0, 42.0, 321.0, 38.2, 0.787, 40.0),
    ("P-003", 2.0, 120.0, 70.0,  0.0,   0.0, 31.5, 0.420, 33.0),   # zeros = missing, imputed
    ("P-004", 8.0, 183.0, 64.0,  0.0,   0.0, 23.3, 0.672, 52.0),
    ("P-005", 0.0, 102.0, 75.0, 23.0,   0.0, 22.4, 0.180, 24.0),
], ["PatientID"] + cols)
for c in ZERO_IS_MISSING:
    new_patients = new_patients.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c)))
out = best_model.transform(new_patients)
p1 = F.udf(lambda v: float(v[1]), "double")
out.select("PatientID", "Glucose", "BMI", "Age",
           F.round(p1("probability"), 3).alias("P(diabetic)"),
           F.when(F.col("prediction") == 1, "Diabetic").otherwise("Not diabetic").alias("Prediction")) \
   .show(truncate=False)

# -----------------------------------------------------------------------------
section("11. how MLlib scales")
print(f"""
- the data is a DataFrame split into {train.rdd.getNumPartitions()} partitions; every stage runs per-partition on executors.
- Imputer / StandardScaler fit = one distributed aggregation pass (median via approxQuantile, mean/std via treeAggregate).
- LogisticRegression: each iteration, executors compute gradients on their partitions, the driver
  sums them (treeAggregate) and updates weights (L-BFGS). Data never moves to the driver.
- Decision trees / random forests: features are binned, executors build per-partition histograms
  of label stats for candidate splits, the driver picks the best split; RF trains trees in parallel.
- the Pipeline object is just the recipe: same code runs on local[4] here or on a 100-node
  YARN/Kubernetes cluster by changing --master.
""")

if os.environ.get("HOLD"):
    print(f"Spark UI: {spark.sparkContext.uiWebUrl}  (holding {os.environ['HOLD']}s)")
    time.sleep(int(os.environ["HOLD"]))
spark.stop()
