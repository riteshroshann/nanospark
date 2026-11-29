# nanospark

**Big Data Analytics (23AID302): Assignments 1–3**
**Ritesh Roshan Sahoo · Roll No. 24036**

[![ci](https://github.com/riteshroshann/nanospark/actions/workflows/ci.yml/badge.svg)](https://github.com/riteshroshann/nanospark/actions/workflows/ci.yml)

The smallest repo that takes you from Spark RDDs to DataFrames to an MLlib pipeline. Each assignment is one file you can read top to bottom. Every claim in the write-ups comes from a measured number in the committed output, and CI re-runs all three assignments on every push.

| # | Assignment | Code | Headline result |
|---|---|---|---|
| 1 | Scala programming & RDDs: student performance | [`01-rdd/`](01-rdd) | all RDD answers checked against plain Scala collections; on 1M rows, `groupByKey` shuffles **3.1 MB** vs **6.4 KB** for `reduceByKey` (~490x less) |
| 2 | DataFrames & Spark architecture: retail sales BI | [`02-dataframe/`](02-dataframe) | 5,000 → 4,830 rows after cleaning; Catalyst predicate pushdown, BroadcastHashJoin and Parquet partition pruning confirmed in the physical plans; DataFrame **1.7x** faster than RDD at 1M rows |
| 3 | MLlib pipeline: diabetes prediction (Pima) | [`03-mllib/`](03-mllib) | 3 models, each tuned by 5-fold CV; **Random Forest** best (CV AUC 0.849 ± 0.022, test AUC 0.825, recall 0.78 at a CV-chosen threshold) |

```
nanospark/
├── 01-rdd/              Scala · RDDs
│   ├── src/main/scala/StudentRDD.scala
│   ├── data/students.csv
│   ├── build.sbt, run.sh
│   └── out/             output.txt, Spark UI + DAG screenshots
├── 02-dataframe/        PySpark · DataFrames, SQL, window functions, joins, Parquet
│   ├── sales.py, gen_sales.py
│   ├── data/sales.csv   5,000 rows, 295 KB, ~3% deliberately dirty
│   └── out/             output.txt, Spark UI / DAG / SQL-plan screenshots
├── 03-mllib/            PySpark · MLlib Pipeline + CrossValidator
│   ├── diabetes.py
│   ├── data/diabetes.csv  768 rows, 24 KB
│   └── out/             output.txt, metrics.json, roc_pr.png
├── tests/               dataset checks (pytest)
├── conf/                log4j2 config (keeps Spark quiet)
└── .github/workflows/   CI: tests + all three assignments end to end
```

## run it

You need Java 17+ and Python 3.9+. The PySpark wheel ships Spark, Scala and a Scala compiler, so the Scala assignment doesn't need sbt either.

```bash
pip install -r requirements.txt
pytest -q tests                      # dataset checks, < 1 s

bash 01-rdd/run.sh                   # Scala: compile + spark-submit, ~30 s
python 02-dataframe/sales.py         # ~40 s (includes a 1M-row benchmark)
python 03-mllib/diabetes.py          # ~4 min (165 cross-validation fits); --fast for ~1 min
```

Put `HOLD=120` in front of any of these to keep the Spark UI at http://localhost:4040 open after the run.

## what makes this more than a minimal solution

- **Correctness is checked, not assumed.** Assignment 1 recomputes every RDD answer with plain Scala collections and exits non-zero on any mismatch. Assignment 2 asserts that the RDD and DataFrame implementations agree. `tests/` pins the datasets, including a byte-for-byte check that the generator is deterministic.
- **Explanations are backed by measurements.** A `SparkListener` counts the stages, tasks and shuffle bytes behind each claim. Physical plans are inspected for pushdown, broadcast and pruning. Benchmarks use the median of 3 runs at 1M rows rather than a single timing on a toy file.
- **Sound ML methodology.** Imputation happens inside the pipeline, so nothing leaks. The split is stratified. Every model is tuned by 5-fold CV. The decision threshold is picked on out-of-fold predictions, and the test set is used exactly once, with bootstrap 95% confidence intervals. The best model is saved and reloaded before it scores new patients.
- **Reproducible.** Fixed seeds, pinned Spark, a deterministic data generator, and CI on every push.

## datasets

| | file | source |
|---|---|---|
| 1 | `01-rdd/data/students.csv` | created for this assignment: the 16 `Student` objects the brief asks for, also exported as CSV ([raw](https://raw.githubusercontent.com/riteshroshann/nanospark/main/01-rdd/data/students.csv)) |
| 2 | `02-dataframe/data/sales.csv` | created for this assignment with `gen_sales.py` (seed 1337), with exactly the 7 attributes the brief specifies ([raw](https://raw.githubusercontent.com/riteshroshann/nanospark/main/02-dataframe/data/sales.csv)) |
| 3 | `03-mllib/data/diabetes.csv` | **Pima Indians Diabetes Database** (National Institute of Diabetes and Digestive and Kidney Diseases; originally in the UCI ML repository). Downloaded from [this public mirror](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv), with the header row added |

## license

MIT © 2026 Ritesh Roshan Sahoo
