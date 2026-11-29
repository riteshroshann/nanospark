# Assignment 2: DataFrame operations & Spark architecture

**Big Data Analytics (23AID302) · Ritesh Roshan Sahoo · Roll No. 24036**

*Sales Data Processing and Business Intelligence Using Spark DataFrames*

```bash
python gen_sales.py      # (re)generates data/sales.csv byte-for-byte (seed 1337); already committed
python sales.py          # runs everything
HOLD=120 python sales.py # keep the Spark UI open at localhost:4040
```

The full run log is in [`out/output.txt`](out/output.txt) and the Spark UI captures are in [`out/screenshots/`](out/screenshots).

## dataset

`data/sales.csv` has 5,000 transactions across 22 products, 5 categories and 8 Indian cities, all from 2025. The columns are `TransactionID, ProductName, Category, StoreLocation, QuantitySold, UnitPrice, TransactionDate`. About 3% of the rows are dirty on purpose: missing quantity, price or store, negative quantity, `N/A` as a price, and an impossible date (`2025-13-45`). That gives the "identify missing or invalid values" step something to find.

## task → code → result

| # | task | result |
|---|---|---|
| 2 | load CSV with an explicit schema | 5,000 rows × 7 columns |
| 3a | schema / structure | `printSchema()` + `show(5)` |
| 3b | missing / invalid values | 19 null stores, 40 null qty, 64 null price, 21 qty ≤ 0, 26 bad dates → **4,830 rows kept** |
| 3c | total per transaction | `TotalAmount = QuantitySold × UnitPrice` |
| 3d | revenue per category | Electronics ₹2.80 Cr > Furniture ₹1.38 Cr > Home & Kitchen ₹1.00 Cr > Apparel > Grocery |
| 3e | top 5 products by units | Almonds, Green Tea, Basmati Rice, Cotton T-Shirt, Olive Oil (cheap items sell the most units) |
| 3f | revenue per location | Mumbai ₹1.27 Cr, Delhi ₹1.16 Cr, Bengaluru ₹0.96 Cr, … |
| 3g | transactions > ₹10,000 | 1,292 |
| 4 | group + agg + sort + filter | monthly revenue per category (only rows > ₹5 L), plus the same idea in Spark SQL |
| 4b | window functions | top-2 products per category with `rank()`; month-over-month growth with `lag()` |
| 4c | joins | fact table ⨝ store dimension (region, format); the plan confirms a **BroadcastHashJoin**, so the 5k fact rows aren't shuffled |
| 4d | storage | written as Parquet partitioned by month: 295 KB CSV → 124 KB Parquet; a `Month = '2025-12'` query shows `PartitionFilters`, so only 1 of 12 folders is read |
| 5 | RDD vs DataFrame | the same per-category revenue computed both ways: identical numbers, comparison table below |
| 6 | Spark UI / DAG | `out/screenshots/` |
| 7 | lazy eval + optimizer | `explain(mode="extended")` on a 5-step query |

## RDD vs DataFrame

|  | RDD | DataFrame |
|---|---|---|
| representation | distributed collection of opaque objects | distributed table with a named, typed schema |
| API | functional (`map`, `filter`, `reduceByKey`) | declarative (`select`, `groupBy`, `agg`, SQL) |
| optimization | none: your lambdas run exactly as written | **Catalyst** rewrites the logical plan; **Tungsten** generates JVM bytecode and uses a compact binary row format |
| in Python | every row is pickled to a Python worker and back | the plan runs entirely in the JVM; Python only describes it |
| memory | Java/Python objects | columnar / binary, much smaller (see `InMemoryTableScan`) |

Both APIs give exactly the same per-category totals; the script asserts it. Timing a 5k-row file says nothing, so section 5 generates a **1,000,000-row (58 MB)** copy with the same generator and takes the median of 3 runs: **RDD 1.48 s vs DataFrame 0.88 s (1.7x)** on 4 local cores. The gap comes from the RDD path pickling every row out to Python workers, while the DataFrame plan runs entirely in the JVM with whole-stage codegen. It widens with wider rows and more complex expressions.

## Spark UI screenshots

- `spark_ui_jobs.png`: every job the script triggered. Each `show()`, `count()` and `collect()` is one action and so one job.
- `spark_ui_dag_job25.png`: the RDD version: `textFile → filter → map → filter → reduceByKey`, two stages split by the shuffle.
- `spark_ui_dag_job27.png`: the DataFrame version of the same question: the scan, a `WholeStageCodegen` block and an `Exchange`.
- `spark_ui_dag_job29.png`: the final optimized query.
- `spark_ui_sql_plan15.png`: physical plan graph with live metrics: 4,830 cached rows → **Filter** keeps 447 → partial `HashAggregate` (8 rows) → `Exchange` (shuffle, 526 B) → final `HashAggregate` → `TakeOrdered`.

## lazy evaluation and how Spark optimizes the query

The section 6-7 query is written as 5 steps: `select → filter(total > 10k) → withColumn(lakhs) → filter(category = Electronics) → groupBy`. Building it took about 25 ms and launched **no job**. A DataFrame is only a logical plan until an action (`show`) runs. When it does, Catalyst:

1. **merges both filters** into one predicate and **pushes it down** to the scan of the cached table, so `InMemoryTableScan` itself skips non-matching rows,
2. **prunes columns**: only `Category, StoreLocation, TotalAmount` are read, and `ProductName` is dropped even though we selected it,
3. **splits the aggregation** into a partial `HashAggregate` before the shuffle and a final one after it. That's why only 8 rows (one per city) cross the network instead of 447,
4. lets **AQE** (adaptive query execution) coalesce the 8 shuffle partitions into 1 at runtime because the data is tiny (`AQEShuffleRead`),
5. fuses the operators inside each `WholeStageCodegen` box into a single generated Java function.

The `== Physical Plan ==` block in `out/output.txt` shows all of this as text.
