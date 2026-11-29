"""
Assignment 2: Sales Data Processing & Business Intelligence with Spark DataFrames.
One file, top to bottom, every numbered block maps to a task in the brief.

    python gen_sales.py          # make data/sales.csv (already committed)
    python sales.py              # run everything
    HOLD=120 python sales.py     # ...and keep the Spark UI (localhost:4040) open
"""
import os, sys, time, shutil, statistics, subprocess, tempfile
from pyspark.sql import SparkSession, Window, functions as F, types as T

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sales.csv")

def section(title):
    print(f"\n=== {title} " + "=" * (70 - len(title)))

spark = (SparkSession.builder
         .appName("SalesDataFrames")
         .master(os.environ.get("SPARK_MASTER", "local[4]"))
         .config("spark.sql.shuffle.partitions", "8").config("spark.ui.showConsoleProgress", "false")   # tiny data, don't need 200
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# -----------------------------------------------------------------------------
# 1-2. load the CSV into a DataFrame. explicit schema = no inference pass, and
# bad values become null instead of silently turning a column into strings.

schema = T.StructType([
    T.StructField("TransactionID",   T.StringType()),
    T.StructField("ProductName",     T.StringType()),
    T.StructField("Category",        T.StringType()),
    T.StructField("StoreLocation",   T.StringType()),
    T.StructField("QuantitySold",    T.IntegerType()),
    T.StructField("UnitPrice",       T.DoubleType()),
    T.StructField("TransactionDate", T.StringType()),   # parse ourselves, to catch bad dates
])
raw = spark.read.csv(DATA, header=True, schema=schema, mode="PERMISSIVE")

# -----------------------------------------------------------------------------
section("3a. schema and structure")
raw.printSchema()
print(f"rows = {raw.count()}, columns = {len(raw.columns)}")
raw.show(5, truncate=False)

# -----------------------------------------------------------------------------
section("3b. missing / invalid values")
df = raw.withColumn("TxnDate", F.to_date("TransactionDate", "yyyy-MM-dd"))
checks = df.select(
    *[F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in
      ["StoreLocation", "QuantitySold", "UnitPrice"]],
    F.sum((F.col("QuantitySold") <= 0).cast("int")).alias("nonpositive_qty"),
    F.sum((F.col("TransactionDate").isNotNull() & F.col("TxnDate").isNull()).cast("int")).alias("bad_date"),
)
checks.show(truncate=False)

clean = (df.dropna(subset=["StoreLocation", "QuantitySold", "UnitPrice", "TxnDate"])
           .filter(F.col("QuantitySold") > 0)
           .drop("TransactionDate"))
print(f"kept {clean.count()} / {raw.count()} rows after cleaning")

# -----------------------------------------------------------------------------
section("3c. total sales amount per transaction")
sales = clean.withColumn("TotalAmount", F.round(F.col("QuantitySold") * F.col("UnitPrice"), 2)).cache()
sales.select("TransactionID", "ProductName", "QuantitySold", "UnitPrice", "TotalAmount").show(10)

section("3d. revenue by category")
sales.groupBy("Category").agg(F.sum("TotalAmount").cast("decimal(14,2)").alias("Revenue"),
                              F.count("*").alias("Transactions")) \
     .orderBy(F.desc("Revenue")).show(truncate=False)

section("3e. top 5 best-selling products (by units)")
sales.groupBy("ProductName").agg(F.sum("QuantitySold").alias("UnitsSold"),
                                 F.sum("TotalAmount").cast("decimal(14,2)").alias("Revenue")) \
     .orderBy(F.desc("UnitsSold")).limit(5).show(truncate=False)

section("3f. revenue by store location")
sales.groupBy("StoreLocation").agg(F.sum("TotalAmount").cast("decimal(14,2)").alias("Revenue")) \
     .orderBy(F.desc("Revenue")).show(truncate=False)

section("3g. transactions with total > 10,000 INR")
big = sales.filter(F.col("TotalAmount") > 10000)
print(f"{big.count()} transactions above 10,000")
big.orderBy(F.desc("TotalAmount")).select("TransactionID", "ProductName", "StoreLocation",
                                          "QuantitySold", "TotalAmount").show(10, truncate=False)

# -----------------------------------------------------------------------------
section("4. grouping + aggregation + sorting + filtering, together")
# monthly revenue per category, only categories with > 5 lakh in that month
monthly = (sales.withColumn("Month", F.date_format("TxnDate", "yyyy-MM"))
                .groupBy("Month", "Category")
                .agg(F.round(F.sum("TotalAmount"), 0).alias("Revenue"),
                     F.round(F.avg("TotalAmount"), 0).alias("AvgTicket"))
                .filter(F.col("Revenue") > 500000)
                .orderBy("Month", F.desc("Revenue")))
monthly.show(12, truncate=False)

# same thing in SQL, to show it's the same engine underneath
sales.createOrReplaceTempView("sales")
spark.sql("""
    SELECT StoreLocation, Category, ROUND(SUM(TotalAmount)) AS Revenue
    FROM sales GROUP BY StoreLocation, Category
    HAVING SUM(TotalAmount) > 2000000 ORDER BY Revenue DESC LIMIT 5
""").show(truncate=False)

# -----------------------------------------------------------------------------
section("4b. window functions: best product per category, month-over-month growth")
w = Window.partitionBy("Category").orderBy(F.desc("Revenue"))
(sales.groupBy("Category", "ProductName").agg(F.sum("TotalAmount").cast("decimal(14,2)").alias("Revenue"))
      .withColumn("rank", F.rank().over(w)).filter("rank <= 2").orderBy("Category", "rank").show(truncate=False))
m = (sales.groupBy(F.date_format("TxnDate", "yyyy-MM").alias("Month"))
          .agg(F.round(F.sum("TotalAmount")).alias("Revenue")))
m.withColumn("PrevMonth", F.lag("Revenue").over(Window.orderBy("Month"))) \
 .withColumn("MoM %", F.round(100 * (F.col("Revenue") / F.col("PrevMonth") - 1), 1)) \
 .orderBy("Month").show(12, truncate=False)

# -----------------------------------------------------------------------------
section("4c. broadcast join with a small store dimension")
# real BI joins facts to dimensions. The dimension is tiny, so Spark broadcasts it to
# every executor instead of shuffling 5,000 fact rows: look for BroadcastHashJoin.
stores = spark.createDataFrame([
    ("Mumbai", "West", "Flagship"), ("Delhi", "North", "Flagship"), ("Bengaluru", "South", "Large"),
    ("Chennai", "South", "Large"), ("Hyderabad", "South", "Large"), ("Kolkata", "East", "Medium"),
    ("Pune", "West", "Medium"), ("Coimbatore", "South", "Small")], ["StoreLocation", "Region", "Format"])
by_region = (sales.join(F.broadcast(stores), "StoreLocation")
                  .groupBy("Region").agg(F.sum("TotalAmount").cast("decimal(14,2)").alias("Revenue"),
                                         F.countDistinct("StoreLocation").alias("Stores"))
                  .orderBy(F.desc("Revenue")))
by_region.show(truncate=False)
plan = by_region._jdf.queryExecution().executedPlan().toString()
print("physical join strategy:", "BroadcastHashJoin" if "BroadcastHashJoin" in plan else "SortMergeJoin")

# -----------------------------------------------------------------------------
section("4d. columnar storage: Parquet partitioned by month + partition pruning")
pq = os.path.join(tempfile.gettempdir(), "nanospark_sales_parquet")
shutil.rmtree(pq, ignore_errors=True)
sales.withColumn("Month", F.date_format("TxnDate", "yyyy-MM")).write.partitionBy("Month").parquet(pq)
csv_kb = os.path.getsize(DATA) / 1024
pq_kb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(pq) for f in fs if f.endswith(".parquet")) / 1024
print(f"CSV {csv_kb:.0f} KB  ->  Parquet {pq_kb:.0f} KB across {len([d for d in os.listdir(pq) if d.startswith('Month=')])} month partitions")
dec = spark.read.parquet(pq).filter(F.col("Month") == "2025-12")
print(f"rows in Dec 2025: {dec.count()}")
fs_plan = dec._jdf.queryExecution().executedPlan().toString()
pf = [l.strip() for l in fs_plan.split("\n") if "PartitionFilters" in l]
print("scan only touches the matching folder ->", (pf[0][pf[0].find("PartitionFilters"):][:80] if pf else "see explain()"))

# -----------------------------------------------------------------------------
section("5. RDD vs DataFrame: same question, two APIs")
# question: revenue per category. RDD = opaque python lambdas; DataFrame = declarative plan.
def parse(line):
    p = line.split(",")
    try:
        q, u = int(p[4]), float(p[5])
        if q <= 0 or not p[3]: return None
        return (p[2], q * u)
    except (ValueError, IndexError):
        return None

def rdd_revenue(path):
    lines = spark.sparkContext.textFile(path)
    header = lines.first()
    return (lines.filter(lambda l: l != header).map(parse).filter(lambda x: x is not None)
                 .reduceByKey(lambda a, b: a + b).collect())

def df_revenue(path):
    return (spark.read.csv(path, header=True, schema=schema)
                 .filter((F.col("QuantitySold") > 0) & F.col("UnitPrice").isNotNull() & F.col("StoreLocation").isNotNull())
                 .groupBy("Category").agg(F.sum(F.col("QuantitySold") * F.col("UnitPrice")).alias("r"))
                 .collect())

rdd_res, df_res = rdd_revenue(DATA), df_revenue(DATA)
d = {r["Category"]: r["r"] for r in df_res}
print(f"{'Category':<16}{'RDD':>16}{'DataFrame':>16}")
for cat, v in sorted(rdd_res):
    print(f"{cat:<16}{v:>16,.0f}{d.get(cat, 0):>16,.0f}")
assert all(abs(v - d[c]) < 1e-3 for c, v in rdd_res), "RDD and DataFrame disagree"
print("identical results from both APIs (asserted)")

# a 5k-row file is too small to time anything; benchmark on a 1M-row file, 3 runs each, median
BENCH = int(os.environ.get("BENCH_ROWS", "1000000"))
big = os.path.join(tempfile.gettempdir(), f"nanospark_sales_{BENCH}.csv")
if BENCH and not os.path.exists(big):
    subprocess.run([sys.executable, os.path.join(os.path.dirname(DATA), "..", "gen_sales.py"), str(BENCH), big], check=True)
if BENCH:
    def bench(fn, k=3):
        ts = []
        for _ in range(k):
            t0 = time.time(); fn(big); ts.append(time.time() - t0)
        return statistics.median(ts)
    df_revenue(big)                                   # warm-up (JIT, file cache)
    t_rdd, t_df = bench(rdd_revenue), bench(df_revenue)
    mb = os.path.getsize(big) / 2**20
    print(f"\nbenchmark on {BENCH:,} rows ({mb:.0f} MB CSV), median of 3:")
    print(f"  RDD (python lambdas)   {t_rdd:6.2f}s")
    print(f"  DataFrame (Catalyst)   {t_df:6.2f}s   -> {t_rdd / t_df:.1f}x faster")
print("""
            RDD                                   DataFrame
data        distributed collection of            distributed table with a named,
            arbitrary python/JVM objects         typed schema
API         functional: map/filter/reduce        declarative: select/groupBy/agg/SQL
optimizer   none - runs your lambdas as written  Catalyst (logical->physical plan) +
                                                 Tungsten (codegen, off-heap binary rows)
python      every row is pickled to a python     ops run inside the JVM; python only
            worker and back                      builds the plan
use when    unstructured data, low-level         anything tabular (almost always)
            control over partitioning
""")

# -----------------------------------------------------------------------------
section("6-7. lazy evaluation + the optimizer")
t0 = time.time()
q = (sales.select("Category", "StoreLocation", "TotalAmount", "ProductName")
          .filter(F.col("TotalAmount") > 10000)
          .withColumn("Lakhs", F.col("TotalAmount") / 1e5)
          .filter(F.col("Category") == "Electronics")
          .groupBy("StoreLocation").agg(F.sum("Lakhs").alias("ElectronicsLakhs")))
print(f"built a 5-step query in {1000*(time.time()-t0):.1f} ms -- no job has run yet (that's lazy evaluation)")
print("\nCatalyst plans (note: both filters get merged and pushed down, unused columns pruned):")
q.explain(mode="extended")
t0 = time.time()
q.orderBy(F.desc("ElectronicsLakhs")).show()
print(f"show() is an action -> jobs ran in {time.time()-t0:.2f}s. See the SQL/DataFrame tab of the Spark UI for the DAG.")

if os.environ.get("HOLD"):
    print(f"\nSpark UI: {spark.sparkContext.uiWebUrl}  (holding {os.environ['HOLD']}s)")
    time.sleep(int(os.environ["HOLD"]))
spark.stop()
