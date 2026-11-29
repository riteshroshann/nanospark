"""
Assignment 2: Sales Data Processing & Business Intelligence with Spark DataFrames.
One file, top to bottom, every numbered block maps to a task in the brief.

    python gen_sales.py          # make data/sales.csv (already committed)
    python sales.py              # run everything
    HOLD=120 python sales.py     # ...and keep the Spark UI (localhost:4040) open
"""
import os, time
from pyspark.sql import SparkSession, functions as F, types as T

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sales.csv")

def section(title):
    print(f"\n=== {title} " + "=" * (70 - len(title)))

spark = (SparkSession.builder
         .appName("SalesDataFrames")
         .master(os.environ.get("SPARK_MASTER", "local[4]"))
         .config("spark.sql.shuffle.partitions", "8").config("spark.ui.showConsoleProgress", "false")   # tiny data, don't need 200
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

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
section("5. RDD vs DataFrame: same question, two APIs")
# question: revenue per category. RDD = opaque python lambdas; DataFrame = declarative plan.
lines = spark.sparkContext.textFile(DATA)
header = lines.first()

def parse(line):
    p = line.split(",")
    try:
        q, u = int(p[4]), float(p[5])
        if q <= 0 or not p[3]: return None
        return (p[2], q * u)
    except (ValueError, IndexError):
        return None

t0 = time.time()
rdd_res = (lines.filter(lambda l: l != header).map(parse).filter(lambda x: x is not None)
                .reduceByKey(lambda a, b: a + b).collect())
t_rdd = time.time() - t0

t0 = time.time()
df_res = (spark.read.csv(DATA, header=True, schema=schema)
               .filter((F.col("QuantitySold") > 0) & F.col("UnitPrice").isNotNull() & F.col("StoreLocation").isNotNull())
               .groupBy("Category").agg(F.sum(F.col("QuantitySold") * F.col("UnitPrice")).alias("r"))
               .collect())
t_df = time.time() - t0

print(f"{'Category':<16}{'RDD':>16}{'DataFrame':>16}")
d = {r["Category"]: r["r"] for r in df_res}
for cat, v in sorted(rdd_res):
    print(f"{cat:<16}{v:>16,.0f}{d.get(cat, 0):>16,.0f}")
print(f"\nwall time  RDD: {t_rdd:.2f}s   DataFrame: {t_df:.2f}s")
print("(same numbers both ways; this comparison skips the date check, so totals differ slightly from 3d)")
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
