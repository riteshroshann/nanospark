# Assignment 1: Scala programming & distributed data processing using RDDs

**Big Data Analytics (23AID302) · Ritesh Roshan Sahoo · Roll No. 24036**

*Student Academic Performance Analysis Using Apache Spark RDDs*

```bash
bash run.sh                   # build the Student objects in code, then run
bash run.sh data/students.csv # same thing, but read the records from a file
HOLD=120 bash run.sh          # keep the Spark UI open at localhost:4040
```

`run.sh` compiles `StudentRDD.scala` with the Scala compiler that ships inside Spark, packages a jar and calls `spark-submit`, so you don't need sbt. If you'd rather use sbt, there's a `build.sbt`: run `sbt package`, then `spark-submit --class StudentRDD target/scala-2.12/student-rdd_2.12-0.1.jar`.

The full run log is in [`out/output.txt`](out/output.txt) and the Spark UI captures are in [`out/screenshots/`](out/screenshots).

## task → code

| # | task | where |
|---|---|---|
| 1 | `Student` entity (id, name, department, semester, marks) | `case class Student` |
| 2 | many objects → RDD | `sc.parallelize(students, 4)` |
| 3a | display all records | `collect()` |
| 3b | marks > 75 | `filter(_.marks > 75)` → 10 students |
| 3c | count per department | `map((dept,1)).reduceByKey(_+_)` |
| 3d | average marks | `reduce` over `(sum,count)`, plus a per-department average |
| 3e | top student | `reduce((a,b) => if (a.marks>=b.marks) a else b)` → Saanvi Gupta, 95 |
| 4 | transformations vs actions | section 4 times `map` (~2 ms, no job) against `count` (a job actually runs) |
| 5 | lazy evaluation | section 5: an accumulator shows **0** rows touched after 4 transformations, then **16** after `collect()` |
| 6 | DAG | `toDebugString` + `out/screenshots/spark_ui_dag_job10.png` |
| 7 | distribution | `mapPartitionsWithIndex` shows which ids ended up in which of the 4 partitions |
| + | correctness | section 8 recomputes every answer with plain Scala collections; any mismatch makes the program exit non-zero (CI runs it) |
| + | at scale | section 9: 1M generated students, with a `SparkListener` measuring stages, tasks and shuffle bytes |

## measured at 1M rows (section 9)

| operation | time | stages | tasks | records shuffled | shuffle bytes |
|---|---|---|---|---|---|
| `groupByKey().mapValues(avg)` | 2,022 ms | 2 | 16 | 1,000,000 | 3,116.7 KiB |
| `reduceByKey` on `(sum, count)` | 829 ms | 2 | 16 | 64 | 6.4 KiB |
| `aggregateByKey((0,0))(seq, comb)` | 625 ms | 2 | 16 | 64 | 6.4 KiB |
| count + max, **uncached** | 662 ms | 2 | 16 | 0 | 0 |
| count + max, **cached** | 203 ms | 2 | 16 | 0 | 0 |
| `reduceByKey` on a hash-partitioned RDD | 158 ms | **1** | 8 | 0 | 0 |

What the numbers show:
- `groupByKey` ships every record across the network. `reduceByKey` and `aggregateByKey` combine on the map side first, so only one partial `(sum, count)` per (partition, department) moves: 8 × 8 = 64 records, about **490x less data** for the same answer.
- `cache()` makes the second and later actions read from memory instead of recomputing the lineage, which is 3.3x faster here.
- Once an RDD is `partitionBy(HashPartitioner)`ed, Spark knows where every key lives. A later `reduceByKey` becomes a narrow dependency: the job runs in **1 stage instead of 2, with no shuffle**.

## the "explain" parts

**Transformations vs actions.** A transformation (`map`, `filter`, `reduceByKey`, …) takes an RDD and returns a new RDD. All it does is record *how* to compute the result; it doesn't touch any data. An action (`collect`, `count`, `reduce`, `saveAsTextFile`) needs a real value, so it makes Spark turn the recorded lineage into a job and run it. Narrow transformations (`map`, `filter`) keep each partition independent. Wide ones (`reduceByKey`, `sortByKey`) need a **shuffle**, which moves data between partitions.

**Lazy evaluation.** Because nothing runs until an action, Spark sees the whole chain before it does anything. That lets it pipeline `map → filter → map` into a single pass per partition with no intermediate collections, skip work whose result is never used, and recompute lost partitions from lineage instead of replicating data. The accumulator in section 5 shows this: it reads 0 until `collect()` runs, then 16.

**The DAG.** In `spark_ui_dag_job10.png`, `parallelize → map → filter → map` are all inside **Stage 16**. They're narrow, so Spark fuses them and runs them as one task per partition (4 tasks). `reduceByKey` needs every record with the same key on the same partition, so it causes a shuffle boundary, and the result is computed in **Stage 17**. `toDebugString` shows the same split: the `+-` indentation marks the `ShuffleDependency`.

**How Spark distributes the work.** The driver (`SparkContext`) builds the DAG. The DAG scheduler cuts it into stages at shuffle boundaries, and the task scheduler sends one task per partition to the executors. Here that's `local[4]`, so 4 cores stand in for 4 executors. Each task runs the fused narrow operations on its own partition (ids 101–104, 105–108, …) and writes shuffle files. The next stage's tasks pull those files over the network, grouped by key. Only small results such as counts and the top student come back to the driver. On a real cluster (YARN, Kubernetes, standalone) the code stays the same and only `--master` changes.
