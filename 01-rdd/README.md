# 01-rdd: student academic performance with Spark RDDs (Scala)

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

## the "explain" parts

**Transformations vs actions.** A transformation (`map`, `filter`, `reduceByKey`, …) takes an RDD and returns a new RDD. All it does is record *how* to compute the result; it doesn't touch any data. An action (`collect`, `count`, `reduce`, `saveAsTextFile`) needs a real value, so it makes Spark turn the recorded lineage into a job and run it. Narrow transformations (`map`, `filter`) keep each partition independent. Wide ones (`reduceByKey`, `sortByKey`) need a **shuffle**, which moves data between partitions.

**Lazy evaluation.** Because nothing runs until an action, Spark sees the whole chain before it does anything. That lets it pipeline `map → filter → map` into a single pass per partition with no intermediate collections, skip work whose result is never used, and recompute lost partitions from lineage instead of replicating data. The accumulator in section 5 shows this: it reads 0 until `collect()` runs, then 16.

**The DAG.** In `spark_ui_dag_job10.png`, `parallelize → map → filter → map` are all inside **Stage 16**. They're narrow, so Spark fuses them and runs them as one task per partition (4 tasks). `reduceByKey` needs every record with the same key on the same partition, so it causes a shuffle boundary, and the result is computed in **Stage 17**. `toDebugString` shows the same split: the `+-` indentation marks the `ShuffleDependency`.

**How Spark distributes the work.** The driver (`SparkContext`) builds the DAG. The DAG scheduler cuts it into stages at shuffle boundaries, and the task scheduler sends one task per partition to the executors. Here that's `local[4]`, so 4 cores stand in for 4 executors. Each task runs the fused narrow operations on its own partition (ids 101–104, 105–108, …) and writes shuffle files. The next stage's tasks pull those files over the network, grouped by key. Only small results such as counts and the top student come back to the driver. On a real cluster (YARN, Kubernetes, standalone) the code stays the same and only `--master` changes.
