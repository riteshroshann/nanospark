// Assignment 1: Student Academic Performance Analysis using Spark RDDs.
// One file, top to bottom. Run with `bash run.sh` (or sbt package + spark-submit).
//
// Sections 1-7 answer the brief. Section 8 checks every RDD answer against plain
// Scala collections (the program exits non-zero on any mismatch). Section 9 scales
// to 1M generated students and measures what shuffles actually cost, using a
// SparkListener, to back the "how Spark distributes work" explanation with numbers.

import org.apache.spark.{SparkConf, SparkContext, HashPartitioner}
import org.apache.spark.rdd.RDD
import org.apache.spark.scheduler.{SparkListener, SparkListenerStageCompleted, SparkListenerTaskEnd}
import java.util.concurrent.atomic.AtomicLong
import scala.collection.mutable

// -----------------------------------------------------------------------------
// 1. the entity

case class Student(id: Int, name: String, department: String, semester: Int, marks: Double)

// counts what the cluster actually did: tasks, shuffle bytes written, records shuffled
class Metrics extends SparkListener {
  val tasks = new AtomicLong; val shuffleBytes = new AtomicLong; val shuffleRecords = new AtomicLong
  val stages = new AtomicLong
  override def onTaskEnd(e: SparkListenerTaskEnd): Unit = if (e.taskMetrics != null) {
    tasks.incrementAndGet()
    shuffleBytes.addAndGet(e.taskMetrics.shuffleWriteMetrics.bytesWritten)
    shuffleRecords.addAndGet(e.taskMetrics.shuffleWriteMetrics.recordsWritten)
  }
  override def onStageCompleted(e: SparkListenerStageCompleted): Unit = stages.incrementAndGet()
  def reset(): Unit = Seq(tasks, shuffleBytes, shuffleRecords, stages).foreach(_.set(0))
  def snapshot: (Long, Long, Long, Long) = (stages.get, tasks.get, shuffleRecords.get, shuffleBytes.get)
}

object StudentRDD {

  // 2. a handful of Student objects (same rows as data/students.csv)
  val students: Seq[Student] = Seq(
    Student(101, "Aarav Sharma",   "CSE",   5, 88),
    Student(102, "Diya Patel",     "CSE",   5, 72),
    Student(103, "Vihaan Reddy",   "ECE",   3, 91),
    Student(104, "Ananya Iyer",    "ECE",   3, 67),
    Student(105, "Arjun Nair",     "MECH",  7, 79),
    Student(106, "Saanvi Gupta",   "CSE",   5, 95),
    Student(107, "Reyansh Kumar",  "MECH",  7, 58),
    Student(108, "Ishita Menon",   "AIDS",  5, 84),
    Student(109, "Kabir Singh",    "AIDS",  5, 76),
    Student(110, "Meera Joshi",    "ECE",   3, 82),
    Student(111, "Rohan Das",      "CIVIL", 1, 64),
    Student(112, "Tara Pillai",    "AIDS",  5, 90),
    Student(113, "Aditya Rao",     "CIVIL", 1, 71),
    Student(114, "Nisha Verma",    "CSE",   5, 69),
    Student(115, "Karthik Bhat",   "MECH",  7, 86),
    Student(116, "Pooja Krishnan", "AIDS",  5, 93)
  )

  def parse(line: String): Student = {
    val f = line.split(",").map(_.trim)
    Student(f(0).toInt, f(1), f(2), f(3).toInt, f(4).toDouble)
  }

  def section(title: String): Unit = println(s"\n=== $title " + "=" * (70 - title.length))

  def main(args: Array[String]): Unit = {
    val conf = new SparkConf().setAppName("StudentRDD").setIfMissing("spark.master", "local[*]")
    val sc = new SparkContext(conf)
    sc.setLogLevel("WARN")
    val metrics = new Metrics; sc.addSparkListener(metrics)

    // optional: ./run.sh data/students.csv  -> read from file instead of the Seq above
    val rdd: RDD[Student] =
      if (args.nonEmpty) sc.textFile(args(0)).filter(!_.startsWith("id,")).map(parse)
      else sc.parallelize(students, numSlices = 4)
    rdd.cache()

    // -------------------------------------------------------------------------
    // 3. RDD operations

    section("3a. all student records")
    rdd.collect().sortBy(_.id).foreach(s =>
      println(f"${s.id}%4d  ${s.name}%-16s ${s.department}%-6s sem ${s.semester}  ${s.marks}%5.1f"))

    section("3b. students with marks > 75")
    val toppers = rdd.filter(_.marks > 75)
    toppers.collect().sortBy(-_.marks).foreach(s => println(f"${s.name}%-16s ${s.marks}%5.1f"))
    println(s"count = ${toppers.count()}")

    section("3c. number of students per department")
    rdd.map(s => (s.department, 1)).reduceByKey(_ + _).sortByKey().collect()
      .foreach { case (d, n) => println(f"$d%-6s $n") }

    section("3d. average marks")
    val (sum, n) = rdd.map(s => (s.marks, 1)).reduce((a, b) => (a._1 + b._1, a._2 + b._2))
    println(f"overall average = ${sum / n}%.2f  (over $n students)")
    rdd.map(s => (s.department, (s.marks, 1)))
      .reduceByKey((a, b) => (a._1 + b._1, a._2 + b._2))
      .mapValues { case (t, c) => t / c }
      .sortByKey().collect()
      .foreach { case (d, avg) => println(f"  $d%-6s $avg%.2f") }

    section("3e. top student")
    val best = rdd.reduce((a, b) => if (a.marks >= b.marks) a else b)
    println(s"$best")

    // -------------------------------------------------------------------------
    // 4. transformations vs actions
    section("4. transformations vs actions")
    val t0 = System.nanoTime()
    val lazyChain = rdd.map(s => s.copy(marks = s.marks + 5)) // transformation: returns a new RDD, nothing runs
    val t1 = System.nanoTime()
    println(f"map() returned in ${(t1 - t0) / 1e6}%.3f ms -> ${lazyChain.getClass.getSimpleName} (no job launched)")
    val c = lazyChain.count()                                    // action: triggers a job
    val t2 = System.nanoTime()
    println(f"count() returned $c in ${(t2 - t1) / 1e6}%.1f ms -> a job ran on the cluster")

    // -------------------------------------------------------------------------
    // 5. lazy evaluation: chain several transformations, watch nothing happen
    section("5. lazy evaluation")
    val touched = sc.longAccumulator("rows touched")
    val pipeline = rdd
      .map { s => touched.add(1); s }
      .filter(_.semester >= 3)
      .map(s => (s.department, s.marks))
      .reduceByKey(math.max)
    println(s"after defining 4 transformations, rows touched = ${touched.value}")
    val res = pipeline.collect()
    println(s"after collect(),               rows touched = ${touched.value}")
    res.sortBy(_._1).foreach { case (d, m) => println(f"  max in $d%-6s = $m%.1f") }

    // -------------------------------------------------------------------------
    // 6. the DAG / lineage
    section("6. lineage (toDebugString)")
    println(pipeline.toDebugString)
    println(s"partitions: ${pipeline.getNumPartitions}, dependencies: " +
      pipeline.dependencies.map(_.getClass.getSimpleName).mkString(", "))

    // -------------------------------------------------------------------------
    // 7. how the work was distributed
    section("7. distribution across partitions")
    rdd.mapPartitionsWithIndex { (i, it) => Iterator((i, it.map(_.id).toList)) }
      .collect().foreach { case (i, ids) => println(s"partition $i -> ${ids.mkString(", ")}") }
    println(s"default parallelism = ${sc.defaultParallelism}, master = ${sc.master}")

    // -------------------------------------------------------------------------
    // 8. correctness: every answer above, recomputed with plain Scala collections
    section("8. self-check against plain Scala collections")
    val local = rdd.collect().toSeq
    val failures = mutable.ArrayBuffer[String]()
    def check(what: String, ok: Boolean): Unit = {
      println(f"  ${if (ok) "PASS" else "FAIL"}  $what"); if (!ok) failures += what
    }
    check("filter marks > 75", toppers.map(_.id).collect().toSet == local.filter(_.marks > 75).map(_.id).toSet)
    check("count per department", rdd.map(s => (s.department, 1)).reduceByKey(_ + _).collect().toMap ==
      local.groupBy(_.department).map { case (d, xs) => d -> xs.size })
    check("overall average", math.abs(sum / n - local.map(_.marks).sum / local.size) < 1e-9)
    check("top student", best.marks == local.map(_.marks).max)
    check("lazy pipeline (max per dept, sem >= 3)", res.toMap ==
      local.filter(_.semester >= 3).groupBy(_.department).map { case (d, xs) => d -> xs.map(_.marks).max })
    if (failures.nonEmpty) { sc.stop(); sys.error(s"self-check failed: ${failures.mkString(", ")}") }

    // -------------------------------------------------------------------------
    // 9. at scale: what does a shuffle cost? (1M generated students)
    val N = sys.env.getOrElse("N", "1000000").toInt
    section(f"9. at scale: $N%,d generated students, 8 partitions")
    val depts = Array("CSE", "ECE", "MECH", "AIDS", "CIVIL", "EEE", "CHEM", "BIO")
    val big = sc.parallelize(0 until N, 8).map { i =>
      val r = new scala.util.Random(i)   // deterministic per row
      Student(i, s"student-$i", depts(r.nextInt(depts.length)), 1 + r.nextInt(8), math.round(35 + r.nextGaussian() * 15 + 40).toDouble.max(0).min(100))
    }

    def measure[T](label: String)(body: => T): T = {
      metrics.reset(); val t0 = System.nanoTime(); val out = body; val ms = (System.nanoTime() - t0) / 1e6
      Thread.sleep(300) // listener events are async; let them land
      val (st, tk, rec, by) = metrics.snapshot
      println(f"  $label%-44s ${ms}%8.0f ms  stages $st%2d  tasks $tk%3d  shuffled $rec%,10d recs ${by / 1024.0}%,9.1f KiB")
      out
    }

    println("  average marks per department, three ways:")
    val viaGroup = measure("groupByKey().mapValues(avg)") {
      big.map(s => (s.department, s.marks)).groupByKey().mapValues(v => v.sum / v.size).collect().toMap }
    val viaReduce = measure("map((m,1)).reduceByKey(sum pairs)") {
      big.map(s => (s.department, (s.marks, 1L))).reduceByKey((a, b) => (a._1 + b._1, a._2 + b._2))
         .mapValues { case (t, c) => t / c }.collect().toMap }
    val viaAgg = measure("aggregateByKey((0,0))(seq, comb)") {
      big.map(s => (s.department, s.marks)).aggregateByKey((0.0, 0L))(
        (acc, m) => (acc._1 + m, acc._2 + 1), (a, b) => (a._1 + b._1, a._2 + b._2))
         .mapValues { case (t, c) => t / c }.collect().toMap }
    check("groupByKey == reduceByKey == aggregateByKey",
      viaGroup.keySet == viaReduce.keySet && viaGroup.forall { case (k, v) => math.abs(v - viaReduce(k)) < 1e-6 && math.abs(v - viaAgg(k)) < 1e-6 })
    println("  -> groupByKey ships every (dept, mark) pair across the network; reduceByKey/aggregateByKey")
    println("     combine map-side first, so only ~1 record per (partition, dept) is shuffled.")

    println("\n  caching: run the same 2 actions on an uncached vs cached RDD")
    val filtered = big.filter(_.marks > 75)
    measure("uncached: count + max (recomputes lineage x2)") { (filtered.count(), filtered.map(_.marks).max()) }
    filtered.cache().count()
    measure("cached:   count + max (reads from memory)") { (filtered.count(), filtered.map(_.marks).max()) }

    println("\n  partitioning: pre-partition by key so a later reduceByKey needs no shuffle")
    val byDept = big.map(s => (s.department, s.marks)).partitionBy(new HashPartitioner(8)).cache()
    byDept.count()
    measure("reduceByKey on hash-partitioned RDD") { byDept.reduceByKey(math.max).collect() }
    println(s"  -> 0 shuffle bytes: the partitioner is known, so reduceByKey is a narrow dependency.")
    if (failures.nonEmpty) { sc.stop(); sys.error(s"self-check failed: ${failures.mkString(", ")}") }
    println("\nall self-checks passed")

    // keep the UI alive for screenshots: HOLD=60 ./run.sh
    sys.env.get("HOLD").foreach { s => println(s"\nSpark UI at ${sc.uiWebUrl.getOrElse("?")} for ${s}s"); Thread.sleep(s.toLong * 1000) }
    sc.stop()
  }
}
