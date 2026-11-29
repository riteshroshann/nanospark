#!/usr/bin/env bash
# build + run without sbt: compile against the jars that ship with Spark.
# usage: ./run.sh [data/students.csv]      (needs SPARK_HOME or `pip install pyspark`)
set -e
cd "$(dirname "$0")"
SPARK_HOME=${SPARK_HOME:-$(python3 -c "import pyspark,os;print(os.path.dirname(pyspark.__file__))")}
mkdir -p target/classes
java -cp "$SPARK_HOME/jars/*" scala.tools.nsc.Main -nowarn -classpath "$SPARK_HOME/jars/*" \
  -d target/classes src/main/scala/StudentRDD.scala
(cd target/classes && jar cf ../student-rdd.jar .)
"$SPARK_HOME/bin/spark-submit" --driver-java-options "-Dlog4j.configurationFile=../conf/log4j2.properties" --class StudentRDD --master "local[4]" target/student-rdd.jar "$@"
