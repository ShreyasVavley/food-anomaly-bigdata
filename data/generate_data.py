"""
Synthetic Food Quality & Cold-Chain Sensor Data Generator.

Author: Shreyas S V
Generates >= 1,000,000 synthetic food quality and cold-chain sensor records
using distributed Apache Spark DataFrames (no .toPandas() on raw data) and
writes them as partitioned Parquet files (partitioned by facility_id).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


DEFAULT_SEED = 42
DEFAULT_ROWS = 1_010_000  # Includes ~1% corrupt/null records so >=1M clean rows remain post-ETL
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_OUTPUT = str(PROJECT_ROOT / "data_lake" / "raw")
HDFS_DEFAULT_OUTPUT = "/user/food_anomaly/raw/"

BARE_LOCAL_FS_JAR_URL = (
    "https://repo1.maven.org/maven2/com/globalmentor/"
    "hadoop-bare-naked-local-fs/0.1.0/hadoop-bare-naked-local-fs-0.1.0.jar"
)


def _ensure_windows_hadoop_workaround(builder: SparkSession.Builder) -> SparkSession.Builder:
    """Configure BareLocalFileSystem on Windows when HADOOP_HOME/winutils is absent."""
    if os.name != "nt" or os.environ.get("HADOOP_HOME"):
        return builder

    cache_candidates = [
        Path.home() / ".ivy2.5.2" / "jars" / "com.globalmentor_hadoop-bare-naked-local-fs-0.1.0.jar",
        Path.home() / ".ivy2" / "jars" / "com.globalmentor_hadoop-bare-naked-local-fs-0.1.0.jar",
        PROJECT_ROOT / ".cache" / "hadoop-bare-naked-local-fs-0.1.0.jar",
    ]
    jar_path = next((p for p in cache_candidates if p.exists()), None)
    if jar_path is None:
        jar_path = cache_candidates[-1]
        jar_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BARE_LOCAL_FS_JAR_URL, jar_path)

    return (
        builder.config("spark.driver.extraClassPath", str(jar_path))
        .config("spark.hadoop.fs.file.impl", "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem")
    )


def create_spark_session(app_name: str = "FoodAnomalyDataGenerator") -> SparkSession:
    """Create a SparkSession tuned for local or cluster execution."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "16"))
    )
    if not os.environ.get("SPARK_MASTER"):
        builder = builder.master("local[*]")

    builder = _ensure_windows_hadoop_workaround(builder)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def build_synthetic_sensor_df(spark: SparkSession, num_rows: int, seed: int):
    """
    Generate synthetic cold-chain sensor logs entirely in distributed Spark memory.

    Schema (Section 5 of PRD):
      batch_id      string
      facility_id   string  (PLANT_A .. PLANT_E)
      supplier_id   string  (SUP_01 .. SUP_10)
      temp_c        double  (1.0-5.0 normal, >8.0 anomaly)
      humidity_pct  double  (70-85 normal)
      ph_level      double  (5.5-6.8 normal, <4.5 spoilage)
      co2_ppm       double  (300-600 normal)
      transit_hours double  (1-24 normal)
      is_anomaly    int     (0 normal ~95%, 1 anomaly ~5%)
    """
    num_partitions = max(8, min(32, (os.cpu_count() or 4) * 2))
    base_df = spark.range(0, num_rows, numPartitions=num_partitions)

    # Uniform random draws with deterministic offsets derived from seed
    df = (
        base_df.withColumn("u_fac", F.rand(seed))
        .withColumn("u_sup", F.rand(seed + 1))
        .withColumn("u_anom", F.rand(seed + 2))
        .withColumn("u_corrupt", F.rand(seed + 3))
        .withColumn("u_corrupt_type", F.rand(seed + 4))
        .withColumn("n_temp", F.randn(seed + 5))
        .withColumn("n_hum", F.randn(seed + 6))
        .withColumn("n_ph", F.randn(seed + 7))
        .withColumn("n_co2", F.randn(seed + 8))
        .withColumn("u_transit", F.rand(seed + 9))
    )

    # Facility ID: PLANT_A through PLANT_E
    df = df.withColumn(
        "facility_id",
        F.when(F.col("u_fac") < 0.20, F.lit("PLANT_A"))
        .when(F.col("u_fac") < 0.40, F.lit("PLANT_B"))
        .when(F.col("u_fac") < 0.60, F.lit("PLANT_C"))
        .when(F.col("u_fac") < 0.80, F.lit("PLANT_D"))
        .otherwise(F.lit("PLANT_E")),
    )

    # Supplier ID: SUP_01 through SUP_10
    df = df.withColumn("sup_idx", (F.floor(F.col("u_sup") * 10) + 1).cast("int")).withColumn(
        "supplier_id", F.format_string("SUP_%02d", F.col("sup_idx"))
    )

    # Realistic supplier-specific anomaly priors averaging ~5.0% overall
    # SUP_03, SUP_07, SUP_09 represent higher-risk cold-chain vendors
    anomaly_prob = (
        F.when(F.col("supplier_id") == "SUP_03", F.lit(0.105))
        .when(F.col("supplier_id") == "SUP_07", F.lit(0.095))
        .when(F.col("supplier_id") == "SUP_09", F.lit(0.080))
        .when(F.col("supplier_id").isin("SUP_01", "SUP_05"), F.lit(0.025))
        .otherwise(F.lit(0.036))
    )

    # Slight plant risk multiplier for PLANT_C
    anomaly_prob = F.when(F.col("facility_id") == "PLANT_C", anomaly_prob * 1.15).otherwise(anomaly_prob)

    df = df.withColumn("is_anomaly", F.when(F.col("u_anom") < anomaly_prob, F.lit(1)).otherwise(F.lit(0)))

    # Sensor distributions (Normal vs Anomaly) aligned with PRD Section 5 ranges
    # Natural Gaussian variance introduces realistic borderline overlap (no artificial 100% hard gap)
    # Normal: temp_c ~ N(3.1, 1.25); Anomaly: N(9.4, 2.3)
    raw_temp = F.when(
        F.col("is_anomaly") == 1,
        F.greatest(F.lit(1.5), F.lit(9.4) + F.col("n_temp") * 2.3),
    ).otherwise(F.least(F.lit(11.0), F.greatest(F.lit(-1.0), F.lit(3.1) + F.col("n_temp") * 1.25)))

    # Normal: humidity_pct ~ N(77.5, 4.2); Anomaly: N(88.5, 4.5)
    raw_hum = F.when(
        F.col("is_anomaly") == 1,
        F.least(F.lit(99.5), F.greatest(F.lit(68.0), F.lit(88.5) + F.col("n_hum") * 4.5)),
    ).otherwise(F.least(F.lit(96.0), F.greatest(F.lit(60.0), F.lit(77.5) + F.col("n_hum") * 4.2)))

    # Normal: ph_level ~ N(6.15, 0.40); Anomaly/spoilage: N(4.35, 0.55)
    raw_ph = F.when(
        F.col("is_anomaly") == 1,
        F.least(F.lit(6.4), F.greatest(F.lit(2.5), F.lit(4.35) + F.col("n_ph") * 0.55)),
    ).otherwise(F.least(F.lit(7.4), F.greatest(F.lit(4.1), F.lit(6.15) + F.col("n_ph") * 0.40)))

    # Normal: co2_ppm ~ N(450, 80); Anomaly: N(840, 210)
    raw_co2 = F.when(
        F.col("is_anomaly") == 1,
        F.greatest(F.lit(350.0), F.lit(840.0) + F.col("n_co2") * 210.0),
    ).otherwise(F.least(F.lit(850.0), F.greatest(F.lit(240.0), F.lit(450.0) + F.col("n_co2") * 80.0)))

    # Transit hours: Normal in [1, 18], Anomaly skewed higher [14, 24]
    raw_transit = F.when(
        F.col("is_anomaly") == 1,
        F.lit(14.0) + F.col("u_transit") * 10.0,
    ).otherwise(F.lit(1.0) + F.col("u_transit") * 17.0)

    # Inject ~0.8% null/corrupt sensor anomalies for realistic ETL cleaning (FR-2)
    is_corrupt = F.col("u_corrupt") < 0.008
    temp_c = F.when(is_corrupt & (F.col("u_corrupt_type") < 0.35), F.lit(None).cast("double")).when(
        is_corrupt & (F.col("u_corrupt_type") >= 0.35) & (F.col("u_corrupt_type") < 0.55),
        F.lit(-999.0),
    ).otherwise(F.round(raw_temp, 2))

    humidity_pct = F.when(
        is_corrupt & (F.col("u_corrupt_type") >= 0.55) & (F.col("u_corrupt_type") < 0.75),
        F.lit(None).cast("double"),
    ).when(
        is_corrupt & (F.col("u_corrupt_type") >= 0.75) & (F.col("u_corrupt_type") < 0.85),
        F.lit(150.0),
    ).otherwise(F.round(raw_hum, 2))

    ph_level = F.when(
        is_corrupt & (F.col("u_corrupt_type") >= 0.85),
        F.lit(-1.0),
    ).otherwise(F.round(raw_ph, 2))

    result_df = df.select(
        F.format_string("BATCH_%07d", F.col("id") + 1).alias("batch_id"),
        F.col("facility_id").cast("string"),
        F.col("supplier_id").cast("string"),
        temp_c.cast("double").alias("temp_c"),
        humidity_pct.cast("double").alias("humidity_pct"),
        ph_level.cast("double").alias("ph_level"),
        F.round(raw_co2, 1).cast("double").alias("co2_ppm"),
        F.round(raw_transit, 2).cast("double").alias("transit_hours"),
        F.col("is_anomaly").cast("int").alias("is_anomaly"),
    )
    return result_df


def generate_dataset(
    num_rows: int = DEFAULT_ROWS,
    output_path: str = DEFAULT_LOCAL_OUTPUT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Generate and persist partitioned Parquet dataset via Spark."""
    t0 = time.perf_counter()
    spark = create_spark_session()
    try:
        df = build_synthetic_sensor_df(spark, num_rows=num_rows, seed=seed)
        df.write.mode("overwrite").partitionBy("facility_id").parquet(output_path)

        # Verify written dataset counts in distributed Spark
        written_df = spark.read.parquet(output_path)
        total_written = written_df.count()
        anomaly_written = written_df.filter(F.col("is_anomaly") == 1).count()
        elapsed = time.perf_counter() - t0

        summary = {
            "output_path": output_path,
            "total_rows": total_written,
            "anomaly_rows": anomaly_written,
            "anomaly_rate_pct": round((anomaly_written / max(total_written, 1)) * 100.0, 2),
            "elapsed_sec": round(elapsed, 2),
            "seed": seed,
        }
        print(
            f"[generate_data] Generated {total_written:,} rows "
            f"({anomaly_written:,} anomalies, {summary['anomaly_rate_pct']}%) "
            f"to '{output_path}' in {summary['elapsed_sec']}s (seed={seed})."
        )
        return summary
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate >=1M synthetic food cold-chain sensor logs.")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default=os.environ.get("FOOD_ANOMALY_RAW_PATH", DEFAULT_LOCAL_OUTPUT),
        help=f"Output Parquet path (e.g., hdfs://namenode:9000{HDFS_DEFAULT_OUTPUT} or local path).",
    )
    parser.add_argument(
        "--hdfs",
        action="store_true",
        help=f"Write to default HDFS path ({HDFS_DEFAULT_OUTPUT}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target = HDFS_DEFAULT_OUTPUT if args.hdfs else args.output
    generate_dataset(num_rows=args.rows, output_path=target, seed=args.seed)
