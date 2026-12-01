"""
Distributed ETL, Undersampling, and Gaussian Naive Bayes Training Pipeline.

Author: Shreyas S V
Reads partitioned Parquet sensor logs in distributed Spark memory (never calling
.toPandas() on full datasets), performs ETL cleaning, StringIndexer encoding,
VectorAssembler feature construction, 80/20 split (seed=42), majority-class
undersampling (seed=42), trains spark.ml.classification.NaiveBayes(modelType='gaussian'),
evaluates Precision, Recall, F1-Score, AUC-PR, and Confusion Matrix, and exports
the serialized Spark PipelineModel plus JSON/Parquet evaluation artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import NaiveBayes, NaiveBayesModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StringIndexer, StringIndexerModel, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


DEFAULT_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = str(PROJECT_ROOT / "data_lake" / "raw")
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "artifacts" / "models" / "nb_model")
DEFAULT_METRICS_DIR = str(PROJECT_ROOT / "artifacts" / "metrics")

HDFS_RAW_PATH = "/user/food_anomaly/raw/"
HDFS_MODEL_PATH = "/user/food_anomaly/models/nb_model"

FEATURE_COLS = [
    "facility_idx",
    "supplier_idx",
    "temp_c",
    "humidity_pct",
    "ph_level",
    "co2_ppm",
    "transit_hours",
]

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


def create_spark_session(app_name: str = "FoodQualityGaussianNBPipeline") -> SparkSession:
    """Create a SparkSession configured for fast distributed execution."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "16"))
        .config("spark.sql.adaptive.enabled", "true")
    )
    if not os.environ.get("SPARK_MASTER"):
        builder = builder.master("local[*]")

    builder = _ensure_windows_hadoop_workaround(builder)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def clean_sensor_data(raw_df: DataFrame, seed: int = DEFAULT_SEED) -> tuple[DataFrame, int, int]:
    """
    FR-2 Distributed ETL Cleaning:
    Drop nulls/NaNs and filter physically corrupt sensor readings.
    Projects compactly (attaching a deterministic xxhash64 split bucket) so
    1M+ rows cache cleanly in distributed memory without heavy string heap overhead.
    Returns (clean_df, raw_count, clean_count).
    """
    raw_count = raw_df.count()

    required_cols = [
        "batch_id",
        "facility_id",
        "supplier_id",
        "temp_c",
        "humidity_pct",
        "ph_level",
        "co2_ppm",
        "transit_hours",
        "is_anomaly",
    ]

    clean_df = (
        raw_df.dropna(subset=required_cols)
        .filter(~F.isnan("temp_c") & ~F.isnan("humidity_pct") & ~F.isnan("ph_level") & ~F.isnan("co2_ppm") & ~F.isnan("transit_hours"))
        .filter((F.col("temp_c") >= -30.0) & (F.col("temp_c") <= 60.0))
        .filter((F.col("humidity_pct") >= 0.0) & (F.col("humidity_pct") <= 100.0))
        .filter((F.col("ph_level") >= 0.0) & (F.col("ph_level") <= 14.0))
        .filter((F.col("co2_ppm") >= 0.0) & (F.col("co2_ppm") <= 10000.0))
        .filter((F.col("transit_hours") > 0.0) & (F.col("transit_hours") <= 168.0))
        .filter(F.col("is_anomaly").isin(0, 1))
        .select(
            F.pmod(F.xxhash64(F.col("batch_id"), F.lit(seed)), F.lit(100)).alias("_split_bucket"),
            "facility_id",
            "supplier_id",
            "temp_c",
            "humidity_pct",
            "ph_level",
            "co2_ppm",
            "transit_hours",
            "is_anomaly",
        )
    )
    clean_df = clean_df.cache()
    clean_count = clean_df.count()
    return clean_df, raw_count, clean_count


def undersample_majority_class(train_df: DataFrame, seed: int = DEFAULT_SEED) -> tuple[DataFrame, dict[str, int]]:
    """
    FR-2 Class Balancing:
    Undersample majority class (is_anomaly=0) to match minority class (is_anomaly=1)
    entirely in distributed PySpark memory using fixed seed=42.
    """
    counts_rows = train_df.groupBy("is_anomaly").count().collect()
    counts_map = {int(r["is_anomaly"]): int(r["count"]) for r in counts_rows}
    normal_count = counts_map.get(0, 0)
    anomaly_count = counts_map.get(1, 0)

    if normal_count == 0 or anomaly_count == 0:
        raise ValueError(f"Training split must contain both classes; got counts={counts_map}")

    majority_df = train_df.filter(F.col("is_anomaly") == 0)
    minority_df = train_df.filter(F.col("is_anomaly") == 1)

    sample_fraction = min(1.0, anomaly_count / float(normal_count))
    undersampled_majority = majority_df.sample(withReplacement=False, fraction=sample_fraction, seed=seed)
    balanced_df = undersampled_majority.unionByName(minority_df).cache()

    balanced_counts_rows = balanced_df.groupBy("is_anomaly").count().collect()
    balanced_map = {int(r["is_anomaly"]): int(r["count"]) for r in balanced_counts_rows}
    stats = {
        "train_before_normal": normal_count,
        "train_before_anomaly": anomaly_count,
        "undersample_fraction": round(sample_fraction, 6),
        "train_after_normal": balanced_map.get(0, 0),
        "train_after_anomaly": balanced_map.get(1, 0),
    }
    return balanced_df, stats


def build_ml_pipeline(smoothing: float = 1.0) -> Pipeline:
    """Construct Spark MLlib Pipeline with StringIndexers, VectorAssembler, and Gaussian NaiveBayes."""
    facility_indexer = StringIndexer(
        inputCol="facility_id",
        outputCol="facility_idx",
        handleInvalid="keep",
    )
    supplier_indexer = StringIndexer(
        inputCol="supplier_id",
        outputCol="supplier_idx",
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=FEATURE_COLS,
        outputCol="features",
        handleInvalid="skip",
    )
    nb = NaiveBayes(
        featuresCol="features",
        labelCol="is_anomaly",
        predictionCol="prediction",
        probabilityCol="probability",
        rawPredictionCol="rawPrediction",
        modelType="gaussian",
        smoothing=smoothing,
    )
    return Pipeline(stages=[facility_indexer, supplier_indexer, assembler, nb])


def evaluate_predictions(predictions_df: DataFrame) -> dict[str, Any]:
    """
    FR-4 Evaluation:
    Compute Precision, Recall, F1-Score, Accuracy, AUC-PR, AUC-ROC,
    and Confusion Matrix on distributed Spark predictions.
    """
    cached_preds = predictions_df.select("is_anomaly", "prediction", "probability").cache()
    cm_row = cached_preds.agg(
        F.sum(F.when((F.col("is_anomaly") == 1) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("is_anomaly") == 0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("is_anomaly") == 0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("is_anomaly") == 1) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("fn"),
    ).collect()[0]

    tp = int(cm_row["tp"] or 0)
    fp = int(cm_row["fp"] or 0)
    tn = int(cm_row["tn"] or 0)
    fn = int(cm_row["fn"] or 0)

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    pr_evaluator = BinaryClassificationEvaluator(
        labelCol="is_anomaly",
        rawPredictionCol="probability",
        metricName="areaUnderPR",
    )
    roc_evaluator = BinaryClassificationEvaluator(
        labelCol="is_anomaly",
        rawPredictionCol="probability",
        metricName="areaUnderROC",
    )
    auc_pr = float(pr_evaluator.evaluate(cached_preds))
    auc_roc = float(roc_evaluator.evaluate(cached_preds))
    cached_preds.unpersist()

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "accuracy": round(accuracy, 4),
        "specificity": round(specificity, 4),
        "auc_pr": round(auc_pr, 4),
        "auc_roc": round(auc_roc, 4),
        "test_rows": total,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
    }


def compute_breakdowns(clean_df: DataFrame) -> dict[str, Any]:
    """Compute distributed KPIs, supplier breakdown, and facility breakdown in Spark."""
    kpi_row = clean_df.agg(
        F.count("*").alias("total_batches"),
        F.sum(F.when(F.col("is_anomaly") == 1, 1).otherwise(0)).alias("anomaly_batches"),
        F.round(F.avg("temp_c"), 2).alias("avg_temp_c"),
        F.round(F.avg("humidity_pct"), 2).alias("avg_humidity_pct"),
        F.round(F.avg("ph_level"), 2).alias("avg_ph_level"),
        F.round(F.avg("co2_ppm"), 1).alias("avg_co2_ppm"),
        F.round(F.avg("transit_hours"), 2).alias("avg_transit_hours"),
    ).collect()[0]

    total_batches = int(kpi_row["total_batches"])
    anomaly_batches = int(kpi_row["anomaly_batches"])
    normal_batches = total_batches - anomaly_batches
    anomaly_pct = round((anomaly_batches / max(total_batches, 1)) * 100.0, 2)

    supplier_agg_df = (
        clean_df.groupBy("supplier_id")
        .agg(
            F.count("*").alias("total_batches"),
            F.sum(F.when(F.col("is_anomaly") == 1, 1).otherwise(0)).alias("anomaly_batches"),
            F.round(F.avg("temp_c"), 2).alias("avg_temp_c"),
            F.round(F.avg("ph_level"), 2).alias("avg_ph_level"),
            F.round(F.avg("co2_ppm"), 1).alias("avg_co2_ppm"),
        )
        .withColumn(
            "anomaly_rate_pct",
            F.round((F.col("anomaly_batches") / F.col("total_batches")) * 100.0, 2),
        )
    )
    supplier_rows = supplier_agg_df.collect()

    facility_rows = (
        clean_df.groupBy("facility_id")
        .agg(
            F.count("*").alias("total_batches"),
            F.sum(F.when(F.col("is_anomaly") == 1, 1).otherwise(0)).alias("anomaly_batches"),
            F.round(F.avg("temp_c"), 2).alias("avg_temp_c"),
            F.round(F.avg("humidity_pct"), 2).alias("avg_humidity_pct"),
        )
        .withColumn(
            "anomaly_rate_pct",
            F.round((F.col("anomaly_batches") / F.col("total_batches")) * 100.0, 2),
        )
        .collect()
    )

    supplier_list = sorted(
        [
            {
                "supplier_id": r["supplier_id"],
                "total_batches": int(r["total_batches"]),
                "anomaly_batches": int(r["anomaly_batches"]),
                "anomaly_rate_pct": float(r["anomaly_rate_pct"]),
                "avg_temp_c": float(r["avg_temp_c"]),
                "avg_ph_level": float(r["avg_ph_level"]),
                "avg_co2_ppm": float(r["avg_co2_ppm"]),
            }
            for r in supplier_rows
        ],
        key=lambda x: (-x["anomaly_rate_pct"], x["supplier_id"]),
    )
    facility_list = sorted(
        [
            {
                "facility_id": r["facility_id"],
                "total_batches": int(r["total_batches"]),
                "anomaly_batches": int(r["anomaly_batches"]),
                "anomaly_rate_pct": float(r["anomaly_rate_pct"]),
                "avg_temp_c": float(r["avg_temp_c"]),
                "avg_humidity_pct": float(r["avg_humidity_pct"]),
            }
            for r in facility_rows
        ],
        key=lambda x: x["facility_id"],
    )

    return {
        "kpis": {
            "total_batches": total_batches,
            "normal_batches": normal_batches,
            "anomaly_batches": anomaly_batches,
            "anomaly_percentage": anomaly_pct,
            "avg_temp_c": float(kpi_row["avg_temp_c"]),
            "avg_humidity_pct": float(kpi_row["avg_humidity_pct"]),
            "avg_ph_level": float(kpi_row["avg_ph_level"]),
            "avg_co2_ppm": float(kpi_row["avg_co2_ppm"]),
            "avg_transit_hours": float(kpi_row["avg_transit_hours"]),
        },
        "supplier_breakdown": supplier_list,
        "facility_breakdown": facility_list,
        "supplier_agg_df": supplier_agg_df,
    }


def export_serving_parameters(pipeline_model: PipelineModel, model_path: str) -> str:
    """
    Export exact learned StringIndexer vocabularies and NaiveBayesModel Gaussian
    parameters (pi, theta, sigma) alongside the Spark PipelineModel for
    sub-millisecond FastAPI single-payload inference.
    """
    facility_stage: StringIndexerModel = pipeline_model.stages[0]  # type: ignore[assignment]
    supplier_stage: StringIndexerModel = pipeline_model.stages[1]  # type: ignore[assignment]
    nb_stage: NaiveBayesModel = pipeline_model.stages[3]  # type: ignore[assignment]

    theta_mat = nb_stage.theta.toArray().tolist()
    sigma_mat = nb_stage.sigma.toArray().tolist()
    pi_vec = nb_stage.pi.toArray().tolist()

    payload = {
        "model_type": "gaussian_naive_bayes",
        "feature_cols": FEATURE_COLS,
        "facility_labels": list(facility_stage.labels),
        "supplier_labels": list(supplier_stage.labels),
        "pi": pi_vec,
        "theta": theta_mat,
        "sigma": sigma_mat,
        "classes": [0, 1],
    }

    if model_path.startswith(("hdfs://", "s3://", "s3a://", "gs://")):
        local_meta = PROJECT_ROOT / "artifacts" / "models" / "nb_serving_params.json"
    else:
        local_meta = Path(model_path).parent / "nb_serving_params.json"

    local_meta.parent.mkdir(parents=True, exist_ok=True)
    local_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(local_meta)


def save_metrics_artifacts(
    spark: SparkSession,
    report: dict[str, Any],
    supplier_agg_df: DataFrame,
    metrics_dir: str,
) -> dict[str, str]:
    """Export metrics report to JSON and Parquet (metrics + supplier breakdown) in pure JVM Spark."""
    metrics_path = Path(metrics_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)

    json_file = metrics_path / "evaluation_metrics.json"
    json_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export summary metrics to Parquet using pure JVM expressions (no Python worker spawn)
    ev = report["evaluation"]
    cm = ev["confusion_matrix"]
    metrics_df = spark.range(1).select(
        F.lit(float(ev["precision"])).alias("precision"),
        F.lit(float(ev["recall"])).alias("recall"),
        F.lit(float(ev["f1_score"])).alias("f1_score"),
        F.lit(float(ev["accuracy"])).alias("accuracy"),
        F.lit(float(ev["specificity"])).alias("specificity"),
        F.lit(float(ev["auc_pr"])).alias("auc_pr"),
        F.lit(float(ev["auc_roc"])).alias("auc_roc"),
        F.lit(int(cm["tn"])).alias("tn"),
        F.lit(int(cm["fp"])).alias("fp"),
        F.lit(int(cm["fn"])).alias("fn"),
        F.lit(int(cm["tp"])).alias("tp"),
        F.lit(float(report["pipeline_timing"]["total_elapsed_sec"])).alias("execution_time_sec"),
    )
    metrics_pq = str(metrics_path / "evaluation_metrics.parquet")
    metrics_df.coalesce(1).write.mode("overwrite").parquet(metrics_pq)

    supplier_pq = str(metrics_path / "supplier_breakdown.parquet")
    supplier_agg_df.coalesce(1).write.mode("overwrite").parquet(supplier_pq)

    return {
        "json": str(json_file),
        "metrics_parquet": metrics_pq,
        "supplier_parquet": supplier_pq,
    }


def run_pipeline(
    raw_path: str = DEFAULT_RAW_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    metrics_dir: str = DEFAULT_METRICS_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute the full distributed Spark ETL, training, evaluation, and export pipeline."""
    spark = create_spark_session()
    t_start = time.perf_counter()

    try:
        # 1. Read partitioned Parquet dataset
        t_ingest = time.perf_counter()
        raw_df = spark.read.parquet(raw_path)

        # 2. Distributed ETL cleaning
        clean_df, raw_count, clean_count = clean_sensor_data(raw_df, seed=seed)
        etl_sec = time.perf_counter() - t_ingest

        # 3. Compute KPIs & Supplier/Facility breakdowns in Spark
        t_agg = time.perf_counter()
        breakdowns = compute_breakdowns(clean_df)
        agg_sec = time.perf_counter() - t_agg

        # 4. Deterministic 80/20 train/test split (seed=42, zero-sort hash split)
        t_train = time.perf_counter()
        train_df = clean_df.filter(F.col("_split_bucket") < 80).drop("_split_bucket")
        test_df = clean_df.filter(F.col("_split_bucket") >= 80).drop("_split_bucket")

        # 5. Distributed undersampling on training split only (seed=42)
        train_balanced_df, balance_stats = undersample_majority_class(train_df, seed=seed)

        # 6. Train Spark MLlib Pipeline (StringIndexers + VectorAssembler + Gaussian NaiveBayes)
        pipeline = build_ml_pipeline(smoothing=1.0)
        pipeline_model = pipeline.fit(train_balanced_df)
        train_sec = time.perf_counter() - t_train

        # 7. Evaluate on untouched 20% imbalanced test set
        t_eval = time.perf_counter()
        predictions_df = pipeline_model.transform(test_df)
        eval_metrics = evaluate_predictions(predictions_df)
        eval_sec = time.perf_counter() - t_eval

        # 8. Persist serialized Spark PipelineModel & serving parameters
        t_save = time.perf_counter()
        pipeline_model.write().overwrite().save(model_path)
        serving_params_path = export_serving_parameters(pipeline_model, model_path)

        total_elapsed = time.perf_counter() - t_start
        report: dict[str, Any] = {
            "metadata": {
                "project": "Distributed Food Quality & Cold-Chain Anomaly Detection System",
                "author": "Shreyas S V",
                "algorithm": "Gaussian Naive Bayes (pyspark.ml.classification.NaiveBayes)",
                "seed": seed,
                "raw_path": raw_path,
                "model_path": model_path,
                "serving_params_path": serving_params_path,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            "data_summary": {
                "raw_rows": raw_count,
                "clean_rows": clean_count,
                "dropped_corrupt_rows": raw_count - clean_count,
                "class_balancing": balance_stats,
            },
            "kpis": breakdowns["kpis"],
            "evaluation": eval_metrics,
            "supplier_breakdown": breakdowns["supplier_breakdown"],
            "facility_breakdown": breakdowns["facility_breakdown"],
            "pipeline_timing": {
                "ingest_etl_sec": round(etl_sec, 2),
                "aggregations_sec": round(agg_sec, 2),
                "split_undersample_train_sec": round(train_sec, 2),
                "evaluation_sec": round(eval_sec, 2),
                "save_sec": round(time.perf_counter() - t_save, 2),
                "total_elapsed_sec": round(total_elapsed, 2),
            },
        }

        artifact_paths = save_metrics_artifacts(spark, report, breakdowns["supplier_agg_df"], metrics_dir)
        report["artifact_paths"] = artifact_paths
        # Rewrite JSON once artifact_paths are attached
        Path(artifact_paths["json"]).write_text(json.dumps(report, indent=2), encoding="utf-8")

        train_balanced_df.unpersist()
        clean_df.unpersist()

        print("=" * 72)
        print("Food Quality & Cold-Chain Anomaly Detection - Spark Pipeline Summary")
        print("=" * 72)
        print(f"Raw Rows          : {raw_count:,}")
        print(f"Clean Rows        : {clean_count:,} (dropped {raw_count - clean_count:,} corrupt/null)")
        print(f"Train Balanced    : {balance_stats['train_after_normal']:,} normal / {balance_stats['train_after_anomaly']:,} anomaly")
        print(f"Test Rows (20%)   : {eval_metrics['test_rows']:,}")
        print(f"Recall (Anomaly)  : {eval_metrics['recall'] * 100:.2f}%  (Target >= 85%)")
        print(f"Precision         : {eval_metrics['precision'] * 100:.2f}%")
        print(f"F1-Score          : {eval_metrics['f1_score']:.4f}")
        print(f"AUC-PR            : {eval_metrics['auc_pr']:.4f}")
        print(f"Confusion Matrix  : TN={eval_metrics['confusion_matrix']['tn']:,}, "
              f"FP={eval_metrics['confusion_matrix']['fp']:,}, "
              f"FN={eval_metrics['confusion_matrix']['fn']:,}, "
              f"TP={eval_metrics['confusion_matrix']['tp']:,}")
        print(f"Total Time        : {report['pipeline_timing']['total_elapsed_sec']:.2f}s (Target < 60s)")
        print(f"Saved Model       : {model_path}")
        print(f"Metrics JSON      : {artifact_paths['json']}")
        print("=" * 72)
        return report
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run distributed Spark GaussianNB anomaly pipeline.")
    parser.add_argument(
        "--input",
        type=str,
        default=os.environ.get("FOOD_ANOMALY_RAW_PATH", DEFAULT_RAW_PATH),
        help="Input partitioned Parquet directory.",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default=os.environ.get("FOOD_ANOMALY_MODEL_PATH", DEFAULT_MODEL_PATH),
        help="Output path for Spark PipelineModel.",
    )
    parser.add_argument(
        "--metrics-dir",
        type=str,
        default=os.environ.get("FOOD_ANOMALY_METRICS_DIR", DEFAULT_METRICS_DIR),
        help="Output directory for JSON and Parquet metrics.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default 42).")
    parser.add_argument(
        "--hdfs",
        action="store_true",
        help=f"Use default HDFS paths ({HDFS_RAW_PATH}, {HDFS_MODEL_PATH}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    in_path = HDFS_RAW_PATH if args.hdfs else args.input
    m_path = HDFS_MODEL_PATH if args.hdfs else args.model_out
    run_pipeline(raw_path=in_path, model_path=m_path, metrics_dir=args.metrics_dir, seed=args.seed)
