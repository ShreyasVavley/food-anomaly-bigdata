"""
FastAPI Backend for Food Quality & Cold-Chain Anomaly Detection System.

Author: Shreyas S V
Serves saved Spark MLlib evaluation metrics and exposes low-latency REST
endpoints for single-payload and batch-file anomaly inference.
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_JSON_PATH = Path(
    os.environ.get(
        "FOOD_ANOMALY_METRICS_JSON",
        str(PROJECT_ROOT / "artifacts" / "metrics" / "evaluation_metrics.json"),
    )
)
SERVING_PARAMS_PATH = Path(
    os.environ.get(
        "FOOD_ANOMALY_SERVING_PARAMS",
        str(PROJECT_ROOT / "artifacts" / "models" / "nb_serving_params.json"),
    )
)
SPARK_MODEL_PATH = os.environ.get(
    "FOOD_ANOMALY_MODEL_PATH",
    str(PROJECT_ROOT / "artifacts" / "models" / "nb_model"),
)

VALID_FACILITIES = ("PLANT_A", "PLANT_B", "PLANT_C", "PLANT_D", "PLANT_E")
VALID_SUPPLIERS = tuple(f"SUP_{i:02d}" for i in range(1, 11))


class SensorPayload(BaseModel):
    batch_id: str = Field(default="BATCH_LIVE_001", min_length=1, max_length=64)
    facility_id: str = Field(default="PLANT_A", min_length=1, max_length=32)
    supplier_id: str = Field(default="SUP_01", min_length=1, max_length=32)
    temp_c: float = Field(..., ge=-30.0, le=60.0, description="Cold storage temperature in Celsius")
    humidity_pct: float = Field(..., ge=0.0, le=100.0, description="Relative humidity percentage")
    ph_level: float = Field(..., ge=0.0, le=14.0, description="Product pH acidity level")
    co2_ppm: float = Field(..., ge=0.0, le=10000.0, description="Headspace CO2 concentration (ppm)")
    transit_hours: float = Field(..., gt=0.0, le=168.0, description="Total transit duration in hours")


class BatchPredictRequest(BaseModel):
    records: list[SensorPayload] = Field(..., min_length=1, max_length=50000)


class GaussianNBEngine:
    """Exact vectorized Gaussian Naive Bayes scorer matching Spark MLlib parameters."""

    def __init__(self, params_path: Path) -> None:
        self.params_path = params_path
        self._mtime: float | None = None
        self.params: dict[str, Any] = {}
        self.facility_map: dict[str, float] = {}
        self.supplier_map: dict[str, float] = {}
        self.pi: np.ndarray | None = None
        self.theta: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self._load_if_needed()

    def _load_if_needed(self) -> None:
        if not self.params_path.exists():
            raise FileNotFoundError(
                f"Serving parameters not found at '{self.params_path}'. "
                "Run spark_jobs/spark_nb_pipeline.py first."
            )
        mtime = self.params_path.stat().st_mtime
        if self._mtime == mtime and self.pi is not None:
            return

        data = json.loads(self.params_path.read_text(encoding="utf-8"))
        self.params = data
        self.facility_map = {label: float(idx) for idx, label in enumerate(data["facility_labels"])}
        self.supplier_map = {label: float(idx) for idx, label in enumerate(data["supplier_labels"])}
        self.pi = np.asarray(data["pi"], dtype=np.float64)  # shape (2,)
        self.theta = np.asarray(data["theta"], dtype=np.float64)  # shape (2, D)
        self.sigma = np.maximum(np.asarray(data["sigma"], dtype=np.float64), 1e-12)  # shape (2, D)
        self._mtime = mtime

    def is_ready(self) -> bool:
        try:
            self._load_if_needed()
            return True
        except FileNotFoundError:
            return False

    def encode_features(self, records: list[dict[str, Any]]) -> np.ndarray:
        self._load_if_needed()
        unk_fac = float(len(self.facility_map))
        unk_sup = float(len(self.supplier_map))
        rows = [
            [
                self.facility_map.get(str(r["facility_id"]), unk_fac),
                self.supplier_map.get(str(r["supplier_id"]), unk_sup),
                float(r["temp_c"]),
                float(r["humidity_pct"]),
                float(r["ph_level"]),
                float(r["co2_ppm"]),
                float(r["transit_hours"]),
            ]
            for r in records
        ]
        return np.asarray(rows, dtype=np.float64)

    def predict_batch_dicts(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self._load_if_needed()
        assert self.pi is not None and self.theta is not None and self.sigma is not None

        x = self.encode_features(records)  # (N, D)
        # Gaussian log-likelihood per class c: sum_j [-0.5*log(2*pi*sigma^2) - (x - theta)^2 / (2*sigma^2)]
        # Broadcast: x[:, None, :] -> (N, 1, D), theta[None, :, :] -> (1, 2, D)
        log_norm = -0.5 * np.log(2.0 * math.pi * self.sigma)  # (2, D)
        sq_err = ((x[:, None, :] - self.theta[None, :, :]) ** 2) / (2.0 * self.sigma[None, :, :])
        log_likelihood = np.sum(log_norm[None, :, :] - sq_err, axis=2)  # (N, 2)
        log_post = self.pi[None, :] + log_likelihood  # (N, 2)

        # Stable softmax
        max_lp = np.max(log_post, axis=1, keepdims=True)
        exp_lp = np.exp(log_post - max_lp)
        probs = exp_lp / np.sum(exp_lp, axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)

        results: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            p_norm = float(probs[idx, 0])
            p_anom = float(probs[idx, 1])
            pred = int(preds[idx])
            alerts = evaluate_sensor_thresholds(rec)
            results.append(
                {
                    "batch_id": str(rec.get("batch_id", f"BATCH_{idx + 1:06d}")),
                    "facility_id": str(rec["facility_id"]),
                    "supplier_id": str(rec["supplier_id"]),
                    "prediction": pred,
                    "label": "ANOMALY" if pred == 1 else "NORMAL",
                    "normal_probability": round(p_norm, 6),
                    "anomaly_probability": round(p_anom, 6),
                    "risk_level": classify_risk_level(p_anom),
                    "triggered_alerts": alerts,
                }
            )
        return results


def classify_risk_level(anomaly_prob: float) -> str:
    if anomaly_prob >= 0.85:
        return "CRITICAL"
    if anomaly_prob >= 0.50:
        return "HIGH"
    if anomaly_prob >= 0.20:
        return "MODERATE"
    return "LOW"


def evaluate_sensor_thresholds(rec: dict[str, Any]) -> list[str]:
    """Identify domain threshold breaches per PRD Section 5 cold-chain specs."""
    alerts: list[str] = []
    temp = float(rec["temp_c"])
    hum = float(rec["humidity_pct"])
    ph = float(rec["ph_level"])
    co2 = float(rec["co2_ppm"])
    transit = float(rec["transit_hours"])

    if temp > 8.0:
        alerts.append(f"Critical thermal breach: temp_c={temp:.2f}°C (> 8.0°C)")
    elif temp > 5.0 or temp < 1.0:
        alerts.append(f"Temperature out of optimal range [1.0, 5.0]°C: {temp:.2f}°C")

    if hum > 85.0 or hum < 70.0:
        alerts.append(f"Humidity out of optimal range [70%, 85%]: {hum:.1f}%")

    if ph < 4.5:
        alerts.append(f"Acidification/spoilage alert: ph_level={ph:.2f} (< 4.5)")
    elif ph < 5.5 or ph > 6.8:
        alerts.append(f"pH drift outside [5.5, 6.8]: {ph:.2f}")

    if co2 > 600.0:
        alerts.append(f"Elevated headspace CO2: {co2:.1f} ppm (> 600 ppm)")

    if transit > 24.0:
        alerts.append(f"Extended transit duration: {transit:.1f}h (> 24h)")

    return alerts


def score_file_with_spark(file_path: str, file_format: str) -> list[dict[str, Any]]:
    """Run batch inference directly using the saved Spark MLlib PipelineModel."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from pyspark.ml import PipelineModel
    from spark_jobs.spark_nb_pipeline import create_spark_session

    spark = create_spark_session(app_name="FoodAnomalySparkBatchInference")
    try:
        model = PipelineModel.load(SPARK_MODEL_PATH)
        if file_format == "parquet":
            df = spark.read.parquet(file_path)
        else:
            df = spark.read.option("header", "true").option("inferSchema", "true").csv(file_path)

        scored = model.transform(df)
        rows = scored.select(
            "batch_id",
            "facility_id",
            "supplier_id",
            "temp_c",
            "humidity_pct",
            "ph_level",
            "co2_ppm",
            "transit_hours",
            "prediction",
            "probability",
        ).collect()

        results: list[dict[str, Any]] = []
        for r in rows:
            probs = r["probability"].toArray().tolist()
            p_norm, p_anom = float(probs[0]), float(probs[1])
            pred = int(r["prediction"])
            rec = r.asDict()
            results.append(
                {
                    "batch_id": str(rec["batch_id"]),
                    "facility_id": str(rec["facility_id"]),
                    "supplier_id": str(rec["supplier_id"]),
                    "prediction": pred,
                    "label": "ANOMALY" if pred == 1 else "NORMAL",
                    "normal_probability": round(p_norm, 6),
                    "anomaly_probability": round(p_anom, 6),
                    "risk_level": classify_risk_level(p_anom),
                    "triggered_alerts": evaluate_sensor_thresholds(rec),
                }
            )
        return results
    finally:
        spark.stop()


engine = GaussianNBEngine(SERVING_PARAMS_PATH)

app = FastAPI(
    title="Food Quality & Cold-Chain Anomaly Detection API",
    description="Distributed Spark MLlib Gaussian Naive Bayes metrics & inference service (Author: Shreyas S V)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": engine.is_ready(),
        "metrics_available": METRICS_JSON_PATH.exists(),
        "valid_facilities": VALID_FACILITIES,
        "valid_suppliers": VALID_SUPPLIERS,
    }


@app.get("/api/metrics")
@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    if not METRICS_JSON_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation metrics not found at '{METRICS_JSON_PATH}'. Run spark_jobs/spark_nb_pipeline.py first.",
        )
    return json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict")
@app.post("/predict")
def predict_single(payload: SensorPayload) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        res = engine.predict_batch_dicts([payload.model_dump()])[0]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    res["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return res


@app.post("/api/predict/batch")
@app.post("/predict/batch")
def predict_batch(request: BatchPredictRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        records = [r.model_dump() for r in request.records]
        preds = engine.predict_batch_dicts(records)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    anomaly_count = sum(1 for p in preds if p["prediction"] == 1)
    total = len(preds)
    return {
        "summary": {
            "total_records": total,
            "anomaly_count": anomaly_count,
            "normal_count": total - anomaly_count,
            "anomaly_rate_pct": round((anomaly_count / max(total, 1)) * 100.0, 2),
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        },
        "predictions": preds,
    }


@app.post("/api/predict/file")
async def predict_file(
    file: UploadFile = File(...),
    scorer: Literal["fast", "spark"] = Query(
        default="fast",
        description="Use 'fast' vectorized GaussianNB or 'spark' Spark PipelineModel.",
    ),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    filename = (file.filename or "").lower()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    required = {
        "batch_id",
        "facility_id",
        "supplier_id",
        "temp_c",
        "humidity_pct",
        "ph_level",
        "co2_ppm",
        "transit_hours",
    }

    if filename.endswith(".parquet"):
        fmt = "parquet"
        df = pd.read_parquet(io.BytesIO(raw_bytes))
    elif filename.endswith(".csv"):
        fmt = "csv"
        df = pd.read_csv(io.BytesIO(raw_bytes))
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload a .csv or .parquet file.")

    missing = required - set(df.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {sorted(missing)}")

    if scorer == "spark":
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / f"upload.{fmt}"
            tmp_path.write_bytes(raw_bytes)
            preds = score_file_with_spark(str(tmp_path), fmt)
    else:
        records = df[list(required)].dropna().to_dict(orient="records")
        if not records:
            raise HTTPException(status_code=400, detail="No valid non-null rows found in uploaded file.")
        preds = engine.predict_batch_dicts(records)

    anomaly_count = sum(1 for p in preds if p["prediction"] == 1)
    total = len(preds)
    return {
        "filename": file.filename,
        "scorer": scorer,
        "summary": {
            "total_records": total,
            "anomaly_count": anomaly_count,
            "normal_count": total - anomaly_count,
            "anomaly_rate_pct": round((anomaly_count / max(total, 1)) * 100.0, 2),
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        },
        "predictions": preds[:500],  # cap preview payload size
        "truncated_preview": total > 500,
    }
