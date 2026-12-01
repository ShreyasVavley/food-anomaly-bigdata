# Distributed Food Quality & Cold-Chain Anomaly Detection System

**Author:** Shreyas S V  
**Tech Stack:** Apache Spark (PySpark MLlib), Gaussian Naive Bayes, Partitioned Parquet / HDFS, FastAPI, Streamlit

An end-to-end Big Data and distributed Machine Learning system that ingests `>= 1,000,000` cold-chain sensor records, performs distributed ETL cleaning and class-balanced Gaussian Naive Bayes training in PySpark MLlib, and surfaces operational KPIs, supplier risk breakdowns, and real-time batch anomaly inference via FastAPI and Streamlit.

---

## Project Structure

```text
food-anomaly-bigdata/
├── data/
│   └── generate_data.py          # Generates >= 1,000,000 rows -> partitioned Parquet
├── spark_jobs/
│   └── spark_nb_pipeline.py      # Distributed ETL, undersampling, GaussianNB train/eval & model save
├── backend/
│   └── main.py                   # FastAPI server for metrics & single/batch anomaly inference
├── frontend/
│   └── app.py                    # Streamlit dashboard (KPIs, supplier breakdown, batch tester)
├── requirements.txt
└── README.md
```

---

## Architecture & PRD Alignment

1. **Big Data Ingestion (`data/generate_data.py`)**:
   - Generates `1,010,000` synthetic cold-chain sensor rows (`~1,002,000+` clean rows after ETL) using distributed Spark DataFrames (`seed=42`, zero `.toPandas()` calls).
   - Writes Snappy-compressed Parquet partitioned by `facility_id` (`PLANT_A`–`PLANT_E`).
   - Supports local data lake (`data_lake/raw/`) or HDFS (`/user/food_anomaly/raw/` via `--hdfs`).

2. **Distributed ETL & Gaussian Naive Bayes (`spark_jobs/spark_nb_pipeline.py`)**:
   - **ETL Cleaning:** Drops nulls/NaNs and filters physically corrupt readings (`temp_c`, `humidity_pct`, `ph_level`, `co2_ppm`, `transit_hours`).
   - **Feature Engineering:** `StringIndexer` (`facility_id`, `supplier_id`) + `VectorAssembler` (`features`).
   - **Reproducible Split & Balancing:** Deterministic `80/20` train/test split (`seed=42`) followed by distributed PySpark majority-class undersampling (`seed=42`) on the training split only.
   - **Training & Evaluation:** `pyspark.ml.classification.NaiveBayes(modelType="gaussian")` evaluated on the untouched 20% test set for Precision, Recall, F1-Score, AUC-PR, AUC-ROC, and Confusion Matrix.
   - **Exports:** Serialized Spark `PipelineModel` (`artifacts/models/nb_model` or `/user/food_anomaly/models/nb_model`), exact serving parameters (`nb_serving_params.json`), and evaluation reports (`evaluation_metrics.json`, `evaluation_metrics.parquet`, `supplier_breakdown.parquet`).

3. **Serving API (`backend/main.py`)**:
   - `GET /health` — Service & model readiness.
   - `GET /api/metrics` — Saved model metrics, KPIs, and supplier/facility breakdowns.
   - `POST /api/predict` — Sub-millisecond single-batch anomaly inference & threshold alert diagnosis.
   - `POST /api/predict/batch` — JSON batch scoring.
   - `POST /api/predict/file` — CSV/Parquet file scoring (`scorer=fast` or `scorer=spark`).

4. **Analytics Dashboard (`frontend/app.py`)**:
   - Top-level KPIs, target SLA badges (`>= 85%` Recall, `< 60s` Spark latency), interactive Confusion Matrix, supplier/facility risk charts, and live single-batch & file testers.

---

## Quickstart (Local Execution)

Run all commands from inside `food-anomaly-bigdata/`:

```bash
cd food-anomaly-bigdata
pip install -r requirements.txt
```

### 1. Generate >= 1,000,000 Partitioned Parquet Sensor Records
```bash
python data/generate_data.py
```
*(Pass `--hdfs` or `--output hdfs://<namenode>:9000/user/food_anomaly/raw/` for cluster HDFS storage.)*

### 2. Run Distributed PySpark ETL, Training & Evaluation Pipeline
```bash
python spark_jobs/spark_nb_pipeline.py
```
*(Pass `--hdfs` to read/write directly against `/user/food_anomaly/raw/` and `/user/food_anomaly/models/nb_model`.)*

### 3. Start FastAPI Backend
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 4. Start Streamlit Dashboard
```bash
streamlit run frontend/app.py
```

---

## Prerequisites
- **Python** `3.10+`
- **Java** `17` (`JAVA_HOME` configured for PySpark)
- **Windows note:** On Windows without `HADOOP_HOME`/`winutils.exe`, the Spark scripts automatically configure `BareLocalFileSystem` (`com.globalmentor:hadoop-bare-naked-local-fs:0.1.0`) for seamless local Parquet and MLlib model I/O.
