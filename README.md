# Imbalanced Fraud Detection Engine (End-to-End MLOps Platform)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![MySQL](https://img.shields.io/badge/Database-MySQL_3NF-blue.svg)](https://www.mysql.com/)

A production-grade machine learning platform and real-time inference system for detecting fraudulent financial transactions under severe class imbalance (~0.13% fraud incidence), backed by a normalized 3NF MySQL relational database, anti-leakage feature engineering, a high-throughput FastAPI REST API, and an interactive real-time fraud monitoring dashboard.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [System Architecture](#-system-architecture)
- [Relational Database Schema (3NF Design)](#-relational-database-schema-3nf-design)
- [Anti-Leakage Feature Engineering](#-anti-leakage-feature-engineering)
- [Imbalanced Machine Learning & Metric Rationale](#-imbalanced-machine-learning--metric-rationale)
- [FastAPI MLOps Server & Real-Time Dashboard](#-fastapi-mlops-server--real-time-dashboard)
- [Project Structure](#-project-structure)
- [Setup & Execution Guide](#-setup--execution-guide)
  - [1. Installation](#1-installation)
  - [2. Model Training & Pipeline Execution](#2-model-training--pipeline-execution)
  - [3. Running the FastAPI Server & Live UI Dashboard](#3-running-the-fastapi-server--live-ui-dashboard)
  - [4. MySQL Database ETL Load](#4-mysql-database-etl-load)

---

## 📌 Project Overview
Financial fraud detection requires low-latency real-time inference and rigorous handling of extreme class imbalance (~0.13% fraud rate in the PaySim dataset). Standard accuracy metrics fail, and naive aggregate features risk catastrophic **data leakage**.

This enterprise project delivers:
- **Normalized 3NF MySQL Relational Database**: Structured relational storage for accounts, transaction types, and foreign-key constrained transaction facts.
- **Anti-Leakage Feature Engine**: Strict temporal windowing features, balance-consistency deltas, historical velocity, and recipient appearance indicators computed without lookahead bias.
- **Cost-Sensitive ML Engine**: XGBoost tuned with `scale_pos_weight` and SMOTE variant evaluated across Stratified K-Fold Cross Validation.
- **FastAPI Real-Time MLOps REST API**: Low-latency inference server with Pydantic request validation, risk categorization (`ALLOW`, `FLAG_FOR_REVIEW`, `BLOCK_TRANSACTION`), and execution latency headers.
- **Interactive Real-Time Fraud Monitoring Dashboard**: Modern dark-mode UI for live transaction risk evaluation, gauge visualization, and feature mismatch breakdowns.

---

## 📌 System Architecture

```
                               ┌─────────────────────────────┐
                               │     Raw PaySim Dataset      │
                               │    (data/raw/paysim.csv)    │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │    sql/load_to_mysql.py     │  ──►  MySQL 3NF Database
                               │ (ETL: Accounts, Types, Tx)  │      (fraud_detection_db)
                               └──────────────┬──────────────┘
                                              │
                                              ▼  (SQL JOIN Query)
                               ┌─────────────────────────────┐
                               │   src/data/preprocess.py    │
                               │  (Cleaning, Stratified 80/20)│
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │src/features/build_features  │
                               │  (Temporal Anti-Leakage FE) │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │    src/models/train.py      │  ──►  models/fraud_model.joblib
                               │ (XGBoost scale_pos_weight / │      (Model & Threshold Artifact)
                               │  SMOTE Stratified K-Fold CV)│
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │     src/api/main.py         │  ──►  http://localhost:8000
                               │  (FastAPI REST Inference &  │      (Live Interactive Dashboard)
                               │   Low-Latency Scoring Server)│
                               └─────────────────────────────┘
```

---

## 📌 Relational Database Schema (3NF Design)

The dataset is normalized into Third Normal Form (3NF) to ensure relational integrity, reduce redundancy, and facilitate fast index-backed SQL analytical queries.

### Schema Entities (`sql/schema.sql`):
1. **`transaction_types` (Lookup Table)**:
   - Primary Key: `type_id` (INT, AUTO_INCREMENT)
   - Attributes: `type_name` (`TRANSFER`, `CASH_OUT`, `PAYMENT`, `CASH_IN`, `DEBIT`)
2. **`accounts` (Entity Table)**:
   - Primary Key: `account_id` (INT, AUTO_INCREMENT)
   - Attributes: `account_number` (`nameOrig`, `nameDest` account IDs)
3. **`transactions` (Fact Table)**:
   - Primary Key: `transaction_id` (BIGINT, AUTO_INCREMENT)
   - Foreign Keys: `type_id`, `name_orig_id`, `name_dest_id`
   - Attributes: `step`, `amount`, `oldbalance_org`, `newbalance_orig`, `oldbalance_dest`, `newbalance_dest`, `is_fraud`, `is_flagged_fraud`
   - **Indexes**: Composite and single-column indexes on `step`, `name_orig_id`, `name_dest_id`, `is_fraud`, and `(type_id, is_fraud)`.

---

## 📌 Anti-Leakage Feature Engineering

In financial fraud detection, using future information or including the current transaction in past aggregate calculations introduces severe **data leakage**.

### Engineered Features (`src/features/build_features.py`):
1. **Balance-Consistency Errors**:
   $$\text{error\_balance\_orig} = \text{oldbalanceOrg} - \text{amount} - \text{newbalanceOrig}$$
   $$\text{error\_balance\_dest} = \text{oldbalanceDest} + \text{amount} - \text{newbalanceDest}$$
   Detects accounting discrepancies introduced by automated fraud scripts.
2. **Trailing-Window Account Velocity (No Leakage)**:
   Computes transaction count and total amount in prior 1-hour and 24-hour step windows per account:
   - Applied using `shift(1)` on temporal step sequences so that current transactions are **never** included in their own prior aggregate window.
3. **Historical Amount Ratio**:
   $$\text{amount\_to\_hist\_avg\_ratio} = \frac{\text{amount}}{\text{expanding\_mean}(\text{prior\_amounts}) + \epsilon}$$
   Highlights anomalous high-value transactions relative to an account's historical spending habits.
4. **New Recipient Indicator**:
   Flags if a destination account (`nameDest`) is appearing for the first time.
5. **Cyclical Time Encoding**:
   Derives `hour_of_day = step % 24` and `day_of_week = (step // 24) % 7` represented as sine and cosine functions (`hour_sin`, `hour_cos`).

---

## 📌 Imbalanced Machine Learning & Metric Rationale

### Why PR-AUC over Accuracy & ROC-AUC?

Under severe class imbalance (~0.13% positive fraud class):
1. **Accuracy is Misleading**: A trivial model predicting all transactions as "Legitimate" achieves **99.87% accuracy**, despite detecting $0\%$ of fraud.
2. **ROC-AUC is Overly Optimistic**:
   $$\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$
   Because true negatives ($\text{TN}$) dominate by millions, False Positive Rate ($\text{FPR}$) remains tiny even when thousands of false positives are generated, artificially inflating ROC-AUC near $1.0$.
3. **PR-AUC (Precision-Recall Area Under Curve)**:
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
   PR-AUC focuses directly on the rare positive class ($\text{TP}$ vs $\text{FP}$ and $\text{FN}$), making it the definitive metric for financial fraud.

---

## 📌 FastAPI MLOps Server & Real-Time Dashboard

The inference server (`src/api/main.py`) provides sub-50ms REST API transaction scoring and serves the interactive dashboard UI (`http://localhost:8000`).

### REST API Endpoints:
- `GET /health`: Health check, model artifact status, and active decision threshold.
- `POST /api/v1/predict`: Real-time single transaction scoring and action recommendation (`ALLOW`, `FLAG_FOR_REVIEW`, `BLOCK_TRANSACTION`).
- `POST /api/v1/predict-batch`: High-throughput batch transaction scoring.
- `GET /docs`: Interactive Swagger API documentation.

### Real-Time Inference Response Schema (`POST /api/v1/predict`):
```json
{
  "transaction_id": "TX-A6D9ECA6",
  "fraud_probability": 0.942,
  "decision_threshold": 0.9907,
  "is_fraud_predicted": false,
  "risk_level": "CRITICAL",
  "action": "BLOCK_TRANSACTION",
  "feature_highlights": {
    "error_balance_orig": 0.0,
    "error_balance_dest": 350000.0,
    "balance_mismatch_orig": 0,
    "balance_mismatch_dest": 1,
    "orig_became_zero": 1,
    "transaction_type": "TRANSFER"
  },
  "execution_time_ms": 4.12
}
```

---

## 📌 Project Structure

```
Imbalanced Fraud Detection Engine/
├── data/
│   ├── raw/                  # Place your paysim.csv file here
│   └── processed/            # Intermediary datasets
├── sql/
│   ├── schema.sql            # Normalized 3NF DDL schema
│   └── load_to_mysql.py      # ETL script for MySQL ingestion
├── src/
│   ├── api/
│   │   ├── main.py           # FastAPI REST API server
│   │   └── static/
│   │       └── index.html    # Interactive real-time fraud monitoring UI
│   ├── data/
│   │   └── preprocess.py     # Data cleaning & MySQL / CSV ingestion & stratified split
│   ├── features/
│   │   └── build_features.py # Anti-leakage feature engineering
│   ├── models/
│   │   ├── train.py          # XGBoost scale_pos_weight & SMOTE CV training
│   │   └── evaluate.py       # PR-AUC, confusion matrix, SHAP evaluation
│   └── pipeline.py           # End-to-end pipeline CLI orchestrator
├── models/
│   └── fraud_model.joblib    # Serialized model artifact
├── notebooks/
│   └── eda.ipynb             # Jupyter notebook for class imbalance & EDA
├── reports/
│   └── figures/              # Output figures (PR-curve, confusion matrix, SHAP)
├── .env.example              # MySQL credential configuration template
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 📌 Setup & Execution Guide

### 1. Installation
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

---

### 2. Model Training & Pipeline Execution
Train the XGBoost model, run Stratified 5-Fold Cross Validation, and save the serialized model artifact (`models/fraud_model.joblib`):
```bash
python -m src.pipeline --smote --folds 5
```

---

### 3. Running the FastAPI Server & Live UI Dashboard
Start the production Uvicorn web server:
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open your browser and navigate to:
- **Interactive Web Dashboard**: `http://localhost:8000`
- **Swagger REST API Docs**: `http://localhost:8000/docs`

---

### 4. MySQL Database ETL Load (Optional)
To load raw transactions into a MySQL instance and query directly from MySQL:
1. Configure `.env` with your MySQL credentials:
   ```env
   DB_HOST=localhost
   DB_PORT=3306
   DB_USER=root
   DB_PASSWORD=your_password
   DB_NAME=fraud_detection_db
   ```
2. Run the ETL loader:
   ```bash
   python sql/load_to_mysql.py --csv data/raw/paysim.csv
   ```
3. Execute ML Pipeline querying directly from MySQL database:
   ```bash
   python -m src.pipeline --from-db --smote --folds 5
   ```
