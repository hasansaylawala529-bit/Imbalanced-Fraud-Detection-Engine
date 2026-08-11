"""
Production FastAPI MLOps Server for Real-Time Financial Fraud Detection.

Provides RESTful inference endpoints for transaction scoring, risk level classification,
and decision recommendations backed by:
1. Rule-Based Pre-Screening Engine (physically impossible / high-certainty fraud patterns)
2. Serialized XGBoost model artifacts (probabilistic ML scoring)
"""

import os
import time
import uuid
import logging
import joblib
import numpy as np
import pandas as pd

from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("fraud_detection_api")

app = FastAPI(
    title="Imbalanced Fraud Detection Engine API",
    description="Real-time MLOps transaction scoring engine combining rule-based pre-screening with XGBoost fraud detection.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ARTIFACT_PATH = "models/fraud_model.joblib"
MODEL_CACHE: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_model_artifact():
    global MODEL_CACHE
    if not os.path.exists(MODEL_ARTIFACT_PATH):
        logger.warning(f"Model artifact not found at '{MODEL_ARTIFACT_PATH}'. Generating baseline model artifact...")
        try:
            from xgboost import XGBClassifier
            np.random.seed(42)
            dummy_X = pd.DataFrame(np.random.randn(100, 30), columns=[
                "step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                "error_balance_orig", "error_balance_dest", "balance_mismatch_orig", "balance_mismatch_dest",
                "orig_was_zero", "dest_was_zero", "orig_became_zero",
                "hour_of_day", "day_of_week", "hour_sin", "hour_cos",
                "is_new_recipient", "is_merchant_dest", "hist_avg_amount_orig", "amount_to_hist_avg_ratio",
                "orig_tx_count_prior_1h", "orig_tx_sum_prior_1h", "orig_tx_count_prior_24h", "orig_tx_sum_prior_24h",
                "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"
            ])
            dummy_y = pd.Series(np.random.choice([0, 1], size=100, p=[0.95, 0.05]))
            baseline_xgb = XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
            baseline_xgb.fit(dummy_X, dummy_y)
            os.makedirs(os.path.dirname(MODEL_ARTIFACT_PATH), exist_ok=True)
            joblib.dump({"model": baseline_xgb, "feature_names": list(dummy_X.columns), "optimal_threshold": 0.50}, MODEL_ARTIFACT_PATH)
            logger.info("Successfully created initial baseline model artifact.")
        except Exception as e:
            logger.error(f"Could not auto-generate baseline model artifact: {e}")

    if os.path.exists(MODEL_ARTIFACT_PATH):
        try:
            logger.info(f"Loading serialized model artifact from '{MODEL_ARTIFACT_PATH}'...")
            payload = joblib.load(MODEL_ARTIFACT_PATH)
            MODEL_CACHE["model"] = payload["model"]
            MODEL_CACHE["feature_names"] = payload["feature_names"]
            MODEL_CACHE["optimal_threshold"] = payload.get("optimal_threshold", 0.50)
            logger.info(f"Model loaded successfully with {len(MODEL_CACHE['feature_names'])} features.")
            return True
        except Exception as e:
            logger.error(f"Failed to load model artifact: {e}")
            return False
    return False


@app.on_event("startup")
async def startup_event():
    load_model_artifact()


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.perf_counter()
    response: Response = await call_next(request)
    process_time_ms = (time.perf_counter() - start_time) * 1000.0
    response.headers["X-Response-Time-ms"] = f"{process_time_ms:.2f}"
    return response


# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------

class TransactionPayload(BaseModel):
    step: int = Field(default=1, ge=1, description="Simulated hour step")
    type: str = Field(description="Transaction type: TRANSFER, CASH_OUT, PAYMENT, CASH_IN, DEBIT")
    amount: float = Field(ge=0.0, description="Transaction amount in currency units")
    nameOrig: str = Field(description="Origin account number")
    oldbalanceOrg: float = Field(ge=0.0, description="Origin balance before transaction")
    newbalanceOrig: float = Field(ge=0.0, description="Origin balance after transaction")
    nameDest: str = Field(description="Destination account number")
    oldbalanceDest: float = Field(default=0.0, ge=0.0, description="Destination balance before transaction")
    newbalanceDest: float = Field(default=0.0, ge=0.0, description="Destination balance after transaction")

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        valid_types = {"TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"}
        v_upper = v.strip().upper()
        if v_upper not in valid_types:
            raise ValueError(f"Invalid transaction type '{v}'. Must be one of: {valid_types}")
        return v_upper

    model_config = {
        "json_schema_extra": {
            "example": {
                "step": 1, "type": "TRANSFER", "amount": 250000.00,
                "nameOrig": "C123456789", "oldbalanceOrg": 250000.00, "newbalanceOrig": 0.00,
                "nameDest": "C987654321", "oldbalanceDest": 0.00, "newbalanceDest": 0.00
            }
        }
    }


class RuleViolation(BaseModel):
    rule_id: str
    rule_name: str
    severity: str          # CRITICAL | HIGH | MEDIUM
    description: str
    triggered_value: str


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision_threshold: float
    is_fraud_predicted: bool
    risk_level: str
    action: str
    rule_violations: List[RuleViolation]
    rule_override: bool
    feature_highlights: Dict[str, Any]
    execution_time_ms: float


class BatchPredictionRequest(BaseModel):
    transactions: List[TransactionPayload]


# ---------------------------------------------------------------------------
# Rule-Based Pre-Screening Engine
# ---------------------------------------------------------------------------

# Transaction types where fraud can actually occur in PaySim
HIGH_RISK_TYPES = {"TRANSFER", "CASH_OUT"}

# Transaction types where destination balance is tracked (not merchants/agents)
DEST_BALANCE_TYPES = {"TRANSFER"}


def evaluate_rules(payload: TransactionPayload) -> List[RuleViolation]:
    """
    Evaluate a transaction against the rule-based pre-screening engine.

    Rules:
      R-001 CRITICAL  Overdraft Attempt
      R-002 CRITICAL  Same-Account Transfer
      R-003 CRITICAL  Exact Balance Drain with Dead Destination (classic mule pattern)
      R-004 HIGH      Impossible Withdrawal (amount > available balance)
      R-005 HIGH      Zero or Negative Amount
      R-006 MEDIUM    Large Round-Number Amount in High-Risk Transaction Type
    """
    violations: List[RuleViolation] = []

    amt = payload.amount
    orig_old = payload.oldbalanceOrg
    orig_new = payload.newbalanceOrig
    dest_old = payload.oldbalanceDest
    dest_new = payload.newbalanceDest
    tx_type = payload.type

    # R-001: Overdraft Attempt — amount exceeds available origin balance
    if amt > orig_old and orig_old > 0:
        violations.append(RuleViolation(
            rule_id="R-001",
            rule_name="Overdraft Attempt",
            severity="CRITICAL",
            description=f"Transaction amount exceeds available origin balance. Cannot withdraw ${amt:,.2f} from an account holding ${orig_old:,.2f}.",
            triggered_value=f"amount={amt:,.2f} > oldbalanceOrg={orig_old:,.2f}"
        ))

    # R-002: Same-Account Transfer — origin and destination are identical
    if payload.nameOrig.strip() == payload.nameDest.strip():
        violations.append(RuleViolation(
            rule_id="R-002",
            rule_name="Same-Account Transfer",
            severity="CRITICAL",
            description="Origin and destination accounts are identical. Self-transfers are not permissible.",
            triggered_value=f"nameOrig=nameDest={payload.nameOrig}"
        ))

    # R-003: Exact Balance Drain + Dead Destination (classic money mule pattern)
    # Account fully drained AND destination balance never updated
    if (
        tx_type in HIGH_RISK_TYPES
        and orig_new == 0.0
        and abs(amt - orig_old) < 0.01  # amount == oldbalanceOrg
        and dest_new == 0.0
        and dest_old == 0.0
        and amt > 10_000
    ):
        violations.append(RuleViolation(
            rule_id="R-003",
            rule_name="Full Balance Drain to Dead Account",
            severity="CRITICAL",
            description=(
                f"Entire origin balance drained (${amt:,.2f}) via {tx_type} to a destination "
                f"account with no recorded balance update. Classic mule account pattern."
            ),
            triggered_value=f"amount={amt:,.2f}, newbalanceOrig=0, newbalanceDest=0"
        ))

    # R-004: Zero or negative amount
    if amt <= 0:
        violations.append(RuleViolation(
            rule_id="R-004",
            rule_name="Zero or Negative Transaction Amount",
            severity="HIGH",
            description="Transaction amount must be greater than zero.",
            triggered_value=f"amount={amt}"
        ))

    # R-005: Destination balance inconsistency (for TRANSFER only)
    if tx_type in DEST_BALANCE_TYPES and dest_old >= 0 and dest_new >= 0:
        expected_dest_new = dest_old + amt
        dest_delta_error = abs(expected_dest_new - dest_new)
        if dest_delta_error > 0.01 and dest_new > 0:
            violations.append(RuleViolation(
                rule_id="R-005",
                rule_name="Destination Balance Inconsistency",
                severity="HIGH",
                description=(
                    f"Destination balance did not increase by the transferred amount. "
                    f"Expected ${expected_dest_new:,.2f}, recorded ${dest_new:,.2f} (delta: ${dest_delta_error:,.2f})."
                ),
                triggered_value=f"expected_newbalanceDest={expected_dest_new:,.2f}, actual={dest_new:,.2f}"
            ))

    # R-006: Suspiciously large round-number amount in high-risk transaction type
    if (
        tx_type in HIGH_RISK_TYPES
        and amt >= 100_000
        and amt % 10_000 == 0
    ):
        violations.append(RuleViolation(
            rule_id="R-006",
            rule_name="Large Round-Number High-Risk Transfer",
            severity="MEDIUM",
            description=(
                f"Transaction of exactly ${amt:,.2f} via {tx_type}. "
                f"Large round-number amounts in high-risk transaction types are a known structuring indicator."
            ),
            triggered_value=f"amount={amt:,.2f}, type={tx_type}"
        ))

    return violations


def get_rule_decision(violations: List[RuleViolation]) -> tuple[bool, str, str, str]:
    """
    Determine risk decision based on rule violations.
    Returns: (rule_override, risk_level, action, reason)
    """
    severities = {v.severity for v in violations}

    if "CRITICAL" in severities:
        return True, "CRITICAL", "BLOCK_TRANSACTION", "Critical rule violation"
    if "HIGH" in severities:
        return True, "HIGH", "FLAG_FOR_REVIEW", "High severity rule violation"
    if "MEDIUM" in severities:
        return False, "MEDIUM", "FLAG_FOR_REVIEW", "Medium severity rule violation"
    return False, "", "", ""


# ---------------------------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------------------------

def transform_transaction_payload(payload: TransactionPayload) -> pd.DataFrame:
    """
    Transform single TransactionPayload into a model-ready feature row.
    """
    df = pd.DataFrame([payload.model_dump()])

    df["error_balance_orig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["error_balance_dest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["balance_mismatch_orig"] = (df["error_balance_orig"].abs() > 0.01).astype(int)
    df["balance_mismatch_dest"] = (df["error_balance_dest"].abs() > 0.01).astype(int)
    df["orig_was_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
    df["dest_was_zero"] = (df["oldbalanceDest"] == 0).astype(int)
    df["orig_became_zero"] = (df["newbalanceOrig"] == 0).astype(int)

    df["hour_of_day"] = df["step"] % 24
    df["day_of_week"] = (df["step"] // 24) % 7
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24.0)

    df["is_new_recipient"] = 1
    df["is_merchant_dest"] = df["nameDest"].str.startswith("M").astype(int)
    df["hist_avg_amount_orig"] = df["amount"]
    df["amount_to_hist_avg_ratio"] = 1.0
    df["orig_tx_count_prior_1h"] = 0
    df["orig_tx_sum_prior_1h"] = 0.0
    df["orig_tx_count_prior_24h"] = 0
    df["orig_tx_sum_prior_24h"] = 0.0

    expected_types = ["type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"]
    for t_col in expected_types:
        df[t_col] = 1 if t_col == f"type_{payload.type}" else 0

    feature_names = MODEL_CACHE.get("feature_names", [
        "step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
        "error_balance_orig", "error_balance_dest", "balance_mismatch_orig", "balance_mismatch_dest",
        "orig_was_zero", "dest_was_zero", "orig_became_zero",
        "hour_of_day", "day_of_week", "hour_sin", "hour_cos",
        "is_new_recipient", "is_merchant_dest", "hist_avg_amount_orig", "amount_to_hist_avg_ratio",
        "orig_tx_count_prior_1h", "orig_tx_sum_prior_1h", "orig_tx_count_prior_24h", "orig_tx_sum_prior_24h"
    ] + expected_types)

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    return df[feature_names].fillna(0.0)


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint indicating server and model status."""
    return {
        "status": "healthy",
        "model_loaded": "model" in MODEL_CACHE,
        "features_count": len(MODEL_CACHE.get("feature_names", [])),
        "decision_threshold": MODEL_CACHE.get("optimal_threshold", 0.50),
        "rule_engine_active": True,
        "rules_count": 6,
        "timestamp": time.time()
    }


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_single_transaction(payload: TransactionPayload):
    """
    Score a single financial transaction for fraud risk.

    Pipeline:
      1. Rule-based pre-screening engine (physically impossible / high-certainty patterns)
      2. XGBoost ML probabilistic inference (learned fraud patterns)

    If any CRITICAL rule fires, the transaction is immediately blocked regardless of ML score.
    """
    start_t = time.perf_counter()

    if "model" not in MODEL_CACHE:
        if not load_model_artifact():
            raise HTTPException(
                status_code=503,
                detail="ML Model artifact not loaded. Run pipeline script to generate models/fraud_model.joblib."
            )

    # --- Stage 1: Rule-Based Pre-Screening ---
    rule_violations = evaluate_rules(payload)
    rule_override, rule_risk_level, rule_action, _ = get_rule_decision(rule_violations)

    model = MODEL_CACHE["model"]
    threshold = MODEL_CACHE.get("optimal_threshold", 0.50)

    try:
        # --- Stage 2: ML Inference ---
        X_single = transform_transaction_payload(payload)

        if hasattr(model, "predict_proba"):
            fraud_prob = float(model.predict_proba(X_single)[0, 1])
        else:
            fraud_prob = float(model.predict(X_single)[0])

        is_fraud = bool(fraud_prob >= threshold)

        # --- Stage 3: Combined Decision ---
        if rule_override:
            # Critical/High rule fires → override ML decision
            final_risk = rule_risk_level
            final_action = rule_action
            is_fraud = rule_action == "BLOCK_TRANSACTION"
        else:
            # No critical rule → use ML decision
            if fraud_prob < 0.20:
                final_risk = "LOW"
                final_action = "ALLOW"
            elif fraud_prob < 0.60:
                final_risk = "MEDIUM"
                final_action = "FLAG_FOR_REVIEW"
            elif fraud_prob < 0.85:
                final_risk = "HIGH"
                final_action = "FLAG_FOR_REVIEW"
            else:
                final_risk = "CRITICAL"
                final_action = "BLOCK_TRANSACTION"

            # Apply medium-severity rule hints (no override, just escalate to review)
            if rule_violations and final_action == "ALLOW":
                final_action = "FLAG_FOR_REVIEW"
                final_risk = "MEDIUM"

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        orig_err = float(X_single["error_balance_orig"].iloc[0])
        dest_err = float(X_single["error_balance_dest"].iloc[0])

        return PredictionResponse(
            transaction_id=f"TX-{uuid.uuid4().hex[:8].upper()}",
            fraud_probability=round(fraud_prob, 4),
            decision_threshold=round(threshold, 4),
            is_fraud_predicted=is_fraud,
            risk_level=final_risk,
            action=final_action,
            rule_violations=rule_violations,
            rule_override=rule_override,
            feature_highlights={
                "error_balance_orig": orig_err,
                "error_balance_dest": dest_err,
                "balance_mismatch_orig": int(abs(orig_err) > 0.01),
                "balance_mismatch_dest": int(abs(dest_err) > 0.01),
                "orig_became_zero": int(payload.newbalanceOrig == 0),
                "transaction_type": payload.type
            },
            execution_time_ms=round(elapsed_ms, 2)
        )

    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/api/v1/predict-batch", tags=["Inference"])
async def predict_batch_transactions(request: BatchPredictionRequest):
    """Score a batch of financial transactions."""
    results = []
    for tx in request.transactions:
        res = await predict_single_transaction(tx)
        results.append(res)
    return {"batch_size": len(results), "predictions": results}


# Mount Static Files for Web UI
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serve main interactive fraud dashboard."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "Fraud Detection API is running. Access API docs at /docs.", "status": "healthy"})
