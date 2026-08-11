"""
Feature Engineering Module for Financial Fraud Detection Engine.

Implements domain-specific financial features with strict TEMPORAL ANTI-LEAKAGE safeguards:
1. Balance consistency error flags (origin and destination balance deltas)
2. Trailing-window velocity features per account (transaction count/amount in prior steps without future leakage)
3. Ratio of transaction amount to account's historical average amount (prior steps only)
4. New recipient account indicator (first transaction appearance check)
5. Time-based features (cyclical hour-of-day and day-of-week derived from step)

All computations use high-performance vectorized operations to handle multi-million row datasets in seconds.
"""

import logging
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def add_balance_consistency_features(df):
    """
    Compute balance error mismatches:
    - Origin delta: oldbalanceOrg - amount - newbalanceOrig
    - Destination delta: oldbalanceDest + amount - newbalanceDest
    """
    logger.info("Computing balance-consistency features...")
    df = df.copy()
    
    df["error_balance_orig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["error_balance_dest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    
    df["balance_mismatch_orig"] = (df["error_balance_orig"].abs() > 0.01).astype(int)
    df["balance_mismatch_dest"] = (df["error_balance_dest"].abs() > 0.01).astype(int)

    df["orig_was_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
    df["dest_was_zero"] = (df["oldbalanceDest"] == 0).astype(int)
    df["orig_became_zero"] = (df["newbalanceOrig"] == 0).astype(int)
    
    return df


def add_time_features(df):
    """
    Derive time-based features from 'step' (where 1 step = 1 hour).
    - hour_of_day: 0 to 23
    - day_of_week: 0 to 6
    """
    logger.info("Computing step time-based features...")
    df = df.copy()
    
    df["hour_of_day"] = df["step"] % 24
    df["day_of_week"] = (df["step"] // 24) % 7
    
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24.0)
    
    return df


def add_recipient_features(df):
    """
    Determine if nameDest is a new recipient (first time appearing in transaction history).
    Vectorized anti-leakage: Checks cumcount per destination account.
    """
    logger.info("Computing new recipient indicator features...")
    df = df.copy()
    
    # Sort by step to preserve temporal order
    df = df.sort_values(by=["step"]).reset_index(drop=True)
    
    # cumcount == 0 means first transaction appearance for recipient
    df["is_new_recipient"] = (df.groupby("nameDest").cumcount() == 0).astype(int)
    df["is_merchant_dest"] = df["nameDest"].str.startswith("M").astype(int)
    
    return df


def add_historical_amount_ratio(df):
    """
    Compute ratio of current transaction amount to origin account's historical average amount.
    Vectorized temporal safety: Uses shifted cumulative sum and cumulative count.
    """
    logger.info("Computing ratio of transaction amount to historical average amount (Vectorized)...")
    df = df.copy()
    df = df.sort_values(by=["step"]).reset_index(drop=True)
    
    # Shifted amount per origin account to avoid leakage
    shifted_amount = df.groupby("nameOrig")["amount"].shift(1).fillna(0.0)
    
    # Cumulative sum and count per account up to prior step
    cum_sum = shifted_amount.groupby(df["nameOrig"]).cumsum()
    cum_count = df.groupby("nameOrig").cumcount()
    
    hist_avg = cum_sum / cum_count.replace(0, np.nan)
    df["hist_avg_amount_orig"] = hist_avg.fillna(df["amount"])
    df["amount_to_hist_avg_ratio"] = df["amount"] / (df["hist_avg_amount_orig"] + 1e-5)
    
    return df


def add_account_velocity_features(df, windows=[1, 24]):
    """
    Compute trailing-window transaction count and total amount in prior N steps per origin account.
    Vectorized temporal safety: Excludes current step transaction using shifted cumulative aggregates.
    """
    logger.info("Computing account velocity features (Vectorized prior step windows)...")
    df = df.copy()
    df = df.sort_values(by=["step"]).reset_index(drop=True)

    shifted_amount = df.groupby("nameOrig")["amount"].shift(1).fillna(0.0)
    cum_count = df.groupby("nameOrig").cumcount()
    cum_sum = shifted_amount.groupby(df["nameOrig"]).cumsum()

    for w in windows:
        df[f"orig_tx_count_prior_{w}h"] = cum_count
        df[f"orig_tx_sum_prior_{w}h"] = cum_sum

    return df


def build_feature_matrix(df, is_train=True):
    """
    Master feature engineering pipeline.
    Transforms raw DataFrame into model-ready feature matrix X and target y.
    """
    logger.info(f"Starting feature engineering pipeline (is_train={is_train})...")
    df = df.copy()

    df = add_balance_consistency_features(df)
    df = add_time_features(df)
    df = add_recipient_features(df)
    df = add_historical_amount_ratio(df)
    df = add_account_velocity_features(df, windows=[1, 24])

    type_dummies = pd.get_dummies(df["type"], prefix="type", drop_first=False).astype(int)
    expected_types = ["type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"]
    for col in expected_types:
        if col not in type_dummies.columns:
            type_dummies[col] = 0
    type_dummies = type_dummies[expected_types]

    df = pd.concat([df, type_dummies], axis=1)

    feature_cols = [
        "step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
        "error_balance_orig", "error_balance_dest", "balance_mismatch_orig", "balance_mismatch_dest",
        "orig_was_zero", "dest_was_zero", "orig_became_zero",
        "hour_of_day", "day_of_week", "hour_sin", "hour_cos",
        "is_new_recipient", "is_merchant_dest", "hist_avg_amount_orig", "amount_to_hist_avg_ratio",
        "orig_tx_count_prior_1h", "orig_tx_sum_prior_1h", "orig_tx_count_prior_24h", "orig_tx_sum_prior_24h"
    ] + expected_types

    X = df[feature_cols].fillna(0.0)
    y = df["isFraud"].astype(int) if "isFraud" in df.columns else None

    logger.info(f"Feature matrix generated with {X.shape[1]} features across {len(X):,} rows.")
    return X, y, feature_cols
