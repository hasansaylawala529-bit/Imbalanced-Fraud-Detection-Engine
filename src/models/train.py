"""
Model Training Module for Financial Fraud Detection Engine.

Implements:
1. XGBoost classifier tuned with cost-sensitive `scale_pos_weight` calculated from class ratio.
2. SMOTE-based XGBoost variant using imbalanced-learn applied STRICTLY to training folds only.
3. Stratified K-Fold Cross-Validation to evaluate out-of-fold generalization performance.
4. Model artifact serialization (saving model, feature names, and optimal threshold via joblib).
"""

import os
import logging
import joblib
import numpy as np
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def compute_scale_pos_weight(y):
    """
    Calculate optimal scale_pos_weight for XGBoost:
    scale_pos_weight = count(negative_class) / count(positive_class)
    """
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    weight = float(n_neg) / float(n_pos) if n_pos > 0 else 1.0
    logger.info(f"Class counts - Negative: {n_neg:,}, Positive: {n_pos:,} | Calculated scale_pos_weight: {weight:.2f}")
    return weight


def get_xgboost_model(scale_pos_weight=1.0, random_state=42):
    """
    Construct XGBoost Classifier instance.
    """
    model = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1
    )
    return model


def get_smote_xgboost_pipeline(random_state=42):
    """
    Construct Imbalanced-Learn Pipeline combining SMOTE + XGBoost.
    Ensures SMOTE oversampling is applied ONLY during fit() on training fold.
    """
    smote = SMOTE(sampling_strategy=0.1, random_state=random_state)
    xgb = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1
    )
    pipeline = ImbPipeline([
        ("smote", smote),
        ("classifier", xgb)
    ])
    return pipeline


def run_stratified_kfold_cv(X, y, use_smote=False, n_splits=5, random_state=42):
    """
    Perform Stratified K-Fold Cross-Validation.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.zeros(len(X))
    
    cv_pr_aucs = []
    cv_roc_aucs = []

    model_type_str = "XGBoost + SMOTE" if use_smote else "XGBoost (scale_pos_weight)"
    logger.info(f"Starting {n_splits}-fold Stratified CV for {model_type_str}...")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        if use_smote:
            model = get_smote_xgboost_pipeline(random_state=random_state + fold)
            model.fit(X_tr, y_tr)
            preds_prob = model.predict_proba(X_val)[:, 1]
        else:
            weight = compute_scale_pos_weight(y_tr)
            model = get_xgboost_model(scale_pos_weight=weight, random_state=random_state + fold)
            model.fit(X_tr, y_tr)
            preds_prob = model.predict_proba(X_val)[:, 1]

        oof_preds[val_idx] = preds_prob
        
        prec, rec, _ = precision_recall_curve(y_val, preds_prob)
        fold_pr_auc = auc(rec, prec)
        fold_roc_auc = roc_auc_score(y_val, preds_prob)
        
        cv_pr_aucs.append(fold_pr_auc)
        cv_roc_aucs.append(fold_roc_auc)

        logger.info(f"Fold {fold}/{n_splits} - PR-AUC: {fold_pr_auc:.4f} | ROC-AUC: {fold_roc_auc:.4f}")

    mean_pr_auc = np.mean(cv_pr_aucs)
    std_pr_auc = np.std(cv_pr_aucs)
    mean_roc_auc = np.mean(cv_roc_aucs)

    logger.info(f"--- CV Results [{model_type_str}] ---")
    logger.info(f"Mean PR-AUC: {mean_pr_auc:.4f} (+/- {std_pr_auc:.4f})")
    logger.info(f"Mean ROC-AUC: {mean_roc_auc:.4f}")

    return {
        "oof_preds": oof_preds,
        "mean_pr_auc": mean_pr_auc,
        "std_pr_auc": std_pr_auc,
        "mean_roc_auc": mean_roc_auc,
        "fold_pr_aucs": cv_pr_aucs
    }


def train_final_models(X_train, y_train, use_smote=False, random_state=42):
    """
    Train a final model on the complete training set.
    """
    if use_smote:
        logger.info("Training final XGBoost + SMOTE model on full training set...")
        model = get_smote_xgboost_pipeline(random_state=random_state)
        model.fit(X_train, y_train)
    else:
        logger.info("Training final XGBoost (scale_pos_weight) model on full training set...")
        weight = compute_scale_pos_weight(y_train)
        model = get_xgboost_model(scale_pos_weight=weight, random_state=random_state)
        model.fit(X_train, y_train)

    return model


def save_model_artifact(model, feature_names, optimal_threshold=0.5, artifact_path="models/fraud_model.joblib"):
    """
    Serialize model, feature column ordering, and optimal threshold into a production joblib file.
    """
    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    payload = {
        "model": model,
        "feature_names": feature_names,
        "optimal_threshold": optimal_threshold
    }
    joblib.dump(payload, artifact_path)
    logger.info(f"Successfully saved model artifact to '{artifact_path}'.")
    return artifact_path


if __name__ == "__main__":
    from src.data.preprocess import run_preprocess_pipeline
    from src.features.build_features import build_feature_matrix
    
    train_df, _ = run_preprocess_pipeline()
    X, y, feature_cols = build_feature_matrix(train_df)
    model = train_final_models(X, y, use_smote=False)
    save_model_artifact(model, feature_cols, optimal_threshold=0.5)
