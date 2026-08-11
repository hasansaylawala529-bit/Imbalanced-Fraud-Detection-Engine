"""
End-to-End Orchestrator Pipeline for Imbalanced Fraud Detection Engine.

Workflow:
1. Ingestion from MySQL Database (3NF JOIN query) or Raw CSV File
2. Anti-Leakage Feature Engineering
3. Stratified K-Fold CV Model Training (XGBoost scale_pos_weight & SMOTE)
4. Model Evaluation & Visualization Export (reports/figures/)
"""

import os
import argparse
import logging
from src.data.preprocess import run_preprocess_pipeline
from src.features.build_features import build_feature_matrix
from src.models.train import run_stratified_kfold_cv, train_final_models
from src.models.evaluate import evaluate_model_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(data_path="data/raw/paysim.csv", use_db=False, use_smote=False, n_splits=5, test_size=0.2, random_state=42):
    """
    Execute full fraud detection pipeline.
    """
    logger.info("==========================================================")
    logger.info("      IMBALANCED FRAUD DETECTION ENGINE PIPELINE         ")
    logger.info("==========================================================")

    # 1. Data Ingestion & Stratified Preprocessing
    if use_db:
        logger.info("\n--- Phase 1: Ingestion from MySQL Database (3NF Relational Query) ---")
    else:
        logger.info(f"\n--- Phase 1: Ingestion from CSV File ({data_path}) ---")

    train_df, test_df = run_preprocess_pipeline(
        input_path=data_path,
        use_db=use_db,
        test_size=test_size,
        random_state=random_state
    )

    # 2. Anti-Leakage Feature Engineering
    logger.info("\n--- Phase 2: Feature Engineering (Anti-Leakage) ---")
    X_train, y_train, feature_cols = build_feature_matrix(train_df, is_train=True)
    X_test, y_test, _ = build_feature_matrix(test_df, is_train=False)

    # 3. Stratified K-Fold Cross Validation
    logger.info("\n--- Phase 3: Stratified K-Fold Cross Validation ---")
    cv_results = run_stratified_kfold_cv(X_train, y_train, use_smote=use_smote, n_splits=n_splits, random_state=random_state)
    logger.info(f"CV Mean PR-AUC: {cv_results['mean_pr_auc']:.4f} (+/- {cv_results['std_pr_auc']:.4f})")

    # 4. Final Model Training & Test Set Evaluation
    logger.info("\n--- Phase 4: Final Model Training & Test Set Evaluation ---")
    final_model = train_final_models(X_train, y_train, use_smote=use_smote, random_state=random_state)
    metrics = evaluate_model_pipeline(final_model, X_test, y_test, feature_cols)

    # 5. Model Artifact Serialization for Production Serving
    from src.models.train import save_model_artifact
    save_model_artifact(final_model, feature_cols, optimal_threshold=metrics['optimal_threshold'])

    logger.info("==========================================================")
    logger.info("Pipeline Execution Completed Successfully!")
    logger.info(f"Test PR-AUC: {metrics['pr_auc']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"Optimal Threshold: {metrics['optimal_threshold']:.4f}")
    logger.info("All plots saved in 'reports/figures/' directory.")
    logger.info("==========================================================")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Imbalanced Fraud Detection Engine Pipeline.")
    parser.add_argument("--data", type=str, default="data/raw/paysim.csv", help="Path to input dataset CSV")
    parser.add_argument("--from-db", action="store_true", help="Query dataset directly from MySQL 3NF database instead of CSV")
    parser.add_argument("--smote", action="store_true", help="Enable SMOTE variant oversampling")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    args = parser.parse_args()

    run_pipeline(data_path=args.data, use_db=args.from_db, use_smote=args.smote, n_splits=args.folds)
