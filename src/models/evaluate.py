"""
Evaluation Module for Financial Fraud Detection Engine.

Generates evaluation metrics and visualizations saved to reports/figures/:
1. Precision-Recall Curve & PR-AUC calculation
2. Tunable Decision Threshold Optimization (F1-score / precision-recall tradeoff)
3. Confusion Matrix plot at tuned threshold
4. XGBoost Feature Importance plot
5. SHAP TreeExplainer summary plot for interpretability
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless figure saving
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    precision_recall_curve,
    auc,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    f1_score
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Ensure figures output directory exists
FIGURES_DIR = "reports/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def find_optimal_threshold(y_true, y_probs, metric="f1"):
    """
    Find optimal decision threshold maximizing F1-score across precision-recall space.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    
    # Compute F1 for each threshold
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])
    
    logger.info(f"Optimal threshold calculated ({metric}-max): {best_threshold:.4f} (Achieved F1: {best_f1:.4f})")
    return best_threshold, best_f1


def plot_precision_recall_curve(y_true, y_probs, model_name="XGBoost", save_path="reports/figures/pr_curve.png"):
    """
    Compute and save Precision-Recall curve with PR-AUC score.
    """
    precisions, recalls, _ = precision_recall_curve(y_true, y_probs)
    pr_auc_score = auc(recalls, precisions)
    baseline = y_true.mean()

    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, label=f"{model_name} (PR-AUC = {pr_auc_score:.4f})", color="#1f77b4", lw=2.5)
    plt.axhline(y=baseline, color="darkred", linestyle="--", label=f"Random Baseline ({baseline:.4f})")
    
    plt.xlabel("Recall (Sensitivity)", fontsize=12)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=12)
    plt.title(f"Precision-Recall Curve - {model_name}", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved Precision-Recall curve to '{save_path}' (PR-AUC: {pr_auc_score:.4f}).")
    return pr_auc_score


def plot_confusion_matrix(y_true, y_probs, threshold=0.5, save_path="reports/figures/confusion_matrix.png"):
    """
    Generate and save Confusion Matrix heatmap at specified decision threshold.
    """
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Legitimate (0)", "Fraud (1)"],
                yticklabels=["Legitimate (0)", "Fraud (1)"],
                annot_kws={"size": 14, "weight": "bold"})
    
    plt.xlabel(f"Predicted Label (Threshold = {threshold:.2f})", fontsize=12)
    plt.ylabel("Actual True Label", fontsize=12)
    plt.title("Confusion Matrix (Optimized Threshold)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved Confusion Matrix plot to '{save_path}'.")
    return cm


def plot_feature_importances(model, feature_names, top_n=15, save_path="reports/figures/feature_importance.png"):
    """
    Plot and save top XGBoost feature importances by Gain weight.
    """
    # Extract underlying classifier if passed pipeline
    xgb_model = model.named_steps["classifier"] if hasattr(model, "named_steps") else model
    
    importances = xgb_model.feature_importances_
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values(by="importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    sns.barplot(x="importance", y="feature", data=importance_df, hue="feature", legend=False, palette="viridis")
    plt.xlabel("XGBoost Feature Importance (Gain)", fontsize=12)
    plt.ylabel("Engineered Feature", fontsize=12)
    plt.title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved Feature Importance plot to '{save_path}'.")
    return importance_df


def plot_shap_summary(model, X_sample, save_path="reports/figures/shap_summary.png"):
    """
    Compute and save SHAP summary plot for model interpretability.
    """
    try:
        import shap
        logger.info("Computing SHAP values using TreeExplainer...")
        xgb_model = model.named_steps["classifier"] if hasattr(model, "named_steps") else model
        
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_sample)

        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.title("SHAP Feature Importance Summary", fontsize=14, fontweight="bold")
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved SHAP summary plot to '{save_path}'.")
    except Exception as e:
        logger.warning(f"Could not generate SHAP plot: {e}")


def evaluate_model_pipeline(model, X_test, y_test, feature_names, threshold=None):
    """
    Full evaluation suite execution.
    """
    logger.info("Evaluating model on test dataset...")
    y_probs = model.predict_proba(X_test)[:, 1]

    # Find optimal threshold if not provided
    if threshold is None:
        threshold, _ = find_optimal_threshold(y_test, y_probs)

    y_pred = (y_probs >= threshold).astype(int)

    # 1. PR-AUC and plot
    pr_auc_val = plot_precision_recall_curve(y_test, y_probs, model_name="XGBoost Model")

    # 2. ROC-AUC
    roc_auc_val = roc_auc_score(y_test, y_probs)

    # 3. Confusion Matrix plot
    cm = plot_confusion_matrix(y_test, y_probs, threshold=threshold)

    # 4. Feature Importance plot
    importance_df = plot_feature_importances(model, feature_names)

    # 5. SHAP plot (on sample to optimize performance)
    sample_size = min(500, len(X_test))
    plot_shap_summary(model, X_test.iloc[:sample_size])

    # Print summary report
    report = classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"])
    logger.info(f"\n--- Classification Report (Threshold={threshold:.2f}) ---\n{report}")
    logger.info(f"PR-AUC: {pr_auc_val:.4f} | ROC-AUC: {roc_auc_val:.4f}")

    return {
        "pr_auc": pr_auc_val,
        "roc_auc": roc_auc_val,
        "optimal_threshold": threshold,
        "confusion_matrix": cm,
        "report": report
    }


if __name__ == "__main__":
    from src.data.preprocess import run_preprocess_pipeline
    from src.features.build_features import build_feature_matrix
    from src.models.train import train_final_models

    train_df, test_df = run_preprocess_pipeline()
    X_train, y_train, features = build_feature_matrix(train_df)
    X_test, y_test, _ = build_feature_matrix(test_df)
    
    model = train_final_models(X_train, y_train, use_smote=False)
    metrics = evaluate_model_pipeline(model, X_test, y_test, features)
    print("Test Evaluation completed successfully.")
