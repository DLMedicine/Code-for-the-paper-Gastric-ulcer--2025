"""
Core XGBoost Classifier Architecture for Multi-class Patient Phenotype Prediction
- XGBoost with bootstrap confidence intervals
- Multi-class ROC curve with 95% CI
- Confusion matrix and feature importance visualization
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_curve, auc, classification_report,
                            confusion_matrix, roc_auc_score)
from sklearn.preprocessing import label_binarize
from sklearn.utils import resample
import xgboost as xgb
from itertools import cycle
from numpy import interp


# ============================================================================
# XGBoost Classifier
# ============================================================================
class PatientPhenotypeClassifier:
    """
    XGBoost-based multi-class classifier for patient phenotype prediction

    Architecture:
    - XGBoost with 100 estimators
    - Max depth: 5
    - Learning rate: 0.1
    - Multi-class softmax objective
    """

    def __init__(self, n_estimators=100, max_depth=5, learning_rate=0.1,
                 random_state=42):
        """
        Initialize classifier

        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Boosting learning rate
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.model = None
        self.n_classes = None
        self.is_binary = None

    def fit(self, X_train, y_train):
        """
        Train the classifier

        Args:
            X_train: Training features [N, D]
            y_train: Training labels [N]
        """
        # Determine number of classes
        self.n_classes = len(np.unique(y_train))
        self.is_binary = self.n_classes == 2

        # Initialize model
        if self.is_binary:
            self.model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=self.random_state,
                eval_metric='logloss'
            )
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                objective='multi:softprob',
                num_class=self.n_classes,
                random_state=self.random_state,
                eval_metric='mlogloss'
            )

        # Train model
        self.model.fit(X_train, y_train)
        print(f"Model trained successfully: {self.n_classes}-class classification")

    def predict(self, X):
        """Predict class labels"""
        if self.model is None:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)

    def predict_proba(self, X):
        """Predict class probabilities"""
        if self.model is None:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict_proba(X)

    def get_feature_importance(self, feature_names=None, top_k=20):
        """
        Get feature importance scores

        Args:
            feature_names: List of feature names
            top_k: Number of top features to return

        Returns:
            importance_df: DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model must be fitted first")

        importance_scores = self.model.feature_importances_

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importance_scores))]

        # Create DataFrame and sort
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)

        return importance_df.head(top_k)


# ============================================================================
# Evaluation Metrics with Bootstrap CI
# ============================================================================
class BootstrapEvaluator:
    """Calculate evaluation metrics with bootstrap confidence intervals"""

    def __init__(self, n_bootstraps=1000, confidence_level=0.95):
        """
        Initialize evaluator

        Args:
            n_bootstraps: Number of bootstrap iterations
            confidence_level: Confidence level for intervals
        """
        self.n_bootstraps = n_bootstraps
        self.confidence_level = confidence_level
        self.alpha = (1.0 - confidence_level) / 2.0

    def calculate_roc_ci(self, y_true, y_prob):
        """
        Calculate ROC curve with confidence intervals

        Args:
            y_true: True labels
            y_prob: Predicted probabilities

        Returns:
            Dictionary with ROC curve data and confidence intervals
        """
        y_true = np.array(y_true)
        y_prob = np.array(y_prob)
        n_samples = len(y_true)

        # Calculate main ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)

        # Bootstrap for confidence intervals
        bootstrapped_scores = []
        mean_fpr = np.linspace(0, 1, 100)
        tprs = []

        for i in range(min(self.n_bootstraps, 100)):
            indices = resample(range(n_samples), replace=True,
                             n_samples=n_samples, random_state=i)

            if len(np.unique(y_true[indices])) < 2:
                continue

            # Calculate AUC
            score = roc_auc_score(y_true[indices], y_prob[indices])
            bootstrapped_scores.append(score)

            # Calculate TPR curve
            fpr_boot, tpr_boot, _ = roc_curve(y_true[indices], y_prob[indices])
            tpr_interp = interp(mean_fpr, fpr_boot, tpr_boot)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)

        # Calculate confidence intervals for AUC
        lower_auc = max(0.0, np.percentile(bootstrapped_scores, 100 * self.alpha))
        upper_auc = min(1.0, np.percentile(bootstrapped_scores, 100 * (1.0 - self.alpha)))

        # Calculate confidence intervals for TPR
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)

        return {
            'fpr': fpr,
            'tpr': tpr,
            'auc': roc_auc,
            'auc_ci_lower': lower_auc,
            'auc_ci_upper': upper_auc,
            'mean_fpr': mean_fpr,
            'mean_tpr': mean_tpr,
            'tpr_lower': tprs_lower,
            'tpr_upper': tprs_upper
        }

    def calculate_macro_roc_ci(self, y_true, y_prob, classes):
        """
        Calculate macro-average ROC curve for multi-class

        Args:
            y_true: True labels
            y_prob: Predicted probabilities [N, n_classes]
            classes: Array of class labels

        Returns:
            Dictionary with macro ROC curve data
        """
        y_true = np.array(y_true)
        n_classes = len(classes)

        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=classes)

        # Calculate per-class ROC curves
        all_fpr = np.linspace(0, 1, 100)
        mean_tpr = np.zeros_like(all_fpr)
        class_aucs = []

        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
            mean_tpr += interp(all_fpr, fpr, tpr)
            class_aucs.append(auc(fpr, tpr))

        # Compute macro-average
        mean_tpr /= n_classes
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0
        macro_auc = auc(all_fpr, mean_tpr)

        # Bootstrap for confidence intervals
        tprs_boot = []
        aucs_boot = []

        for i in range(self.n_bootstraps):
            indices = resample(range(len(y_true)), replace=True,
                             n_samples=len(y_true), random_state=i)

            if len(np.unique(y_true[indices])) < n_classes:
                continue

            # Calculate macro ROC for this bootstrap sample
            y_true_boot = y_true_bin[indices]
            y_prob_boot = y_prob[indices]

            fpr_curves = []
            tpr_curves = []
            boot_aucs = []

            for j in range(n_classes):
                if len(np.unique(y_true_boot[:, j])) < 2:
                    continue

                fpr, tpr, _ = roc_curve(y_true_boot[:, j], y_prob_boot[:, j])
                fpr_curves.append(fpr)
                tpr_curves.append(tpr)
                boot_aucs.append(auc(fpr, tpr))

            if len(fpr_curves) < n_classes:
                continue

            # Calculate mean TPR
            boot_mean_tpr = np.zeros_like(all_fpr)
            for fpr, tpr in zip(fpr_curves, tpr_curves):
                boot_mean_tpr += interp(all_fpr, fpr, tpr)
            boot_mean_tpr /= len(fpr_curves)

            tprs_boot.append(boot_mean_tpr)
            aucs_boot.append(np.mean(boot_aucs))

        # Calculate confidence intervals
        mean_tpr_boot = np.mean(tprs_boot, axis=0)
        std_tpr = np.std(tprs_boot, axis=0)
        tpr_lower = np.maximum(mean_tpr_boot - std_tpr, 0)
        tpr_upper = np.minimum(mean_tpr_boot + std_tpr, 1)
        auc_ci_lower = max(0, np.percentile(aucs_boot, 100 * self.alpha))
        auc_ci_upper = min(1, np.percentile(aucs_boot, 100 * (1.0 - self.alpha)))

        return {
            'fpr': all_fpr,
            'tpr': mean_tpr,
            'auc': macro_auc,
            'auc_ci_lower': auc_ci_lower,
            'auc_ci_upper': auc_ci_upper,
            'tpr_lower': tpr_lower,
            'tpr_upper': tpr_upper,
            'class_aucs': class_aucs
        }


# ============================================================================
# Complete Training Pipeline
# ============================================================================
def train_phenotype_classifier(X, y, test_size=0.2, random_state=42,
                               n_estimators=100, max_depth=5,
                               learning_rate=0.1):
    """
    Complete training pipeline for patient phenotype classification

    Args:
        X: Feature matrix [N, D]
        y: Labels [N]
        test_size: Fraction of data for testing
        random_state: Random seed
        n_estimators: XGBoost parameter
        max_depth: XGBoost parameter
        learning_rate: XGBoost parameter

    Returns:
        classifier: Trained classifier
        results: Dictionary with evaluation results
    """

    print(f"Training classifier on {X.shape[0]} samples with {X.shape[1]} features")
    print(f"Label distribution:\n{pd.Series(y).value_counts()}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Training set: {X_train.shape[0]}, Test set: {X_test.shape[0]}")

    # Train classifier
    classifier = PatientPhenotypeClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state
    )
    classifier.fit(X_train, y_train)

    # Make predictions
    y_train_pred = classifier.predict(X_train)
    y_test_pred = classifier.predict(X_test)
    y_train_prob = classifier.predict_proba(X_train)
    y_test_prob = classifier.predict_proba(X_test)

    # Calculate metrics
    train_accuracy = (y_train == y_train_pred).mean()
    test_accuracy = (y_test == y_test_pred).mean()

    print(f"\nTraining accuracy: {train_accuracy:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    print("\nTest set classification report:")
    print(classification_report(y_test, y_test_pred))

    # Calculate ROC with CI
    evaluator = BootstrapEvaluator(n_bootstraps=1000)

    if classifier.is_binary:
        roc_results = evaluator.calculate_roc_ci(y_test, y_test_prob[:, 1])
        print(f"\nTest AUC: {roc_results['auc']:.4f} "
              f"(95% CI: {roc_results['auc_ci_lower']:.4f}-{roc_results['auc_ci_upper']:.4f})")
    else:
        classes = np.unique(y_train)
        roc_results = evaluator.calculate_macro_roc_ci(y_test, y_test_prob, classes)
        print(f"\nMacro-average Test AUC: {roc_results['auc']:.4f} "
              f"(95% CI: {roc_results['auc_ci_lower']:.4f}-{roc_results['auc_ci_upper']:.4f})")

    # Confusion matrix
    cm_test = confusion_matrix(y_test, y_test_pred)

    # Compile results
    results = {
        'classifier': classifier,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'y_train': y_train,
        'y_test': y_test,
        'y_train_pred': y_train_pred,
        'y_test_pred': y_test_pred,
        'y_train_prob': y_train_prob,
        'y_test_prob': y_test_prob,
        'confusion_matrix': cm_test,
        'roc_results': roc_results
    }

    return classifier, results


# ============================================================================
# Example Usage
# ============================================================================
if __name__ == "__main__":
    # Generate synthetic data for demonstration
    np.random.seed(42)
    n_samples = 1000
    n_features = 100
    n_classes = 3

    # Simulate multi-class patient data
    X = np.random.randn(n_samples, n_features)

    # Create synthetic labels with class imbalance
    y = np.random.choice(n_classes, size=n_samples, p=[0.6, 0.25, 0.15])

    print("="*70)
    print("Patient Phenotype Classification - Core Algorithm")
    print("="*70)

    # Train classifier
    classifier, results = train_phenotype_classifier(
        X, y,
        test_size=0.2,
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1
    )

    # Display feature importance
    print("\nTop 10 most important features:")
    feature_names = [f"feature_{i}" for i in range(n_features)]
    importance_df = classifier.get_feature_importance(feature_names, top_k=10)
    print(importance_df)

    print("\n" + "="*70)
    print("Classification complete!")
    print("="*70)
