import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    log_loss,
)


def calculate_specificity(y_true, y_pred):
    """
    Calculate specificity (True Negative Rate).

    Specificity = TN / (TN + FP)
    """
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    denominator = tn + fp

    if denominator == 0:
        return np.nan

    return tn / denominator


def evaluate_classifier(
    y_true,
    y_pred,
    y_prob=None,
    model_name="Model",
):
    """
    Evaluate a binary classification model.

    Parameters
    ----------
    y_true : array-like
        True binary labels.

    y_pred : array-like
        Predicted binary labels.

    y_prob : array-like, optional
        Predicted probabilities for the positive class.

    model_name : str
        Name of the model.

    Returns
    -------
    dict
        Dictionary containing evaluation metrics.
    """

    results = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "Specificity": calculate_specificity(
            y_true,
            y_pred,
        ),
        "F1 Score": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
    }

    if y_prob is not None:
        results["ROC AUC"] = roc_auc_score(
            y_true,
            y_prob,
        )

        results["Log Loss"] = log_loss(
            y_true,
            y_prob,
            labels=[0, 1],
        )

    return results


def metrics_table(results):
    """
    Convert model evaluation results into a DataFrame.
    """
    return pd.DataFrame(results).set_index("Model")