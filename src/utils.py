"""
Shared data manipulation and evaluation utilities for Bayesian classifiers.
Provides data loading, dataset splitting, and precision/recall/F1 scoring functions.
"""

import numpy as np
import pandas as pd


def load_data(path="data/WineQT.csv"):
    """
    Loads dataset from the specified path, dropping the 'Id' column.

    Args:
        path (str): File path to the dataset CSV.

    Returns:
        tuple: A tuple containing:
            - np.ndarray: Feature matrix X.
            - np.ndarray: Target vector y.
    """
    df = pd.read_csv(path)
    df = df.drop(columns=["Id"])
    X = df.drop(columns=["quality"]).values
    y = df["quality"].values
    return X, y


def train_test_split(X, y, test_size=0.2, seed=42):
    """
    Splits feature matrix and target vector into training and testing sets.

    Args:
        X (np.ndarray): Feature matrix.
        y (np.ndarray): Target vector.
        test_size (float): Proportion of the dataset to include in the test split.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple: X_train, X_test, y_train, y_test.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    split = int(len(y) * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def f1_per_class(y_true, y_pred):
    """
    Computes precision, recall, and F1-score for each class independently.

    Args:
        y_true (np.ndarray): Ground truth target labels.
        y_pred (np.ndarray): Predicted target labels.

    Returns:
        tuple: A tuple containing:
            - dict: Metric definitions mapping each class to its precision, recall, and F1.
            - float: Macro F1-score averaged across all classes.
    """
    classes = np.unique(y_true)
    results = {}
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )
        results[c] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    macro_f1 = np.mean([v["f1"] for v in results.values()])
    return results, round(macro_f1, 4)

def standardize(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-9
    return (X_train - mean) / std, (X_test - mean) / std