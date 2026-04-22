"""
Histogram-based Naive Bayes classifier implementation.
Uses discretized frequency counts (PMF) to model feature distributions.
"""

import numpy as np
from utils import load_data, train_test_split, f1_per_class


class HistogramNB:
    """
    Histogram Naive Bayes classifier using discrete binning.

    Args:
        bins (int): Number of bins for feature discretization.

    Attributes:
        histograms (dict): Probability mass functions for each class and feature.
        edges (list): Global bin edges computed across the full feature space.
    """

    def __init__(self, bins=20):
        self.bins = bins
        self.classes = None
        self.priors = {}
        self.histograms = {}

    def fit(self, X, y):
        """
        Trains the model by computing frequency-based probabilities for each feature bin.

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target vector.
        """
        self.classes = np.unique(y)
        n = len(y)
        # Compute global bin edges to ensure consistent interval alignment across all classes.
        self.edges = [
            np.linspace(X[:, j].min(), X[:, j].max(), self.bins + 1)
            for j in range(X.shape[1])
        ]
        for c in self.classes:
            X_c = X[y == c]
            self.priors[c] = len(X_c) / n
            self.histograms[c] = {}
            for j in range(X.shape[1]):
                counts, _ = np.histogram(X_c[:, j], bins=self.edges[j])
                # Apply Laplace smoothing to avoid zero-probability bins
                counts = counts + 1
                probs = counts / counts.sum()
                self.histograms[c][j] = probs

    def _get_bin(self, value, edges):
        idx = np.searchsorted(edges[1:-1], value)
        return idx

    def predict_proba(self, X):
        """
        Calculates log-probabilities for each class.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            np.ndarray: Matrix of log-probabilities for each class.
        """
        log_probs = []
        for c in self.classes:
            lp = np.log(self.priors[c])
            for j in range(X.shape[1]):
                bins = self._get_bin(X[:, j], self.edges[j])
                lp += np.log(self.histograms[c][j][bins])
            log_probs.append(lp)
        return np.array(log_probs).T

    def predict(self, X):
        """
        Predicts class labels for the provided features.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            np.ndarray: Predicted labels.
        """
        log_probs = self.predict_proba(X)
        return self.classes[np.argmax(log_probs, axis=1)]


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    model = HistogramNB(bins=20)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results, macro_f1 = f1_per_class(y_test, y_pred)
    print("=== Histogram Naive Bayes ===")
    for c, metrics in results.items():
        print(f"  Class {c}: {metrics}")
    print(f"  Macro F1: {macro_f1}")
