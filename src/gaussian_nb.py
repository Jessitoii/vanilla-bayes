"""
Gaussian Naive Bayes classifier implementation.
Assumes features follow an independent Gaussian distribution for each class.
"""

import numpy as np
from utils import load_data, train_test_split, f1_per_class


class GaussianNB:
    """
    Gaussian Naive Bayes classifier with independent feature assumptions.

    Attributes:
        classes (np.ndarray): Unique class labels.
        priors (dict): Log-prior probabilities for each class.
        means (dict): Mean vectors for each class and feature.
        stds (dict): Standard deviation vectors for each class and feature.
    """

    def __init__(self):
        self.classes = None
        self.priors = {}
        self.means = {}
        self.stds = {}

    def fit(self, X, y):
        """
        Fits the model to the training data by calculating class-conditional parameters.

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target vector.
        """
        self.classes = np.unique(y)
        n = len(y)
        for c in self.classes:
            X_c = X[y == c]
            self.priors[c] = len(X_c) / n
            self.means[c] = X_c.mean(axis=0)
            self.stds[c] = (
                X_c.std(axis=0) + 1e-9
            )  # Add epsilon to prevent division by zero

    def _log_pdf(self, X, mean, std):
        return -0.5 * np.log(2 * np.pi * std**2) - ((X - mean) ** 2) / (2 * std**2)

    def predict(self, X):
        """
        Predicts labels for the provided features.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            np.ndarray: Predicted class labels.
        """
        log_probs = []
        for c in self.classes:
            lp = np.log(self.priors[c])
            lp += self._log_pdf(X, self.means[c], self.stds[c]).sum(axis=1)
            log_probs.append(lp)
        return self.classes[np.argmax(np.array(log_probs).T, axis=1)]


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results, macro_f1 = f1_per_class(y_test, y_pred)
    print("=== Gaussian Naive Bayes ===")
    for c, metrics in results.items():
        print(f"  Class {c}: {metrics}")
    print(f"  Macro F1: {macro_f1}")
