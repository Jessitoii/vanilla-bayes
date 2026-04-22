"""
Multivariate Gaussian Bayes classifier implementation.
Models feature dependencies using a full covariance matrix for each class.
"""

import numpy as np
from utils import load_data, train_test_split, f1_per_class


class MultivariateNB:
    """
    Multivariate Gaussian classifier (Generative Bayes).

    Attributes:
        classes (np.ndarray): Unique class labels.
        priors (dict): Class prior probabilities.
        means (dict): Mean vectors for each class.
        covs (dict): Covariance matrices for each class.
    """

    def __init__(self):
        self.classes = None
        self.priors = {}
        self.means = {}
        self.covs = {}

    def fit(self, X, y):
        """
        Fits the model by estimating class-specific means and covariance matrices.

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
            # Add diagonal epsilon to ensure covariance remains positive definite and invertible.
            self.covs[c] = np.cov(X_c.T) + np.eye(X_c.shape[1]) * 1e-6

    def _log_pdf(self, X, mean, cov):
        k = len(mean)
        diff = X - mean
        sign, logdet = np.linalg.slogdet(cov)
        inv_cov = np.linalg.inv(cov)
        mahal = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        return -0.5 * (k * np.log(2 * np.pi) + logdet + mahal)

    def predict(self, X):
        """
        Classifies input samples into the most probable class.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            np.ndarray: Predicted class labels.
        """
        log_probs = []
        for c in self.classes:
            lp = np.log(self.priors[c])
            lp += self._log_pdf(X, self.means[c], self.covs[c])
            log_probs.append(lp)
        return self.classes[np.argmax(np.array(log_probs).T, axis=1)]


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    model = MultivariateNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results, macro_f1 = f1_per_class(y_test, y_pred)
    print("=== Multivariate Bayes ===")
    for c, metrics in results.items():
        print(f"  Class {c}: {metrics}")
    print(f"  Macro F1: {macro_f1}")
