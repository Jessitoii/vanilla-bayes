"""Kernel Density Estimation (KDE) based naive Bayes classifier.

This module implements a probabilistic classifier that uses kernel density estimation
to model the likelihood of features for each class. It assumes feature independence
given the class label (naive Bayes assumption) but uses non-parametric KDE to estimate
the density of each feature rather than assuming a specific distribution.

Typical usage:
    >>> from kde_nb import KDEClassifier
    >>> model = KDEClassifier(bandwidth=0.5)
    >>> model.fit(X_train, y_train)
    >>> predictions = model.predict(X_test)
"""

import numpy as np
from utils import load_data, train_test_split, f1_per_class


class KDEClassifier:
    """Kernel Density Estimation based Naive Bayes classifier.
    
    Uses Gaussian kernels to non-parametrically estimate the probability
    density function of features for each class, implementing a naive Bayes
    classifier with density estimation instead of parametric distributions.
    """
    
    def __init__(self, bandwidth=0.5):
        """Initialize the KDE classifier.
        
        Args:
            bandwidth (float, optional): Kernel bandwidth parameter controlling
                the width of the Gaussian kernels. Defaults to 0.5. Larger values
                result in smoother density estimates, smaller values fit training
                data more closely.
        """
        self.h = bandwidth
        self.classes = None
        self.priors = {}
        self.X_train = {}

    def fit(self, X, y):
        """Fit the KDE classifier on training data.
        
        Computes class priors and stores training data for each class.
        Actual density estimation is performed during prediction using KDE.
        
        Args:
            X (np.ndarray): Training feature matrix of shape (n_samples, n_features).
            y (np.ndarray): Training labels of shape (n_samples,).
        """
        self.classes = np.unique(y)
        n = len(y)
        for c in self.classes:
            X_c = X[y == c]
            # Compute prior probability for each class
            self.priors[c] = len(X_c) / n
            # Store training data for each class for KDE evaluation at prediction time
            self.X_train[c] = X_c

    def _log_kde(self, X, X_train):
        """Compute log-likelihood of test samples using kernel density estimation.
        
        Uses Gaussian kernels centered at training points. For numerical stability,
        applies log-sum-exp trick when aggregating kernel contributions.
        
        Args:
            X (np.ndarray): Test feature matrix of shape (n_test, n_features).
            X_train (np.ndarray): Training feature matrix of shape (n_train, n_features).
        
        Returns:
            np.ndarray: Log-likelihood estimates of shape (n_test,).
        """
        n_train, d = X_train.shape
        log_probs = []
        for x in X:
            # Compute standardized distances for Gaussian kernel: (x - x_i) / h
            diff = (x - X_train) / self.h
            # Gaussian kernel log-probability: log(1/(h*sqrt(2*pi))^d * exp(-0.5 * ||diff||^2))
            # Computed per-feature: -0.5 * sum(diff^2) - d * log(h * sqrt(2*pi))
            log_k = -0.5 * np.sum(diff**2, axis=1) - d * np.log(self.h * np.sqrt(2 * np.pi))
            
            # Log-sum-exp for numerical stability: log(sum(exp(log_k)))
            # This prevents underflow when exponentiating very negative values
            max_lk = log_k.max()
            log_prob = max_lk + np.log(np.exp(log_k - max_lk).sum()) - np.log(n_train)
            log_probs.append(log_prob)
        return np.array(log_probs)

    def predict(self, X):
        """Predict class labels for test samples.
        
        For each test sample, computes the posterior log-probability for each class:
        log P(y|x) = log P(x|y) + log P(y)
        and selects the class with highest posterior probability.
        
        Args:
            X (np.ndarray): Test feature matrix of shape (n_test, n_features).
        
        Returns:
            np.ndarray: Predicted class labels of shape (n_test,).
        """
        log_probs = []
        for c in self.classes:
            # Compute log posterior: log P(x|y) + log P(y)
            # where P(x|y) is estimated via KDE and P(y) is the class prior
            lp = np.log(self.priors[c]) + self._log_kde(X, self.X_train[c])
            log_probs.append(lp)
        # Select class with maximum posterior probability for each sample
        return self.classes[np.argmax(np.array(log_probs).T, axis=1)]


if __name__ == '__main__':
    # Load and split data
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # Train KDE classifier with Gaussian kernel bandwidth of 0.5
    model = KDEClassifier(bandwidth=0.5)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluate and report per-class metrics
    results, macro_f1 = f1_per_class(y_test, y_pred)
    print("=== KDE Classifier ===")
    for c, metrics in results.items():
        print(f"  Class {c}: {metrics}")
    print(f"  Macro F1: {macro_f1}")