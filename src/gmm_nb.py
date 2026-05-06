"""Gaussian Mixture Model (GMM) based naive Bayes classifier.

This module implements a probabilistic classifier that uses Gaussian Mixture Models
to model the likelihood of features for each class. It assumes feature independence
(naive Bayes assumption) but uses mixtures of Gaussians to capture multi-modal
distributions within each class, providing more flexibility than single Gaussian
distributions.

The GMM component is trained using the Expectation-Maximization (EM) algorithm.

Typical usage:
    >>> from gmm_nb import GMMClassifier
    >>> model = GMMClassifier(n_components=2)
    >>> model.fit(X_train, y_train)
    >>> predictions = model.predict(X_test)
"""

import numpy as np
from utils import load_data, train_test_split, f1_per_class


class GMM:
    """Gaussian Mixture Model fitted using Expectation-Maximization algorithm.
    
    Represents a mixture of K Gaussian distributions with learned means, covariances,
    and mixing weights. Uses EM algorithm for parameter estimation from unlabeled data.
    """
    
    def __init__(self, n_components=2, max_iter=100, tol=1e-4):
        """Initialize Gaussian Mixture Model.
        
        Args:
            n_components (int, optional): Number of Gaussian mixture components (K).
                Defaults to 2.
            max_iter (int, optional): Maximum number of EM iterations. Defaults to 100.
            tol (float, optional): Convergence tolerance for mean estimates.
                EM stops if changes in means are below this threshold. Defaults to 1e-4.
        """
        self.K = n_components
        self.max_iter = max_iter
        self.tol = tol

    def _init_params(self, X):
        """Initialize GMM parameters randomly.
        
        Initializes K component means by sampling K random data points,
        covariances as identity matrices, and mixing weights uniformly.
        
        Args:
            X (np.ndarray): Training data of shape (n_samples, n_features).
        """
        n, d = X.shape
        # Randomly select K points from data as initial means
        idx = np.random.choice(n, self.K, replace=False)
        self.means = X[idx].copy()
        # Initialize isotropic covariances (identity matrices)
        self.covs = [np.eye(d) for _ in range(self.K)]
        # Initialize mixing weights uniformly
        self.weights = np.ones(self.K) / self.K

    def _log_pdf(self, X, mean, cov):
        """Compute log-probability density of multivariate Gaussian.
        
        Computes the log-probability of observations under a Gaussian with
        specified mean and covariance matrix using the Mahalanobis distance.
        
        Args:
            X (np.ndarray): Data matrix of shape (n_samples, n_features).
            mean (np.ndarray): Mean vector of shape (n_features,).
            cov (np.ndarray): Covariance matrix of shape (n_features, n_features).
        
        Returns:
            np.ndarray: Log-probabilities of shape (n_samples,).
        """
        d = len(mean)
        diff = X - mean
        # Use log-determinant for numerical stability
        sign, logdet = np.linalg.slogdet(cov)
        inv_cov = np.linalg.inv(cov)
        # Compute Mahalanobis distance squared: (x-μ)^T Σ^-1 (x-μ)
        mahal = np.einsum('ij,jk,ik->i', diff, inv_cov, diff)
        # Log-PDF: -0.5 * (d*log(2π) + log|Σ| + ||x-μ||_Σ^2)
        return -0.5 * (d * np.log(2 * np.pi) + logdet + mahal)

    def _e_step(self, X):
        """Expectation step of EM algorithm.
        
        Computes posterior responsibilities: the probability that each sample
        belongs to each component, given current model parameters.
        
        Args:
            X (np.ndarray): Data matrix of shape (n_samples, n_features).
        
        Returns:
            np.ndarray: Responsibility matrix of shape (n_samples, K) where
                responsibilities[i, k] = P(component k | x_i).
        """
        # Compute log of weighted likelihood: log(w_k) + log p(x|component k)
        log_resp = np.array([
            np.log(self.weights[k] + 1e-300) + self._log_pdf(X, self.means[k], self.covs[k])
            for k in range(self.K)
        ]).T  # Shape: (n_samples, K)
        
        # Log-sum-exp trick for numerical stability: normalize in log space
        log_resp -= log_resp.max(axis=1, keepdims=True)
        resp = np.exp(log_resp)
        # Normalize to get valid probabilities
        resp /= resp.sum(axis=1, keepdims=True)
        return resp

    def _m_step(self, X, resp):
        """Maximization step of EM algorithm.
        
        Updates model parameters (means, covariances, mixing weights) to maximize
        the expected log-likelihood given the current responsibilities.
        
        Args:
            X (np.ndarray): Data matrix of shape (n_samples, n_features).
            resp (np.ndarray): Responsibility matrix of shape (n_samples, K).
        """
        n, d = X.shape
        # Effective sample count for each component
        Nk = resp.sum(axis=0)  # Shape: (K,)
        
        # Update mixing weights: proportion of data assigned to each component
        self.weights = Nk / n
        # Update means: weighted average of data points per component
        self.means = (resp.T @ X) / Nk[:, None]  # Shape: (K, d)
        
        # Update covariances for each component
        for k in range(self.K):
            diff = X - self.means[k]
            # Weighted covariance: E[(x - μ_k)(x - μ_k)^T]
            self.covs[k] = (resp[:, k:k+1] * diff).T @ diff / Nk[k]
            # Add regularization to ensure numerical stability and positive definiteness
            self.covs[k] += np.eye(d) * 1e-6

    def fit(self, X):
        """Fit GMM to data using EM algorithm.
        
        Iteratively runs E and M steps until convergence (mean parameters
        change less than tolerance) or max iterations reached.
        
        Args:
            X (np.ndarray): Training data of shape (n_samples, n_features).
        """
        self._init_params(X)
        for iteration in range(self.max_iter):
            old_means = self.means.copy()
            # E-step: compute responsibilities
            resp = self._e_step(X)
            # M-step: update parameters based on responsibilities
            self._m_step(X, resp)
            # Check for convergence
            if np.allclose(self.means, old_means, atol=self.tol):
                break

    def score_samples(self, X):
        """Compute log-likelihood of samples under the GMM.
        
        For each sample, returns log P(x) = log(sum_k w_k * p(x|component k)).
        
        Args:
            X (np.ndarray): Data matrix of shape (n_samples, n_features).
        
        Returns:
            np.ndarray: Log-likelihoods of shape (n_samples,).
        """
        # Compute weighted log-likelihood for each component
        log_probs = np.array([
            np.log(self.weights[k] + 1e-300) + self._log_pdf(X, self.means[k], self.covs[k])
            for k in range(self.K)
        ]).T  # Shape: (n_samples, K)
        
        # Log-sum-exp trick for numerical stability and marginal likelihood
        max_lp = log_probs.max(axis=1, keepdims=True)
        return np.log(np.exp(log_probs - max_lp).sum(axis=1)) + max_lp.squeeze()


class GMMClassifier:
    """Naive Bayes classifier using Gaussian Mixture Models for each class.
    
    Learns a separate GMM for each class to model the joint distribution of
    features within that class. Uses Bayes theorem for classification:
    P(y|x) ∝ P(x|y) * P(y), where P(x|y) is estimated by the fitted GMM.
    """
    
    def __init__(self, n_components=2):
        """Initialize GMM-based Naive Bayes classifier.
        
        Args:
            n_components (int, optional): Number of Gaussian components per class-specific GMM.
                Defaults to 2. May be reduced for classes with few samples.
        """
        self.K = n_components
        self.classes = None
        self.priors = {}
        self.gmms = {}

    def fit(self, X, y):
        """Fit the GMM classifier on training data.
        
        Learns class priors and fits a separate GMM to each class. The number of
        components for each class is adjusted based on class size (min(K, n_samples // 5)).
        
        Args:
            X (np.ndarray): Training feature matrix of shape (n_samples, n_features).
            y (np.ndarray): Training labels of shape (n_samples,).
        """
        self.classes = np.unique(y)
        n = len(y)
        # Set random seed for reproducibility
        np.random.seed(42)
        
        for c in self.classes:
            # Extract data for this class
            X_c = X[y == c]
            # Compute class prior: P(y)
            self.priors[c] = len(X_c) / n
            
            # Adjust number of components based on class size
            # Use at most K components, but reduce if class is small
            k = min(self.K, len(X_c) // 5) or 1
            
            # Fit GMM for this class
            gmm = GMM(n_components=k)
            gmm.fit(X_c)
            self.gmms[c] = gmm

    def predict(self, X):
        """Predict class labels for test samples using Bayes rule.
        
        For each test sample, computes log posterior probability for each class
        and selects the class with maximum posterior probability.
        log P(y|x) = log P(x|y) + log P(y)
        
        Args:
            X (np.ndarray): Test feature matrix of shape (n_test, n_features).
        
        Returns:
            np.ndarray: Predicted class labels of shape (n_test,).
        """
        log_probs = []
        for c in self.classes:
            # Compute log posterior: log P(x|y) + log P(y)
            # P(x|y) comes from the GMM fitted to class c
            lp = np.log(self.priors[c]) + self.gmms[c].score_samples(X)
            log_probs.append(lp)
        # Select class with highest posterior probability for each sample
        return self.classes[np.argmax(np.array(log_probs).T, axis=1)]


if __name__ == '__main__':
    # Load wine quality dataset and split into train/test sets
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # Train GMM classifier with 2 components per class
    model = GMMClassifier(n_components=2)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluate model performance using F1-score per class
    results, macro_f1 = f1_per_class(y_test, y_pred)
    print("=== GMM Classifier ===")
    for c, metrics in results.items():
        print(f"  Class {c}: {metrics}")
    print(f"  Macro F1: {macro_f1}")