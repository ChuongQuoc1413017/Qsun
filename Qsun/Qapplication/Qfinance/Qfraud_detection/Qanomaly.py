# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Unsupervised fraud detection: one-class support vector machine with a quantum kernel
    normal transactions are mapped to quantum states |phi(x)>, kernel K(x, x') = |<phi(x)|phi(x')>|^2
    one-class SVM: the hyperplane that separates the data from the origin with the largest margin,
        minimize 1/2 a^T K a   subject to  0 <= a_i <= 1/(nu T),  sum a_i = 1          (nu: allowed fraction of outliers)
        score(x) = rho - sum_i a_i K(x_i, x):  larger = more anomalous
    frauds are rare, so accuracy means nothing (0.99 by answering 'never'): the metric is the average precision
    feature map with data re-uploading: layers of RY(x_i) RZ(x_i) rotations and a CNOT chain
    a quantum kernel is not better than a classical one by itself: compare with kernel='rbf' on the same data

References: O. Kyriienko and E. B. Magnusson, arXiv:2208.01203 (2022); B. Scholkopf et al., Neural Comput. 13, 1443 (2001);
            A. Ferenczi et al., arXiv:2510.01129 (2025) (credit default with projected quantum features)
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, RY, RZ
from Qsun.Qapplication.Qml.Qkernel_methods import feature_states

def reuploading_encode(sample, n_layers=2):
    """one qubit per feature; every layer uploads the data again"""
    circuit = Qubit(len(sample))
    for layer in range(n_layers):
        for q, x in enumerate(sample):
            RY(circuit, q, float(x))
            RZ(circuit, q, float(x))
        for q in range(len(sample) - 1):
            CNOT(circuit, q, q + 1)
    return circuit

def rbf_kernel(X1, X2, gamma=None):
    """exp(-gamma |x - x'|^2), default gamma = 1/(features * variance of X2)"""
    X1, X2 = np.asarray(X1, dtype=float), np.asarray(X2, dtype=float)
    gamma = 1/(X2.shape[1]*max(X2.var(), 1e-12)) if gamma is None else gamma
    return np.exp(-gamma*np.maximum((X1**2).sum(1)[:, None] + (X2**2).sum(1)[None] - 2*X1 @ X2.T, 0))

def average_precision(labels, scores):
    """area under the precision-recall curve: sum_k (R_k - R_{k-1}) P_k over the decreasing scores (ties together)"""
    labels, scores = np.asarray(labels).astype(bool), np.asarray(scores, dtype=float)
    if not labels.any():
        raise ValueError("average precision needs at least one positive label")
    order = np.argsort(-scores, kind='stable')
    hits, s = np.cumsum(labels[order]), scores[order]
    last = np.append(s[1:] != s[:-1], True)
    hits, count = hits[last], (np.arange(len(s)) + 1)[last]
    return float(np.sum(np.diff(np.concatenate([[0], hits]))/labels.sum()*hits/count))

def one_class_smo(K, nu=0.1, tol=1e-6, max_iterations=100000):
    """solve the one-class SVM dual by moving weight between the most violating pair; return (alpha, rho)"""
    T = len(K)
    if not 0 < nu <= 1:
        raise ValueError("nu must be in (0, 1]")
    C = 1/(nu*T)
    alpha = np.zeros(T)
    full = int(nu*T + 1e-12)
    alpha[:full] = C
    if full < T:
        alpha[full] = max(1 - full*C, 0.0)
    G = K @ alpha
    for _ in range(max_iterations):
        up, down = alpha < C - 1e-14, alpha > 1e-14
        if not up.any() or not down.any():
            break
        i = np.flatnonzero(up)[np.argmin(G[up])]
        j = np.flatnonzero(down)[np.argmax(G[down])]
        if G[j] - G[i] < tol:
            break
        delta = min((G[j] - G[i])/max(K[i, i] + K[j, j] - 2*K[i, j], 1e-12), C - alpha[i], alpha[j])
        alpha[i] += delta
        alpha[j] -= delta
        G += delta*(K[:, i] - K[:, j])
    free = (alpha > 1e-9*C) & (alpha < C*(1 - 1e-9))
    rho = G[free].mean() if free.any() else (G[alpha > 0].max() + (G[alpha <= 0].min() if (alpha <= 0).any() else G.max()))/2
    return alpha, float(rho)

class QuantumOneClassSVM:
    def __init__(self, nu=0.1, kernel='quantum', feature_map=None, n_layers=2, scale=1.0, gamma=None):
        """kernel: 'quantum' (feature_map, default reuploading_encode with n_layers) or 'rbf' (gamma)
        scale: the standardized features are multiplied by it before the encoding (bandwidth of the quantum kernel)"""
        if kernel not in ('quantum', 'rbf'):
            raise ValueError("kernel must be 'quantum' or 'rbf'")
        self.nu, self.kernel, self.scale, self.gamma = nu, kernel, scale, gamma
        self.feature_map = feature_map or (lambda x: reuploading_encode(x, n_layers))

    def _features(self, X):
        X = (np.asarray(X, dtype=float) - self.mean_)/self.std_
        return np.asarray(feature_states(self.scale*X, self.feature_map)) if self.kernel == 'quantum' else X

    def _gram(self, F1, F2):
        return np.abs(F1.conj() @ F2.T)**2 if self.kernel == 'quantum' else rbf_kernel(F1, F2, self.gamma_)

    def fit(self, X):
        """X: transactions (mostly normal), no labels"""
        X = np.asarray(X, dtype=float)
        self.mean_, self.std_ = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-12)
        F = self._features(X)
        # Updated on Wednesday Dec 23, 2026: a second fit kept the default gamma of the first data
        self.gamma_ = 1/(X.shape[1]*max(F.var(), 1e-12)) if self.kernel == 'rbf' and self.gamma is None else self.gamma
        self.alpha_, self.rho_ = one_class_smo(self._gram(F, F), self.nu)
        keep = self.alpha_ > 1e-12
        self.support_, self.weights_ = F[keep], self.alpha_[keep]
        return self

    def score_samples(self, X):
        """anomaly score, larger = more anomalous, > 0: outside the learned region"""
        return self.rho_ - self._gram(self._features(X), self.support_) @ self.weights_

    def predict(self, X):
        """1: anomaly (possible fraud), 0: normal
        Updated on Wednesday Dec 23, 2026: the scores of the support vectors on the boundary are 0 within the tolerance of
        one_class_smo (1e-6), and a threshold of 1e-9 flagged them: more than a fraction nu of the training data"""
        return (self.score_samples(X) > 1e-6).astype(int)

    def score(self, X, labels):
        """average precision (1 = fraud)"""
        return average_precision(labels, self.score_samples(X))

def synthetic_transactions(n_normal=300, n_fraud=15, n_features=4, seed=None):
    """(X, labels): correlated normal transactions, and frauds that break the correlations while every feature alone keeps
    a normal value; synthetic data, for demonstrations only"""
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n_normal, 1))
    normal = 0.9*factor + np.sqrt(1 - 0.81)*rng.normal(size=(n_normal, n_features))
    fraud = rng.normal(size=(n_fraud, n_features))
    X = np.concatenate([normal, fraud])
    labels = np.concatenate([np.zeros(n_normal, int), np.ones(n_fraud, int)])
    order = rng.permutation(len(X))
    return X[order], labels[order]
