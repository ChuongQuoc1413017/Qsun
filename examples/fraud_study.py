# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Unsupervised fraud detection on real credit-card transactions: quantum kernel against classical baselines
    data  : https://www.openml.org/d/1597 (creditcard.arff, 150 MB, not included; MD5 178bcf9bb1f31a3dfe12d0e577884add)
            A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, IEEE CIDM 2015
    split : by time. Training: 500 random normal transactions of day 1. Tuning: 10000 other normal transactions and the
            frauds of day 1 (weighted to the true fraud rate), 8 configurations per model. Test: all of day 2, once
    models: one-class SVM with a quantum or a Gaussian kernel, isolation forest, Mahalanobis distance; on the first 4 or 8
            principal components of the file, or on all the 29 features (quantum: 10 qubits, 3 uploads per layer)
    run   : python fraud_study.py creditcard.arff        (from examples/; about half an hour, needs scikit-learn)
            the results are written in fraud_study_results.csv
"""
import csv
import sys
sys.path.insert(0, '..')                       # repository root, where the Qsun package lives
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, RY, RZ
from Qsun.Qapplication.Qfinance import load_transactions
from Qsun.Qapplication.Qfinance.Qfraud_detection import QuantumOneClassSVM

def wide_map(n_layers, n_qubits=10):
    """data re-uploading with more features than qubits"""
    def encode(x):
        circuit = Qubit(n_qubits)
        for _ in range(n_layers):
            for i, v in enumerate(x):
                (RY if (i//n_qubits) % 2 == 0 else RZ)(circuit, i % n_qubits, float(v))
                if i % n_qubits == n_qubits - 1 or i == len(x) - 1:
                    for q in range(n_qubits - 1):
                        CNOT(circuit, q, q + 1)
        return circuit
    return encode

class Mahalanobis:
    def fit(self, X):
        self.mean, self.inverse = X.mean(axis=0), np.linalg.inv(np.cov(X.T))
        return self

    def score_samples(self, X):
        d = X - self.mean
        return np.einsum('ij,jk,ik->i', d, self.inverse, d)

class Forest:
    def __init__(self, max_samples, seed):
        self.model = IsolationForest(n_estimators=200, max_samples=max_samples, random_state=seed)

    def fit(self, X):
        self.model.fit(X)
        return self

    def score_samples(self, X):
        return -self.model.score_samples(X)

SCALES = [(a, layers) for a in (0.03, 0.1, 0.3, 1.0) for layers in (1, 2)]
GAMMAS = [float(g) for g in np.geomspace(0.001, 3, 8)]
TREES = [16, 32, 64, 96, 128, 256, 384, 500]

def models(n_features, seed):
    """name -> (configurations, constructor)"""
    quantum = (lambda c: QuantumOneClassSVM(nu=0.1, scale=c[0], n_layers=c[1])) if n_features <= 10 else \
        (lambda c: QuantumOneClassSVM(nu=0.1, scale=c[0], feature_map=wide_map(c[1])))
    return {'quantum kernel': (SCALES, quantum),
            'Gaussian kernel': (GAMMAS, lambda g: QuantumOneClassSVM(nu=0.1, kernel='rbf', gamma=g)),
            'isolation forest': (TREES, lambda m: Forest(m, seed)), 'Mahalanobis distance': ([None], lambda _: Mahalanobis())}

def score(model, X, block=4000):
    return np.concatenate([model.score_samples(X[i:i + block]) for i in range(0, len(X), block)])

def study(path, features=(4, 8, 29), seeds=range(5)):
    X, y, _ = load_transactions(path)
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)             # repeated rows are kept once
    X, y = X[np.sort(first)], y[np.sort(first)]
    day_1 = X[:, 0] < 86400
    F = np.column_stack([X[:, 1:29], np.log1p(X[:, 29])])    # V1 ... V28 and the logarithm of the amount
    test, rows = np.flatnonzero(~day_1), []
    for seed in seeds:
        normal = np.random.default_rng(seed).permutation(np.flatnonzero(day_1 & (y == 0)))
        train, tune = normal[:500], np.concatenate([normal[500:10500], np.flatnonzero(day_1 & (y == 1))])
        weight = np.where(y[tune] == 1, 1.0, np.sum(day_1 & (y == 0))/10000)
        for n in features:
            A = F[:, :n]
            for name, (configurations, make) in models(n, seed).items():
                value = lambda c: average_precision_score(y[tune], score(make(c).fit(A[train]), A[tune]), sample_weight=weight)
                best = max(configurations, key=value) if len(configurations) > 1 else configurations[0]
                s = score(make(best).fit(A[train]), A[test])
                top = np.argsort(-s, kind='stable')[:200]
                rows.append({'model': name, 'features': n, 'seed': seed, 'configuration': best,
                             'average_precision': round(average_precision_score(y[test], s), 4),
                             'roc_auc': round(roc_auc_score(y[test], s), 4), 'frauds_in_200_alerts': int(y[test][top].sum())})
                print(rows[-1], flush=True)
    return rows

if __name__ == '__main__':
    results = study(sys.argv[1] if len(sys.argv) > 1 else 'creditcard.arff')
    with open('fraud_study_results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
