# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Projected and trainable quantum kernels, and a test of their potential against a classical kernel
    fidelity kernel : |<phi(x)|phi(x')>|^2 concentrates (all the values become equal) when the number of qubits grows
    projected kernel: k(x, x') = exp(-gamma sum_q ||rho_q(x) - rho_q(x')||_F^2), rho_q = reduced state of qubit q, known
                      from the <X_q>, <Y_q>, <Z_q> of every sample: ||rho - rho'||_F^2 = |r - r'|^2/2 for the Bloch vectors r
    geometric_difference: g(K_c || K_q) = sqrt(|| sqrt(K_q) K_c^-1 sqrt(K_q) ||), kernels with trace N
                      small g (near 1): the classical kernel predicts at least as well for every labelling;
                      large g: labels exist for which the quantum kernel is better (not that the given labels are such)
    TrainableKernel : feature map with parameters (scales of the features and rotation layers) that maximize the centered
                      kernel-target alignment

References: H.-Y. Huang et al., Nat. Commun. 12, 2631 (2021) (projected kernels, geometric difference);
            T. Hubregtsen et al., Phys. Rev. A 106, 042431 (2022) (training by alignment)
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, RY, RZ
from Qsun.Qencodes import ZZFeatureMap_encode
from Qsun.Qapplication.Qml.Qkernel_methods import center_kernel, feature_states, kernel_target_alignment
from Qsun.Qapplication.Qoptimization.Qoptimizers import adam, finite_difference_gradient

def bloch_vectors(states):
    """(samples, qubits, 3): <X_q>, <Y_q>, <Z_q> of every state (rows of `states`)"""
    states = np.asarray(states)
    n = int(np.log2(states.shape[1]))
    out = np.empty((len(states), n, 3))
    for q in range(n):
        v = states.reshape(len(states), 2**q, 2, -1)
        c = np.sum(v[:, :, 0].conj()*v[:, :, 1], axis=(1, 2))
        out[:, q, 0], out[:, q, 1] = 2*c.real, 2*c.imag
        out[:, q, 2] = np.sum(np.abs(v[:, :, 0])**2 - np.abs(v[:, :, 1])**2, axis=(1, 2))
    return out

def projected_quantum_kernel(X1, X2=None, feature_map=ZZFeatureMap_encode, gamma=1.0):
    r1 = bloch_vectors(feature_states(X1, feature_map)).reshape(len(X1), -1)
    r2 = r1 if X2 is None else bloch_vectors(feature_states(X2, feature_map)).reshape(len(X2), -1)
    d = (r1**2).sum(axis=1)[:, None] + (r2**2).sum(axis=1)[None] - 2*r1 @ r2.T
    return np.exp(-gamma*np.maximum(d, 0)/2)

def geometric_difference(K_classical, K_quantum, regularization=1e-6):
    """g(K_c || K_q) >= 0; regularization: added to the eigenvalues of K_c (relative to trace N)"""
    N = len(K_classical)
    Kc, Kq = K_classical*N/np.trace(K_classical), K_quantum*N/np.trace(K_quantum)
    w, V = np.linalg.eigh(Kq)
    root = (V*np.sqrt(np.clip(w, 0, None))) @ V.T
    return float(np.sqrt(np.linalg.eigvalsh(root @ np.linalg.solve(Kc + regularization*np.eye(N), root)).max()))

class TrainableKernel:
    def __init__(self, n_features, n_layers=2, iterations=40, lr=0.1, seed=0):
        """layers of RY(w x + b) RZ(w' x + b') on every qubit (one per feature) and a CNOT ring"""
        self.n_features, self.n_layers = n_features, n_layers
        self.iterations, self.lr = iterations, lr
        rng = np.random.default_rng(seed)
        shape = (n_layers, n_features, 4)
        self.theta_ = (np.array([1.0, 0.0, 1.0, 0.0]) + rng.normal(scale=0.1, size=shape)).reshape(-1)
        self.history_ = None

    def feature_map(self, x, theta=None):
        w = (self.theta_ if theta is None else theta).reshape(self.n_layers, self.n_features, 4)
        circuit, n = Qubit(self.n_features), self.n_features
        for layer in w:
            for q in range(n):
                RY(circuit, q, float(layer[q, 0]*x[q] + layer[q, 1]))
                RZ(circuit, q, float(layer[q, 2]*x[q] + layer[q, 3]))
            for q in range(n if n > 2 else n - 1):
                CNOT(circuit, q, (q + 1) % n)
        return circuit

    def _states(self, X, theta):
        """all the samples at once (same circuit as feature_map)"""
        w, n = theta.reshape(self.n_layers, self.n_features, 4), self.n_features
        psi = np.zeros((len(X), 2**n), dtype=complex)
        psi[:, 0] = 1
        index = np.arange(2**n)
        for layer in w:
            for q in range(n):
                a, b = (layer[q, 0]*X[:, q] + layer[q, 1])/2, (layer[q, 2]*X[:, q] + layer[q, 3])/2
                v = psi.reshape(len(X), 2**q, 2, -1)
                c, s = np.cos(a)[:, None, None], np.sin(a)[:, None, None]
                zero, one = c*v[:, :, 0] - s*v[:, :, 1], s*v[:, :, 0] + c*v[:, :, 1]
                phase = np.exp(1j*b)[:, None, None]
                psi = np.stack([zero*phase.conj(), one*phase], axis=2).reshape(len(X), -1)
            for q in range(n if n > 2 else n - 1):
                control = (index >> (n - 1 - q)) & 1
                psi = psi[:, index ^ (control << (n - 1 - (q + 1) % n))]
        return psi

    def kernel(self, X1, X2=None, theta=None):
        theta = self.theta_ if theta is None else theta
        S1 = self._states(np.asarray(X1, dtype=float), theta)
        S2 = S1 if X2 is None else self._states(np.asarray(X2, dtype=float), theta)
        return np.abs(S1.conj() @ S2.T)**2

    def alignment(self, X, y, theta=None):
        """alignment of the centered kernel with the centered labels (two classes)"""
        y = np.where(np.asarray(y) == np.unique(y)[-1], 1.0, -1.0)
        return kernel_target_alignment(center_kernel(self.kernel(X, theta=theta)), y - y.mean())

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features:
            raise ValueError(f"expected {self.n_features} features")
        self.theta_, history = adam(lambda t: -self.alignment(X, y, t), self.theta_, finite_difference_gradient,
                                    lr=self.lr, iterations=self.iterations)
        self.history_ = [-h for h in history]
        return self
