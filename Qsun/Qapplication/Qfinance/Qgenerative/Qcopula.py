# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Quantum copula: the dependence between assets, learned by a quantum circuit Born machine
    Sklar's theorem: F(x_1, ..., x_d) = C(F_1(x_1), ..., F_d(x_d)); the copula C is a distribution on [0, 1]^d with uniform
    marginals and holds all the dependence (tail dependence included), the marginals F_i are treated separately
    circuit (d registers of m qubits): Bell pairs (GHZ states for d > 2) between the k-th qubits of the registers, then a
    parameterized unitary U_i on every register. The reduced state of a register is I/2^m before and after U_i, so every
    marginal is exactly uniform for all the parameters: the model is always a copula
    U_i: layers of RZ and RX on every qubit and RXX on every pair of qubits
    training: minimize KL(data || model) of the 2^m x ... x 2^m histogram with parameter-shift gradients and Adam

References: E. Y. Zhu et al., Phys. Rev. Research 4, 043092 (2022); D. Zhu et al., arXiv:2206.11937 (2022) (risk aggregation)
"""
import numpy as np
from statistics import NormalDist
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, H, RX, RZ, Unitary
from Qsun.Qapplication.Qoptimization.Qoptimizers import adam

def rank_transform(data):
    """pseudo-observations u = (rank - 1/2)/T in (0, 1), column by column; equal values get their mean rank
    Updated on Wednesday Dec 23, 2026: they were ranked by row, which created a dependence between the columns"""
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        return rank_transform(data[:, None])[:, 0]
    out = np.empty_like(data)
    for j in range(data.shape[1]):
        _, inverse, counts = np.unique(data[:, j], return_inverse=True, return_counts=True)
        out[:, j] = (np.cumsum(counts) - counts/2)[np.ravel(inverse)]/len(data)
    return out

def copula_histogram(u, n_qubits):
    """probabilities of the 2^n_qubits cells per variable (first variable = most significant)"""
    u = np.asarray(u, dtype=float)
    M, d = 2**n_qubits, u.shape[1]
    cells = np.clip((u*M).astype(int), 0, M - 1)
    index = cells @ M**np.arange(d - 1, -1, -1)
    return np.bincount(index, minlength=M**d)/len(u)

def gaussian_copula(correlation, n_samples, seed=None):
    """samples in [0, 1]^d of the Gaussian copula with a given correlation matrix (classical reference)"""
    correlation = np.asarray(correlation, dtype=float)
    z = np.random.default_rng(seed).multivariate_normal(np.zeros(len(correlation)), correlation, n_samples)
    return np.vectorize(NormalDist().cdf)(z/np.sqrt(np.diag(correlation)))

class QuantumCopula:
    def __init__(self, n_variables=2, n_qubits=3, n_layers=2, iterations=150, lr=0.1, seed=0):
        """n_qubits: per variable (2^n_qubits cells); n_layers: layers of every U_i"""
        if n_variables < 2 or n_variables*n_qubits > 14:
            raise ValueError("at least 2 variables and at most 14 qubits (n_variables * n_qubits)")
        self.n_variables, self.n_qubits, self.n_layers = n_variables, n_qubits, n_layers
        self.iterations, self.lr, self.seed = iterations, lr, seed
        self.n_params = n_variables*n_layers*(2*n_qubits + n_qubits*(n_qubits - 1)//2)
        self.theta_, self.history_, self.data_ = None, None, None

    def circuit(self, theta):
        d, m = self.n_variables, self.n_qubits
        circuit = Qubit(d*m)
        for k in range(m):
            H(circuit, k)
            for i in range(1, d):
                CNOT(circuit, k, i*m + k)
        angles = iter(np.asarray(theta, dtype=float))
        for i in range(d):
            qubits = range(i*m, (i + 1)*m)
            for _ in range(self.n_layers):
                for q in qubits:
                    RZ(circuit, q, next(angles))
                    RX(circuit, q, next(angles))
                for a in qubits:
                    for b in range(a + 1, qubits.stop):
                        t = next(angles)/2
                        RXX = np.cos(t)*np.eye(4) - 1j*np.sin(t)*np.eye(4)[::-1]
                        Unitary(circuit, [a, b], RXX)
        return circuit

    def probabilities(self, theta=None):
        """probabilities of the cells, shape (2^m,)*d"""
        p = self.circuit(self.theta_ if theta is None else theta).probabilities()
        return np.asarray(p).reshape((2**self.n_qubits,)*self.n_variables)

    @staticmethod
    def divergence(p, q, floor=1e-6):
        """KL(p || q) with q clipped at `floor`"""
        p, q = np.asarray(p).reshape(-1), np.maximum(np.asarray(q).reshape(-1), floor)
        keep = p > 0
        return float(np.sum(p[keep]*np.log(p[keep]/q[keep])))

    def fit(self, data):
        """data: observations (rows) x assets (columns), any marginals"""
        self.data_ = np.asarray(data, dtype=float)
        if self.data_.ndim != 2 or self.data_.shape[1] != self.n_variables:
            raise ValueError("data must have one column per variable")
        target = copula_histogram(rank_transform(self.data_), self.n_qubits)
        model = lambda theta: self.probabilities(theta).reshape(-1)
        cost = lambda theta: self.divergence(target, model(theta))
        def gradient(cost_, theta):
            weight = target/np.maximum(model(theta), 1e-6)
            g = np.empty(len(theta))
            for k in range(len(theta)):            # every gate is exp(-i theta P/2): exact shift rule for probabilities
                shift = np.zeros(len(theta))
                shift[k] = np.pi/2
                g[k] = -weight @ (model(theta + shift) - model(theta - shift))/2
            return g
        theta0 = np.random.default_rng(self.seed).uniform(-0.3, 0.3, self.n_params)
        self.theta_, self.history_ = adam(cost, theta0, gradient, lr=self.lr, iterations=self.iterations)
        self.target_ = target
        return self

    def sample_copula(self, n_samples, seed=None):
        """samples in [0, 1]^d (measured cell + uniform position in the cell)"""
        rng = np.random.default_rng(seed)
        p = self.probabilities().reshape(-1)
        M = 2**self.n_qubits
        cells = np.stack(np.unravel_index(rng.choice(len(p), n_samples, p=p/p.sum()), (M,)*self.n_variables), axis=1)
        return (cells + rng.random(cells.shape))/M

    def sample(self, n_samples, seed=None):
        """synthetic observations: copula samples mapped by the empirical quantiles of the training data"""
        u = self.sample_copula(n_samples, seed)
        return np.stack([np.quantile(self.data_[:, i], u[:, i]) for i in range(self.n_variables)], axis=1)
