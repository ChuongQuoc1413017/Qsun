# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Portfolio weights with the smallest Conditional Value at Risk, with a quantum subgradient
    scenarios R (M x d returns) with probabilities p, weights w >= 0 with sum 1, loss L = -R w
        CVaR_a(w) = min_z  z + E[(L - z)^+]/(1 - a)                                       (Rockafellar and Uryasev)
        subgradient: g_j = E[-R_j 1(L >= z)]/P(L >= z) at z = VaR_a(w)
    quantum oracle: a superposition of the scenarios, a comparator that flags L >= z, and a rotation by the payload -R_j
    on the flagged states; amplitude estimation of every component costs O(d/epsilon) queries, against O(d/epsilon^2)
    samples; VaR comes from a bisection with amplitude estimation (RiskAnalysis.var_quantum)
    the weights follow a projected subgradient descent on the simplex with steps eta/sqrt(t)
    with a finite number of scenarios P(L >= z) can exceed 1 - a, so g is a subgradient of the average of the losses
    L >= VaR: the difference vanishes when no scenario has a large probability

References: V. Skarlatos and N. Konofaos, arXiv:2510.04736 (2025);
            R. T. Rockafellar and S. Uryasev, J. Risk 2, 21 (2000); S. Woerner and D. J. Egger, npj Quantum Inf. 5, 15 (2019)
"""
import numpy as np
from Qsun.Qapplication.Qfinance.Qestimation import quantum_expectation
from Qsun.Qapplication.Qfinance.Qrisk.Qvar import RiskAnalysis, check_confidence

def project_simplex(w):
    """closest point of {w >= 0, sum w = 1}"""
    u = np.sort(w)[::-1]
    c = (np.cumsum(u) - 1)/np.arange(1, len(w) + 1)
    k = np.flatnonzero(u - c > 0)[-1]
    return np.maximum(w - c[k], 0.0)

def discrete_cvar(losses, probabilities, alpha=0.95):
    """min_z z + E[(L - z)^+]/(1 - alpha) of a discrete distribution (coherent also when VaR has a probability mass)"""
    check_confidence(alpha, 1 - 1e-12)
    order = np.argsort(losses)[::-1]
    p = np.asarray(probabilities, dtype=float)[order]/np.sum(probabilities)
    before = np.cumsum(p) - p
    return float(np.clip(1 - alpha - before, 0, p) @ np.asarray(losses, dtype=float)[order]/(1 - alpha))

class CVaROptimizer:
    def __init__(self, returns, probabilities=None, alpha=0.9):
        """returns: scenarios (rows) x assets (columns), a power of two of scenarios; alpha: confidence level"""
        self.returns = np.asarray(returns, dtype=float)
        M = len(self.returns)
        if self.returns.ndim != 2 or M & (M - 1) or M < 2:
            raise ValueError("returns must have 2^n scenarios (rows)")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.probabilities = np.full(M, 1/M) if probabilities is None else np.asarray(probabilities, dtype=float)
        self.probabilities = self.probabilities/self.probabilities.sum()
        self.alpha = alpha

    def cvar(self, weights):
        return discrete_cvar(-self.returns @ np.asarray(weights, dtype=float), self.probabilities, self.alpha)

    def subgradient(self, weights, method='exact', n_count=7):
        """(subgradient, oracle calls); method 'exact' or 'quantum' (amplitude estimation, n_count counting qubits)"""
        risk = RiskAnalysis(-self.returns @ np.asarray(weights, dtype=float), self.probabilities)
        if method == 'exact':
            tail = risk.values >= risk.var(self.alpha) - 1e-15
            p = self.probabilities*tail
            return -(p @ self.returns)/p.sum(), 0
        if method != 'quantum':
            raise ValueError("method must be 'exact' or 'quantum'")
        r = risk.var_quantum(self.alpha, n_count)
        tail = (risk.values >= r['var'] - 1e-15).astype(float)
        mass = quantum_expectation(self.probabilities, tail, n_count)
        calls = r['oracle_calls'] + mass['oracle_calls']
        g = np.empty(self.returns.shape[1])
        for j in range(len(g)):
            e = quantum_expectation(self.probabilities, -self.returns[:, j]*tail, n_count)
            g[j] = e['estimate']/max(mass['estimate'], 1/2**n_count)
            calls += e['oracle_calls']
        return g, calls

    def sampled_subgradient(self, weights, n_samples, seed=None):
        """Monte Carlo estimate of the subgradient (classical baseline)"""
        rng = np.random.default_rng(seed)
        R = self.returns[rng.choice(len(self.returns), n_samples, p=self.probabilities)]
        losses = -R @ np.asarray(weights, dtype=float)
        k = max(1, int(np.ceil((1 - self.alpha)*n_samples)))
        return -R[np.argsort(losses)[-k:]].mean(axis=0)

    def minimize(self, method='exact', iterations=60, step=None, n_count=7, weights=None):
        """projected subgradient descent; return dict: weights and cvar of the best iterate, history, oracle_calls"""
        d = self.returns.shape[1]
        w = np.full(d, 1/d) if weights is None else project_simplex(np.asarray(weights, dtype=float))
        best, history, calls = (self.cvar(w), w), [self.cvar(w)], 0
        for t in range(1, iterations + 1):
            g, c = self.subgradient(w, method, n_count)
            calls += c
            eta = 0.5/max(np.linalg.norm(g - g.mean()), 1e-12) if step is None else step
            w = project_simplex(w - eta/np.sqrt(t)*(g - g.mean()))
            history.append(self.cvar(w))
            if history[-1] < best[0]:
                best = (history[-1], w)
        return {'weights': best[1], 'cvar': best[0], 'history': history, 'oracle_calls': calls}
