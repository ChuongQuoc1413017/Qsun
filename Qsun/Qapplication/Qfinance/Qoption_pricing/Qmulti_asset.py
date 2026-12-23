# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

European options on d correlated assets (Black-Scholes model), one register of n qubits per risk factor
    ln S_T = ln S0 + (r - sigma^2/2) T + sqrt(T) L z,   L L^T = covariance (principal components, the largest first)
    z is on the Gauss-Hermite nodes of d independent normal variables: 2^(n d) scenarios in superposition
    kinds: 'basket' (weighted sum), 'geometric_basket' (closed form known), 'best_of', 'worst_of',
           'exchange' (S1 - S2, Margrabe formula, strike 0)
    the number of qubits grows linearly with d, a grid grows exponentially; Monte Carlo has no such problem either, so the
    possible advantage is the 1/M error of amplitude estimation, not the dimension

References: N. Stamatopoulos et al., Quantum 4, 291 (2020); N. Guseynov et al., arXiv:2605.26610 (2026) (the same problem as a
            partial differential equation); W. Margrabe, J. Finance 33, 177 (1978)
"""
import numpy as np
from statistics import NormalDist
from Qsun.Qapplication.Qfinance.Qdistributions import check_positive
from Qsun.Qapplication.Qfinance.Qestimation import cap_values, classical_expectation, quantum_expectation
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qeuropean import black_scholes
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qpath_dependent import gauss_hermite

KINDS = ('basket', 'geometric_basket', 'best_of', 'worst_of', 'exchange')

class MultiAssetOption:
    def __init__(self, S0, K, r, sigma, T, correlation=0.0, kind='basket', option='call', weights=None, n_qubits=3):
        """S0, sigma: one value per asset; correlation: number (same for all pairs) or matrix; weights: default 1/d;
        option: 'call' or 'put'"""
        self.S0, self.sigma = np.asarray(S0, dtype=float), np.asarray(sigma, dtype=float)
        check_positive(S0=S0, sigma=sigma, T=T)
        d = len(self.S0)
        C = np.asarray(correlation, dtype=float)
        C = C if C.ndim == 2 else np.full((d, d), float(C)) + (1 - float(C))*np.eye(d)
        if len(self.sigma) != d or C.shape != (d, d) or not np.allclose(C, C.T) or not np.allclose(np.diag(C), 1):
            raise ValueError("S0, sigma and correlation must have matching sizes, with ones on the diagonal")
        if kind not in KINDS or option not in ('call', 'put'):
            raise ValueError(f"kind must be one of {KINDS}, option 'call' or 'put'")
        if kind == 'exchange' and d != 2:
            raise ValueError("an exchange option needs two assets")
        if d*n_qubits > 18:
            raise ValueError("at most 18 qubits for the scenarios (assets * n_qubits)")
        self.K, self.r, self.T, self.kind, self.option = K, r, T, kind, option
        self.weights = np.full(d, 1/d) if weights is None else np.asarray(weights, dtype=float)
        self.covariance = C*np.outer(self.sigma, self.sigma)
        w, V = np.linalg.eigh(self.covariance)
        if w[0] < -1e-10:
            raise ValueError("the correlation matrix must be positive semidefinite")
        L = (V*np.sqrt(np.maximum(w, 0)))[:, ::-1]
        z, p = gauss_hermite(n_qubits)
        index = np.indices((2**n_qubits,)*d).reshape(d, -1)
        self.probabilities = np.prod(p[index], axis=0)
        logs = np.log(self.S0)[:, None] + ((r - self.sigma**2/2)*T)[:, None] + np.sqrt(T)*L @ z[index]
        self.prices = np.exp(logs)                           # (assets, scenarios)
        self.payoffs = self._payoff(self.prices)
        self.discount, self.qubits = float(np.exp(-r*T)), d*n_qubits + 1

    def _payoff(self, S):
        value = {'basket': lambda: self.weights @ S, 'geometric_basket': lambda: np.exp(self.weights @ np.log(S)),
                 'best_of': lambda: S.max(axis=0), 'worst_of': lambda: S.min(axis=0),
                 'exchange': lambda: S[0] - S[1]}[self.kind]()
        strike = 0.0 if self.kind == 'exchange' else self.K
        return np.maximum(value - strike if self.option == 'call' else strike - value, 0.0)

    def exact_price(self):
        """price on the discrete distribution"""
        return self.discount*float(self.probabilities @ self.payoffs)

    def closed_form(self):
        """price of the continuous model, for 'geometric_basket' and 'exchange'"""
        if self.kind == 'geometric_basket':                  # log-normal: Black-Scholes with a changed forward
            w = self.weights
            variance = float(w @ self.covariance @ w)
            mean = float(w @ (np.log(self.S0) + (self.r - self.sigma**2/2)*self.T))
            S = np.exp(mean + variance*self.T/2 - self.r*self.T)
            return black_scholes(float(S), self.K, self.r, float(np.sqrt(variance)), self.T, self.option)
        if self.kind == 'exchange':
            c = self.covariance
            s = float(np.sqrt((c[0, 0] + c[1, 1] - 2*c[0, 1])*self.T))
            a, b = self.S0 if self.option == 'call' else self.S0[::-1]
            if s < 1e-12:                                    # the ratio of the prices is constant
                return float(max(a - b, 0.0))
            d1 = np.log(a/b)/s + s/2
            N = NormalDist().cdf
            return float(a*N(d1) - b*N(d1 - s))
        raise ValueError("there is no closed form for this option")

    def quantum_price(self, method='iae', cap_tolerance=1e-3, **estimation):
        """price by amplitude estimation; the payoffs are capped where that changes the price by less than cap_tolerance
        (relative), `cap_error` is this bias"""
        capped, bias = cap_values(self.probabilities, self.payoffs, cap_tolerance)
        r = quantum_expectation(self.probabilities, capped, method=method, **estimation)
        return {'price': self.discount*r['estimate'], 'exact_discrete': self.exact_price(),
                'error_bound': self.discount*r['error_bound'], 'oracle_calls': r['oracle_calls'], 'qubits': self.qubits,
                'cap_error': self.discount*bias}

    def classical_price(self, n_samples, seed=None, continuous=True):
        """Monte Carlo on the continuous distribution (continuous=False: on the same grid)"""
        if not continuous:
            r = classical_expectation(self.probabilities, self.payoffs, n_samples, seed)
            return {'price': self.discount*r['estimate'], 'stderr': self.discount*r['stderr'], 'samples': n_samples}
        rng = np.random.default_rng(seed)
        w, V = np.linalg.eigh(self.covariance*self.T)
        x = (V*np.sqrt(np.maximum(w, 0))) @ rng.normal(size=(len(self.S0), n_samples))
        S = np.exp(np.log(self.S0)[:, None] + ((self.r - self.sigma**2/2)*self.T)[:, None] + x)
        y = self.discount*self._payoff(S)
        return {'price': float(y.mean()), 'stderr': float(y.std(ddof=1)/np.sqrt(n_samples)), 'samples': n_samples}
