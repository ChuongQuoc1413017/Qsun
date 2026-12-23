# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Path-dependent and early-exercise options on a superposition of price paths
    S_{t+1} = S_t exp((r - sigma^2/2) dt + sigma sqrt(dt) z_t),  z_t ~ N(0, 1): one register of n qubits per date
    z takes the 2^n Gauss-Hermite nodes (weights = probabilities), exact for the moments up to order 2^(n+1) - 1; a
    payoff with a kink or a barrier converges more slowly than a smooth one
    the state sum_paths sqrt(p(path)) |z_1>|z_2>...|z_m> holds (2^n)^m paths on n m qubits
    PathOption     : price = exp(-rT) E[payoff(path)] with amplitude estimation
                     'asian' (mean price), 'geometric_asian' (closed form known), 'lookback' (largest price), 'up_and_out'
    BermudanOption : exercise allowed at every date; quantum least squares Monte Carlo: backwards in time, the continuation
                     value is fitted on a polynomial basis e_k(S_t); the vector b_k = E[e_k(S_t) Y] (Y = discounted future
                     cash flow) is estimated by amplitude estimation, the matrix E[e_k e_l] is known from the distribution

References: N. Stamatopoulos et al., Quantum 4, 291 (2020) (path-dependent options);
            J. F. Doriguello, A. Luongo, J. Bao, P. Rebentrost, M. Santha, TQC 2022, LIPIcs 232, 2 (2022) (quantum LSM);
            F. A. Longstaff and E. S. Schwartz, Rev. Financ. Stud. 14, 113 (2001);
            D. Herman et al., arXiv:2602.03725 (2026) (other price models)
"""
import numpy as np
from statistics import NormalDist
from Qsun.Qapplication.Qfinance.Qdistributions import check_positive
from Qsun.Qapplication.Qfinance.Qestimation import classical_expectation, quantum_expectation

def gauss_hermite(n_qubits):
    """(nodes, probabilities) of the 2^n-point Gauss-Hermite discretization of a standard normal variable
    Updated on Wednesday Dec 23, 2026: eigenvalues of the Jacobi matrix for 9 qubits or more (the polynomials overflowed: NaN)"""
    if n_qubits > 8:
        nodes, V = np.linalg.eigh(np.diag(np.sqrt(np.arange(1.0, 2**n_qubits)), 1) + np.diag(np.sqrt(np.arange(1.0, 2**n_qubits)), -1))
        return nodes, V[0]**2
    nodes, weights = np.polynomial.hermite_e.hermegauss(2**n_qubits)
    return nodes, weights/weights.sum()

def price_paths(S0, r, sigma, T, n_steps, n_qubits):
    """(paths, probabilities): prices at the n_steps dates (rows = the 2^(n_steps n_qubits) paths, first date first)"""
    check_positive(S0=S0, sigma=sigma, T=T)
    if n_steps*n_qubits > 16:
        raise ValueError("at most 16 qubits for the paths (n_steps * n_qubits)")
    z, w = gauss_hermite(n_qubits)
    index = np.indices((2**n_qubits,)*n_steps).reshape(n_steps, -1).T
    dt = T/n_steps
    steps = (r - sigma**2/2)*dt + sigma*np.sqrt(dt)*z[index]
    return S0*np.exp(np.cumsum(steps, axis=1)), np.prod(w[index], axis=1)

class PathOption:
    def __init__(self, S0, K, r, sigma, T, kind='asian', option='call', barrier=None, n_steps=4, n_qubits=2):
        """kind: 'asian', 'geometric_asian', 'lookback' or 'up_and_out' (needs barrier); option: 'call' or 'put'
        a call pays max(A - K, 0) with A = mean, geometric mean, largest (put: smallest) or final price"""
        if kind not in ('asian', 'geometric_asian', 'lookback', 'up_and_out'):
            raise ValueError("kind must be 'asian', 'geometric_asian', 'lookback' or 'up_and_out'")
        if option not in ('call', 'put'):
            raise ValueError("option must be 'call' or 'put'")
        if kind == 'up_and_out' and barrier is None:
            raise ValueError("an up-and-out option needs a barrier")
        self.S0, self.K, self.r, self.sigma, self.T = S0, K, r, sigma, T
        self.kind, self.option, self.barrier = kind, option, barrier
        self.n_steps, self.n_qubits = n_steps, n_qubits
        self.paths, self.probabilities = price_paths(S0, r, sigma, T, n_steps, n_qubits)
        self.payoffs = self._payoff(self.paths)
        self.discount = float(np.exp(-r*T))

    def _payoff(self, paths):
        sign = 1 if self.option == 'call' else -1
        if self.kind == 'asian':
            value = paths.mean(axis=1)
        elif self.kind == 'geometric_asian':
            value = np.exp(np.log(paths).mean(axis=1))
        elif self.kind == 'lookback':
            value = paths.max(axis=1) if sign > 0 else paths.min(axis=1)
        else:
            value = paths[:, -1]
        out = np.maximum(sign*(value - self.K), 0.0)
        return np.where(paths.max(axis=1) < self.barrier, out, 0.0) if self.kind == 'up_and_out' else out

    def exact_price(self):
        """price on the discretized paths (the value the quantum algorithm estimates)"""
        return self.discount*float(self.probabilities @ self.payoffs)

    def closed_form(self):
        """exact price of a geometric Asian option with the same dates"""
        if self.kind != 'geometric_asian':
            raise ValueError("a closed form is known only for the geometric Asian option")
        m, dt = self.n_steps, self.T/self.n_steps
        mean = np.log(self.S0) + (self.r - self.sigma**2/2)*dt*(m + 1)/2
        var = self.sigma**2*dt*(m + 1)*(2*m + 1)/(6*m)
        d = (mean - np.log(self.K))/np.sqrt(var)
        N, sign = NormalDist().cdf, 1 if self.option == 'call' else -1
        forward = np.exp(mean + var/2)
        return float(self.discount*sign*(forward*N(sign*(d + np.sqrt(var))) - self.K*N(sign*d)))

    def quantum_price(self, method='iae', **estimation):
        """amplitude estimation; estimation: epsilon, alpha, shots, seed ('iae') or n_count ('qpe')"""
        r = quantum_expectation(self.probabilities, self.payoffs, method=method, **estimation)
        out = {'price': self.discount*r['estimate'], 'exact_discrete': self.exact_price(),
               'error_bound': self.discount*r['error_bound'], 'oracle_calls': r['oracle_calls'],
               'qubits': self.n_steps*self.n_qubits + 1 + (estimation.get('n_count', 7) if method == 'qpe' else 0)}
        if method == 'iae':
            out['confidence_interval'] = tuple(self.discount*v for v in r['confidence_interval'])
        return out

    def classical_price(self, n_samples, seed=None, continuous=True):
        """Monte Carlo: continuous normal increments (True), or samples of the discretized paths"""
        if not continuous:
            r = classical_expectation(self.probabilities, self.payoffs, n_samples, seed)
            return {'price': self.discount*r['estimate'], 'stderr': self.discount*r['stderr'], 'samples': n_samples}
        z = np.random.default_rng(seed).normal(size=(n_samples, self.n_steps))
        dt = self.T/self.n_steps
        paths = self.S0*np.exp(np.cumsum((self.r - self.sigma**2/2)*dt + self.sigma*np.sqrt(dt)*z, axis=1))
        g = self._payoff(paths)
        return {'price': self.discount*float(g.mean()), 'stderr': self.discount*float(g.std(ddof=1)/np.sqrt(n_samples)),
                'samples': n_samples}

class BermudanOption:
    def __init__(self, S0, K, r, sigma, T, option='put', n_steps=4, n_qubits=2, basis_degree=2):
        """exercise at the dates T/n_steps, 2T/n_steps, ..., T (and immediately); basis_degree: polynomial regression"""
        if option not in ('call', 'put'):
            raise ValueError("option must be 'call' or 'put'")
        self.S0, self.K, self.r, self.sigma, self.T, self.option = S0, K, r, sigma, T, option
        self.n_steps, self.n_qubits, self.basis_degree = n_steps, n_qubits, basis_degree
        self.paths, self.probabilities = price_paths(S0, r, sigma, T, n_steps, n_qubits)
        self.step_discount = float(np.exp(-r*T/n_steps))

    def _exercise(self, prices):
        return np.maximum(prices - self.K, 0.0) if self.option == 'call' else np.maximum(self.K - prices, 0.0)

    def exact_price(self):
        """dynamic programming on the discretized process: exact continuation values, no regression"""
        width = 2**self.n_qubits
        value = self._exercise(self.paths[:, -1])
        p = gauss_hermite(self.n_qubits)[1]
        for t in range(self.n_steps - 1, 0, -1):
            continuation = self.step_discount*(value.reshape(-1, width) @ p)
            now = self.paths[:, t - 1].reshape(width**t, -1)[:, 0]
            value = np.maximum(self._exercise(now), continuation)
        return float(max(self._exercise(np.array([self.S0]))[0], self.step_discount*(value @ p)))

    def binomial_price(self, tree_steps=1000):
        """Cox-Ross-Rubinstein tree with exercise at the same dates (continuous prices; reference)"""
        # Updated on Wednesday Dec 23, 2026: with sigma < r sqrt(dt) the probability q of the tree is above 1
        tree_steps = max(tree_steps, int(np.ceil(1.1*self.T*(self.r/self.sigma)**2)))
        if tree_steps > 20000:
            raise ValueError("the volatility is too small for the tree")
        tree_steps = int(np.ceil(tree_steps/self.n_steps))*self.n_steps
        dt = self.T/tree_steps
        u = np.exp(self.sigma*np.sqrt(dt))
        q = (np.exp(self.r*dt) - 1/u)/(u - 1/u)
        prices = lambda k: self.S0*u**(2.0*np.arange(k + 1) - k)
        value = self._exercise(prices(tree_steps))
        for k in range(tree_steps - 1, -1, -1):
            value = np.exp(-self.r*dt)*(q*value[1:] + (1 - q)*value[:-1])
            if k % (tree_steps//self.n_steps) == 0:
                value = np.maximum(value, self._exercise(prices(k)))
        return float(value[0])

    def _least_squares(self, expectation):
        """LSM with a given estimator expectation(values) of E[values] over the paths: (price, exercise dates of the paths)"""
        cash = self._exercise(self.paths[:, -1])
        stop = np.full(len(cash), self.n_steps)
        for t in range(self.n_steps - 1, 0, -1):
            cash = cash*self.step_discount
            now = self._exercise(self.paths[:, t - 1])
            inside = now > 0                                         # Longstaff-Schwartz: regression in the money
            if not inside.any():
                continue
            basis = np.where(inside[:, None], (self.paths[:, [t - 1]]/self.K - 1)**np.arange(self.basis_degree + 1), 0.0)
            gram = basis.T @ (self.probabilities[:, None]*basis)
            b = np.array([expectation(e*cash) for e in basis.T])
            fit = basis @ (np.linalg.pinv(gram, rcond=1e-8, hermitian=True) @ b)
            exercise = inside & (now >= fit)
            cash = np.where(exercise, now, cash)
            stop[exercise] = t
        return max(float(self._exercise(np.array([self.S0]))[0]), self.step_discount*expectation(cash)), stop

    def classical_price(self):
        """LSM with exact expectation values over the discretized paths"""
        return self._least_squares(lambda g: float(self.probabilities @ g))[0]

    def quantum_price(self, method='iae', **estimation):
        """LSM with every expectation value from amplitude estimation (options as in quantum_expectation)"""
        calls = []
        seed = estimation.pop('seed', None)
        rng = np.random.default_rng(seed)
        def expectation(g):
            options = dict(estimation, seed=int(rng.integers(2**31))) if method == 'iae' else estimation
            r = quantum_expectation(self.probabilities, g, method=method, **options)
            calls.append(r['oracle_calls'])
            return r['estimate']
        price, stop = self._least_squares(expectation)
        return {'price': price, 'exact_discrete': self.exact_price(), 'lsm': self.classical_price(),
                'oracle_calls': int(sum(calls)), 'estimations': len(calls),
                'early_exercise_probability': float(self.probabilities[stop < self.n_steps].sum()),
                'qubits': self.n_steps*self.n_qubits + 1 + (estimation.get('n_count', 7) if method == 'qpe' else 0)}
