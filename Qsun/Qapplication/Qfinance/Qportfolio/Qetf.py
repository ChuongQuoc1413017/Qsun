# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

ETF construction with inequality constraints: sampling-based CVaR-VQA and local search
    choose the bonds x in {0,1}^n (bond i in the fixed quantity c_i) that match the targets of an index:
        minimize  sum_j (tau_j - sum_i W_ji x_i)^2     subject to  A x <= b
    unconstrained form without slack qubits:  f(x) = sum_j (tau_j - (W x)_j)^2 + sum_m max(0, s_m (A x - b)_m)
    f is not quadratic, but it is only evaluated classically on bitstrings, so one qubit per bond is enough
    1. sample bitstrings from a parameterized circuit, 2. score = mean of the best fraction of the costs (CVaR),
    3. update the angles (SPSA), 4. improve the best samples with a classical local search (one flip, or one exchange)
    the fair comparison is the same local search started from as many uniform random bitstrings

Reference: G. Agliardi et al., arXiv:2508.13557 (2025) (IBM and Vanguard, 109 qubits);
           P. Kl. Barkoutsos et al., Quantum 4, 256 (2020) (CVaR)
"""
import numpy as np
from Qsun.Qwave import basis_bits
from Qsun.Qapplication.Qoptimization.Qoptimizers import spsa
from Qsun.Qapplication.Qoptimization.Qvqe import ansatz_num_params, hardware_efficient_ansatz

def random_etf(n_bonds, n_metrics=4, budget=0.5, seed=None):
    """synthetic problem (W, targets, A, b): the targets are the metrics of a hidden random portfolio of about half of the
    bonds plus noise, and the constraint is the cost of the portfolio"""
    rng = np.random.default_rng(seed)
    W = rng.uniform(0.2, 1.0, (n_metrics, n_bonds))
    hidden = rng.permutation(n_bonds) < n_bonds//2
    targets = W @ hidden*(1 + rng.normal(scale=0.03, size=n_metrics))
    prices = rng.uniform(0.5, 1.5, n_bonds)
    return W, targets, prices[None], np.array([budget*prices.sum()])

class ETFOptimizer:
    def __init__(self, W, targets, A=None, b=None, penalty=None):
        """W: metrics x bonds, targets: one per metric, A x <= b: linear constraints, penalty: s (one number or one per
        constraint; default: larger than any change of the tracking error, relative to the smallest coefficient)"""
        self.W, self.targets = np.atleast_2d(np.asarray(W, dtype=float)), np.atleast_1d(np.asarray(targets, dtype=float))
        self.n = self.W.shape[1]
        self.A = np.zeros((0, self.n)) if A is None else np.atleast_2d(np.asarray(A, dtype=float))
        self.b = np.zeros(0) if b is None else np.atleast_1d(np.asarray(b, dtype=float))
        if len(self.targets) != len(self.W) or self.A.shape != (len(self.b), self.n):
            raise ValueError("the shapes of W, targets, A and b do not match")
        self._hard = penalty is None                         # default penalty: a feasible selection is wanted
        if penalty is None:
            # Updated on Wednesday Dec 23, 2026: larger for constraints with small coefficients, and at least the largest
            # possible tracking error (with small targets, breaking the constraint was cheaper)
            low, high = np.minimum(self.W, 0).sum(axis=1), np.maximum(self.W, 0).sum(axis=1)
            largest = float(np.sum(np.maximum(np.abs(self.targets - low), np.abs(self.targets - high))**2))
            error = max(float(self.targets @ self.targets), largest/10)
            size = np.abs(self.A).max(axis=1) if self.A.size else np.ones(len(self.b))
            penalty = 10*error/np.where(size > 0, np.minimum(size, 1.0), 1.0)
        self._step = 0.0                                     # cost of an infeasible selection, whatever the violation
        self.penalty = np.broadcast_to(np.asarray(penalty, dtype=float), self.b.shape)

    def tracking_error(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return np.sum((self.targets - x @ self.W.T)**2, axis=1)

    def feasible(self, x):
        return np.all(np.atleast_2d(np.asarray(x, dtype=float)) @ self.A.T <= self.b + 1e-12, axis=1)

    def cost(self, x):
        """f(x) of one bitstring or of the rows of an array"""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return self.tracking_error(x) + np.maximum(0.0, (x @ self.A.T - self.b)*self.penalty).sum(axis=1) + \
            (self._step*~self.feasible(x) if self._step else 0.0)

    def _report(self, x, extra):
        x = np.asarray(x, dtype=int)
        out = {'selection': ''.join(map(str, x)), 'cost': float(self.cost(x)[0]),
               'tracking_error': float(self.tracking_error(x)[0]), 'feasible': bool(self.feasible(x)[0])}
        out.update(extra)
        return out

    def solve_exact(self):
        """enumeration of the 2^n selections (n <= 20); with the default penalty, the best feasible one if there is any"""
        if self.n > 20:
            raise ValueError("enumeration is limited to 20 bonds")
        bits = basis_bits(self.n)
        blocks = [bits[i:i + 2**16] for i in range(0, len(bits), 2**16)]
        cost = np.concatenate([self.cost(b) for b in blocks])
        if self._hard:                                       # a tiny violation can cost less than any fixed penalty
            allowed = np.concatenate([self.feasible(b) for b in blocks])
            cost = np.where(allowed, cost, np.inf) if allowed.any() else cost
        return self._report(bits[np.argmin(cost)], {'method': 'exact'})

    def local_search(self, x):
        """best single flip or exchange of two bonds until nothing improves; return (x, cost, evaluations)"""
        x = np.array(x, dtype=int)
        value, evaluations = float(self.cost(x)[0]), 1
        while True:
            ones, zeros = np.flatnonzero(x == 1), np.flatnonzero(x == 0)
            moves = np.repeat(x[None], self.n + len(ones)*len(zeros), axis=0)
            moves[np.arange(self.n), np.arange(self.n)] ^= 1
            i, j = (a.reshape(-1) for a in np.meshgrid(ones, zeros, indexing='ij'))
            rows = self.n + np.arange(len(i))
            moves[rows, i], moves[rows, j] = 0, 1
            costs = self.cost(moves)
            evaluations += len(moves)
            k = int(np.argmin(costs))
            if costs[k] >= value - 1e-12:
                return x, value, evaluations
            x, value = moves[k], float(costs[k])

    def _polish(self, starts):
        results = [self.local_search(x) for x in starts]
        best = min(results, key=lambda r: r[1])
        if self._hard and not self.feasible(best[0])[0]:     # a tiny violation was cheaper: search again without it
            self._step = 1.0 + float(np.max(self.penalty)) + abs(best[1])
            again = [self.local_search(x) for x in starts]
            self._step = 0.0
            better = min(again, key=lambda r: r[1])
            if self.feasible(better[0])[0]:
                results, best = again, better
        return best[0], {'starts': len(starts), 'evaluations': int(sum(r[2] for r in results)),
                         'mean_cost': float(np.mean([r[1] for r in results]))}

    def solve_vqa(self, n_layers=1, alpha=0.1, shots=256, iterations=60, n_polish=10, seed=0):
        """sampling-based CVaR-VQA, then local search from the n_polish best distinct samples"""
        rng = np.random.default_rng(seed)
        def sample(theta):
            p = hardware_efficient_ansatz(theta, self.n, n_layers).probabilities()
            index = rng.choice(len(p), shots, p=p/p.sum())
            return (index[:, None] >> np.arange(self.n - 1, -1, -1)) & 1
        seen = {}
        def score(theta):
            x = sample(theta)
            costs = self.cost(x)
            for row, c in zip(x, costs):
                seen[row.tobytes()] = (float(c), row)
            return float(np.sort(costs)[:max(1, int(np.ceil(alpha*shots)))].mean())
        scale = max(score(np.full(ansatz_num_params(self.n, n_layers), np.pi/2)), 1e-12)
        theta0 = np.pi/2 + rng.uniform(-0.3, 0.3, ansatz_num_params(self.n, n_layers))
        theta, history = spsa(lambda t: score(t)/scale, theta0, iterations, a=0.6, c=0.2, seed=int(rng.integers(2**31)))
        best = [row for _, row in sorted(seen.values(), key=lambda v: v[0])[:n_polish]]
        x, extra = self._polish(best)
        extra.update({'method': f'CVaR-VQA alpha={alpha} + local search', 'sampled_cost': float(self.cost(best[0])[0]),
                      'history': [h*scale for h in history], 'theta': theta, 'samples': shots*(3*iterations + 2)})
        return self._report(x, extra)

    def solve_local_search(self, n_starts=10, seed=0):
        """the same local search from uniform random bitstrings (classical baseline)"""
        x, extra = self._polish(np.random.default_rng(seed).integers(0, 2, (n_starts, self.n)))
        extra['method'] = 'local search'
        return self._report(x, extra)
