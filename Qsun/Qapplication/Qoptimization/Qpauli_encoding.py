# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Pauli correlation encoding: Max-Cut and QUBO problems with many more variables than qubits
    m variables on n qubits: variable i is the sign of a k-body Pauli correlation, x_i = sgn <P_i>, where the P_i are the
    products of k equal letters (X...X, Y...Y or Z...Z on k of the n qubits): m <= 3 C(n, k), and only 3 measurement bases
    training (Max-Cut with weights W, minimized):
        L = sum_{ij} W_ij tanh(a <P_i>) tanh(a <P_j>) + b nu [mean_i tanh(a <P_i>)^2]^2
        the second term keeps the correlations small; nu = lower bound of the maximum cut (Poljak and Turzik)
    circuit: brickwork layers (Qansatz.brickwork) with exact gradients; the signs are improved by a one-flip local search
    the honest baseline is the same local search from random signs

References: M. Sciorilli et al., Nat. Commun. 16, 476 (2025)
"""
from itertools import combinations
from math import comb
import numpy as np
from Qsun.Qapplication.Qoptimization.Qansatz import PauliOperator, brickwork
from Qsun.Qapplication.Qoptimization.Qoptimizers import bfgs

def correlation_strings(m, n, k=2):
    """the first m strings of k equal letters on n qubits"""
    strings = [''.join(c if q in s else 'I' for q in range(n)) for c in 'XYZ' for s in combinations(range(n), k)]
    if m > len(strings):
        raise ValueError(f"at most 3 C(n, k) = {len(strings)} variables fit on {n} qubits with k = {k}")
    return strings[:m]

def required_qubits(m, k=2):
    """smallest number of qubits for m variables"""
    n = k
    while 3*comb(n, k) < m:
        n += 1
    return n

def cut_local_search(W, z):
    """flip the variable with the largest gain until no flip improves the cut; z in {-1, 1}^m"""
    z = np.array(z, dtype=float)
    field = W @ z
    while True:
        gain = z*field                                       # change of the cut when z_i is flipped
        i = int(np.argmax(gain))
        if gain[i] <= 1e-12:
            return z
        field -= 2*W[:, i]*z[i]
        z[i] = -z[i]

def cut_weight(W, z):
    return float(np.sum(np.triu(W, 1)*(1 - np.outer(z, z)))/2)

def _spanning_tree_weight(W):
    """weight of a minimum spanning forest (Prim)"""
    total, left = 0.0, set(range(len(W)))
    while left:
        distance = {i: np.inf for i in left}
        distance[min(left)] = 0.0
        while distance:
            i = min(distance, key=distance.get)
            if distance[i] == np.inf:
                break
            total += distance.pop(i)
            left.discard(i)
            for j in list(distance):
                if W[i, j] != 0 and W[i, j] < distance[j]:
                    distance[j] = W[i, j]
    return total

def _is_matrix(W):
    """nested lists: a matrix (square; edges have 2 or 3 entries) or a list of edges?
    Created on Wednesday Dec 23, 2026: a matrix given as nested lists was read as a list of edges"""
    size = {len(row) for row in W}
    if size != {len(W)}:
        return False
    A = np.asarray(W, dtype=float)
    # a row (i, i[, w]) is not an edge
    return len(A) > 3 or bool(np.any(A[:, 0] == A[:, 1])) or np.array_equal(A, A.T) and not np.any(np.diag(A))

class PauliCorrelationMaxCut:
    def __init__(self, W, n_qubits=None, k=2, n_layers=None, alpha=None, beta=0.5, iterations=150, n_restarts=2, seed=0):
        """W: symmetric matrix of weights (array or nested lists) or list of edges (i, j[, w]);
        n_qubits: default the smallest possible; n_layers: brickwork layers (default n_qubits); alpha: default 1.5 n^floor(k/2)"""
        if not isinstance(W, np.ndarray) and not _is_matrix(W):
            edges, m = W, 1 + max(max(e[0], e[1]) for e in W)
            W = np.zeros((m, m))
            for e in edges:
                W[e[0], e[1]] = W[e[1], e[0]] = e[2] if len(e) > 2 else 1.0
        self.W = np.asarray(W, dtype=float)
        if self.W.ndim != 2 or not np.allclose(self.W, self.W.T) or np.any(np.diag(self.W) != 0):
            raise ValueError("W must be symmetric with a zero diagonal")
        self.m = len(self.W)
        self.n_qubits = required_qubits(self.m, k) if n_qubits is None else n_qubits
        self.strings = correlation_strings(self.m, self.n_qubits, k)
        self.ansatz = brickwork(self.n_qubits, self.n_qubits if n_layers is None else n_layers)
        self.alpha = 1.5*self.n_qubits**(k//2) if alpha is None else alpha
        self.beta, self.iterations, self.n_restarts, self.seed = beta, iterations, n_restarts, seed
        self.nu = float(np.triu(self.W, 1).sum()/2 + _spanning_tree_weight(self.W)/4)
        self._operators = [PauliOperator([(1.0, p)]) for p in self.strings]

    def correlations(self, theta):
        psi = self.ansatz.state(theta)
        return np.array([np.real(np.vdot(psi, P.apply(psi))) for P in self._operators])

    def loss_and_gradient(self, theta):
        t = np.tanh(self.alpha*self.correlations(theta))
        mean = np.mean(t**2)
        loss = 0.5*t @ self.W @ t + self.beta*self.nu*mean**2
        slope = (self.W @ t + self.beta*self.nu*4*mean*t/self.m)*self.alpha*(1 - t**2)      # dL/d<P_i>
        operator = PauliOperator(list(zip(slope, self.strings)))
        return float(loss), self.ansatz.value_and_gradient(theta, operator)[1]

    def run(self):
        """results: signs_ (+-1), cut_, raw_cut_ (before the local search), theta_, history_"""
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_restarts):
            start = rng.uniform(-np.pi, np.pi, self.ansatz.n_params)
            theta, history = bfgs(self.loss_and_gradient, start, self.iterations)
            z = np.where(self.correlations(theta) >= 0, 1.0, -1.0)
            polished = cut_local_search(self.W, z)
            value = cut_weight(self.W, polished)
            if best is None or value > best[0]:
                best = (value, polished, cut_weight(self.W, z), theta, history)
        self.cut_, self.signs_, self.raw_cut_, self.theta_, self.history_ = best
        return self

    def local_search(self, n_starts=2, seed=0):
        """baseline: best cut of the local search from n_starts random sign vectors"""
        rng = np.random.default_rng(seed)
        return max(cut_weight(self.W, cut_local_search(self.W, rng.choice([-1.0, 1.0], self.m))) for _ in range(n_starts))
