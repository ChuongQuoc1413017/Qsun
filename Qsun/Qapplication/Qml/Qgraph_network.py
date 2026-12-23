# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Permutation-equivariant quantum neural network for graphs
    a graph has no natural order of its nodes, so the prediction must not change when they are renumbered
    one qubit per node; start |+>^n; every layer commutes with all the permutations (applied to the graph and the qubits):
        exp(-i g sum_{edges} w_ij Z_i Z_j)   exp(-i b sum_i X_i)   exp(-i a sum_i Z_i)   exp(-i c sum_{i<j} Z_i Z_j)
    invariant outputs: means of <X_i>, <Z_i>, <Z_i Z_j> over all the pairs and <X_i X_j> over all the pairs, combined by a
    linear layer; only 4 parameters per layer for any size of graph, and the same model works on graphs of different sizes
    training: squared error against +-1, exact gradients (adjoint method), BFGS

References: L. Schatzki et al., npj Quantum Inf. 10, 12 (2024) (permutation-equivariant networks);
            F. Sauvage et al., arXiv:2607.00698 (2026) (quantum models for graphs)
"""
from itertools import combinations
import numpy as np
from Qsun.Qapplication.Qml.Qkernel_methods import flat_targets
from Qsun.Qapplication.Qoptimization.Qansatz import PauliCircuit, PauliOperator
from Qsun.Qapplication.Qoptimization.Qoptimizers import bfgs

def graph_circuit(adjacency, n_layers):
    """PauliCircuit with 4 n_layers parameters (g, b, a, c of every layer)"""
    A = np.asarray(adjacency, dtype=float)
    n = len(A)
    if A.shape != (n, n) or not np.allclose(A, A.T) or np.any(np.diag(A) != 0):
        raise ValueError("the adjacency matrix must be symmetric with a zero diagonal")
    circuit = PauliCircuit(n)
    for q in range(n):
        circuit.gate('H', q)
    pairs = list(combinations(range(n), 2))
    for layer in range(n_layers):
        g, b, a, c = (circuit.new_parameter() for _ in range(4))
        for i, j in pairs:
            if A[i, j] != 0:
                circuit.rotation({i: 'Z', j: 'Z'}, g, 2*A[i, j])
        for q in range(n):
            circuit.rotation({q: 'X'}, b, 2.0)
        for q in range(n):
            circuit.rotation({q: 'Z'}, a, 2.0)
        for i, j in pairs:                                   # divided by n: comparable angles for all the sizes
            circuit.rotation({i: 'Z', j: 'Z'}, c, 2.0/n)
    for q in range(n):                                       # turns the last phases into populations
        circuit.gate('H', q)
    return circuit

def invariant_observables(n):
    word = lambda d: ''.join(d.get(q, 'I') for q in range(n))
    pairs = list(combinations(range(n), 2))
    return [[(1/n, word({q: 'X'})) for q in range(n)], [(1/n, word({q: 'Z'})) for q in range(n)],
            [(1/len(pairs), word({i: 'Z', j: 'Z'})) for i, j in pairs],
            [(1/len(pairs), word({i: 'X', j: 'X'})) for i, j in pairs]]

class QuantumGraphClassifier:
    def __init__(self, n_layers=3, iterations=100, regularization=1e-3, n_restarts=2, seed=0):
        self.n_layers, self.iterations, self.regularization = n_layers, iterations, regularization
        self.n_restarts, self.seed = n_restarts, seed
        self._observables = {}

    def _operators(self, n):
        if n not in self._observables:
            self._observables[n] = [PauliOperator(o) for o in invariant_observables(n)]
        return self._observables[n]

    def features(self, graphs, angles=None):
        """invariant outputs, shape (graphs, 4)"""
        angles = self.theta_[:4*self.n_layers] if angles is None else angles
        out = []
        for A in graphs:
            psi = graph_circuit(A, self.n_layers).state(angles)
            out.append([np.real(np.vdot(psi, O.apply(psi))) for O in self._operators(len(A))])
        return np.array(out)

    def loss_and_gradient(self, theta, circuits, targets):
        k = 4*self.n_layers
        angles, w, b = theta[:k], theta[k:k + 4], theta[k + 4]
        loss, g = self.regularization*float(w @ w), np.zeros(len(theta))
        g[k:k + 4] = 2*self.regularization*w
        for circuit, y in zip(circuits, targets):
            O = self._operators(circuit.qubit_num)
            psi = circuit.state(angles)
            f = np.array([np.real(np.vdot(psi, o.apply(psi))) for o in O])
            r = float(w @ f + b - y)
            slope = 2*r/len(targets)
            loss += r**2/len(targets)
            g[:k] += slope*circuit.value_and_gradient(angles, lambda v: sum(x*o.apply(v) for x, o in zip(w, O)))[1]
            g[k:k + 4] += slope*f
            g[k + 4] += slope
        return loss, g

    def fit(self, graphs, labels):
        """graphs: list of adjacency matrices (sizes may differ, n >= 2), labels: two classes"""
        labels = flat_targets(labels, len(graphs))
        self.classes_ = np.unique(labels)
        if len(self.classes_) != 2:
            raise ValueError("classification is binary")
        targets = np.where(labels == self.classes_[1], 1.0, -1.0)
        circuits = [graph_circuit(A, self.n_layers) for A in graphs]
        rng, best = np.random.default_rng(self.seed), None
        for _ in range(self.n_restarts):
            start = np.concatenate([rng.uniform(-0.5, 0.5, 4*self.n_layers), rng.normal(size=4), [0.0]])
            theta, history = bfgs(lambda t: self.loss_and_gradient(t, circuits, targets), start, self.iterations)
            if best is None or history[-1] < best[1][-1]:
                best = (theta, history)
        self.theta_, self.history_ = best
        return self

    def decision_function(self, graphs):
        k = 4*self.n_layers
        return self.features(graphs) @ self.theta_[k:k + 4] + self.theta_[k + 4]

    def predict(self, graphs):
        return np.where(self.decision_function(graphs) >= 0, self.classes_[1], self.classes_[0])

    def score(self, graphs, labels):
        return float(np.mean(self.predict(graphs) == flat_targets(labels, len(graphs))))
