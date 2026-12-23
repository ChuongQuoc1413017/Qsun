# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Quantum convolutional neural network (QCNN): classification of quantum states (e.g. phases of matter)
    n = 2^d qubits; at every level a convolution (the same two-qubit block on all the neighbours, with shared parameters)
    and a pooling (a controlled rotation, then one qubit of every pair is ignored) halve the number of active qubits:
    O(log n) parameters; the last qubit gives the output <Z>
    training: squared error against the labels +-1, exact gradients (adjoint method, one backward pass for the batch), BFGS
    cluster_ising_states: ground states of H = -J sum Z X Z - h1 sum X - h2 sum X X, whose symmetry-protected topological
    (SPT) phase around h1 = h2 = 0 has no local order parameter
    QCNNs of this kind have no barren plateau, but for the usual datasets they can also be simulated classically: an
    accurate QCNN is not a proof of quantum advantage

References: I. Cong, S. Choi, M. D. Lukin, Nat. Phys. 15, 1273 (2019); A. Pesah et al., Phys. Rev. X 11, 041011 (2021) (no
            barren plateau); P. Bermejo et al., PRX Quantum 7, 020304 (2026) (classical simulation)
"""
import numpy as np
from Qsun.Qapplication.Qml.Qkernel_methods import flat_targets
from Qsun.Qapplication.Qoptimization.Qansatz import PauliCircuit, PauliOperator
from Qsun.Qapplication.Qoptimization.Qoptimizers import bfgs

def cluster_ising_hamiltonian(n, h1, h2, J=1.0):
    """open chain, list of (coefficient, Pauli string)"""
    word = lambda d: ''.join(d.get(q, 'I') for q in range(n))
    return [(-J, word({i: 'Z', i + 1: 'X', i + 2: 'Z'})) for i in range(n - 2)] + \
           [(-h1, word({i: 'X'})) for i in range(n)] + [(-h2, word({i: 'X', i + 1: 'X'})) for i in range(n - 1)]

def cluster_ising_states(n, h1_values, h2=0.0):
    """ground states, one row per h1; a tiny field selects one state of the edge degeneracy at small h1"""
    states = []
    for h1 in h1_values:
        terms = cluster_ising_hamiltonian(n, h1, h2) + [(-1e-4, 'Z' + 'I'*(n - 1)), (-1e-4, 'I'*(n - 1) + 'Z')]
        O = PauliOperator(terms)
        H = O.apply(np.eye(2**n, dtype=complex)).T
        states.append(np.linalg.eigh(H)[1][:, 0])
    return np.array(states)

class QCNN:
    def __init__(self, n_qubits=8, conv_layers=1, iterations=60, seed=0):
        """n_qubits: a power of two; conv_layers: convolution blocks per level"""
        if n_qubits < 2 or n_qubits & (n_qubits - 1):
            raise ValueError("n_qubits must be a power of two")
        self.n_qubits, self.iterations = n_qubits, iterations
        self.rng = np.random.default_rng(seed)
        a, active = PauliCircuit(n_qubits), list(range(n_qubits))
        while len(active) > 1:
            m = len(active)
            for _ in range(conv_layers):
                shared = [a.new_parameter() for _ in range(9)]
                pairs = [(active[i], active[i + 1]) for i in range(0, m - 1, 2)] + \
                        [(active[i], active[(i + 1) % m]) for i in range(1, m, 2) if m > 2]
                for i, j in pairs:                           # one block: RX RZ on both qubits, XX YY ZZ, RX RZ (last qubit)
                    for k, (q, c) in enumerate(((i, 'X'), (i, 'Z'), (j, 'X'), (j, 'Z'))):
                        a.rotation({q: c}, shared[k])
                    for k, c in enumerate('XYZ'):
                        a.rotation({i: c, j: c}, shared[4 + k])
                    a.rotation({j: 'X'}, shared[7])
                    a.rotation({j: 'Z'}, shared[8])
            pool = [a.new_parameter() for _ in range(4)]     # controlled RX and RZ of the kept qubit, shared by the pairs
            for i in range(0, m, 2):
                dropped, kept = active[i], active[i + 1]
                for k, c in enumerate('XZ'):
                    a.rotation({kept: c}, pool[2*k])
                    a.rotation({dropped: 'Z', kept: c}, pool[2*k + 1])
            active = active[1::2]
        self.ansatz, self.output = a, active[0]
        self._Z = PauliOperator([(1.0, 'I'*self.output + 'Z' + 'I'*(n_qubits - self.output - 1))])

    def decision_function(self, states, theta=None):
        """<Z> of the output qubit for every state (rows)"""
        psi = self.ansatz.state(self.theta_ if theta is None else theta, np.atleast_2d(states))
        return np.real(np.sum(psi.conj()*self._Z.apply(psi), axis=1))

    def loss_and_gradient(self, theta, states, targets):
        f = self.decision_function(states, theta)
        weights = 2*(f - targets)/len(targets)
        return float(np.mean((f - targets)**2)), self.ansatz.value_and_gradient(theta, self._Z, states, weights)[1]

    def fit(self, states, labels):
        """states: rows of 2^n amplitudes; labels: two classes"""
        states, labels = np.asarray(states, dtype=complex), flat_targets(labels, len(states))
        self.classes_ = np.unique(labels)
        if len(self.classes_) != 2:
            raise ValueError("classification is binary")
        targets = np.where(labels == self.classes_[1], 1.0, -1.0)
        start = self.rng.uniform(-0.5, 0.5, self.ansatz.n_params)
        self.theta_, self.history_ = bfgs(lambda t: self.loss_and_gradient(t, states, targets), start, self.iterations)
        return self

    def predict(self, states):
        return np.where(self.decision_function(states) >= 0, self.classes_[1], self.classes_[0])

    def score(self, states, labels):
        return float(np.mean(self.predict(states) == flat_targets(labels, len(states))))
