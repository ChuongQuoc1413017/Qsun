# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Quasi-probability simulator: Monte Carlo over the Pauli paths of the Heisenberg picture
    U^dagger P U = sum_Q R[P, Q] Q: one string Q is drawn with probability |R[P, Q]|/||R[P]||_1 at every gate, and the weight
    of the sample is multiplied by sign(R[P, Q]) ||R[P]||_1. The mean of weight * <0|P_end|0> is an unbiased estimate of <P>
    - Clifford gates have ||R[P]||_1 = 1: no cost. A T gate multiplies the weight by at most sqrt(2)
    - the largest weight N = prod_gates max_P ||R[P]||_1 (`negativity_bound`) fixes the cost: 2 ln(2/delta) N^2/e^2 samples
      for an error e with probability 1 - delta (Hoeffding), exponential in the number of T gates
    - noise makes the weights smaller: strongly noisy circuits are easy
    memory O(samples * n): any number of qubits, no growth of the number of terms (Pauli propagation keeps all of them)
    probabilities: p(x) = mean over random b of (-1)^{b.x} <Z^b> (absolute error: useless when p is below the error)

References: H. Pashayan, J. J. Wallman, S. D. Bartlett, Phys. Rev. Lett. 115, 070501 (2015) (quasi-probabilities);
            P. Rall et al., Phys. Rev. A 99, 062337 (2019) (Pauli paths)
"""
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, bit_rows, dense_matrix
from Qsun.Qsimulator.Qpropagation import heisenberg_transfer, pauli_terms

class QuasiProbabilitySimulator(Simulator):
    """expectation values and probabilities with a standard error (`stderr`); samples: number of paths; noise: NoiseModel"""
    method = 'quasi_probability'
    native = ('expectation', 'probability')

    def __init__(self, n, samples=100000, noise=None, seed=None):
        super().__init__(n)
        self.samples, self.noise, self.rng = samples, noise, np.random.default_rng(seed)
        self.maps, self.stderr = [], None

    def _dense(self, output):
        if self.noise is not None:
            raise NotImplementedError(f"the noisy '{self.method}' simulator has no {output}")
        return super()._dense(output)

    def _add(self, qubits, kraus):
        R = heisenberg_transfer(kraus)
        norm = np.abs(R).sum(axis=1)
        cumulative = np.cumsum(np.abs(R), axis=1)/np.where(norm > 0, norm, 1)[:, None]
        cumulative[:, -1] = 1.0
        self.maps.append((list(qubits), R, norm, cumulative))

    def apply(self, entry):
        super().apply(entry)
        qubits, M = dense_matrix(entry)
        if len(qubits) > 4:
            raise ValueError("the gates must act on at most 4 qubits (decompose them with Qsun.Qcompiler)")
        self._add(qubits, [M])
        if self.noise is not None:
            for channel, targets in self.noise.errors_after(entry):
                self._add(targets, channel.kraus)

    @property
    def negativity_bound(self):
        return float(np.prod([norm.max() for _, _, norm, _ in self.maps]))

    def samples_needed(self, error, delta=0.05):
        """number of samples that guarantees |estimate - <P>| <= error with probability 1 - delta"""
        return int(np.ceil(2*np.log(2/delta)*(self.negativity_bound/error)**2))

    def _paths(self, x, z, weight):
        """final values of the paths that start from the given strings (rows of x and z, changed in place)"""
        for qubits, R, norm, cumulative in reversed(self.maps):
            k = len(qubits)
            powers = 1 << np.arange(2*k - 1, -1, -1)
            local = np.concatenate([x[:, qubits], z[:, qubits]], axis=1).astype(np.int64) @ powers
            rows = np.flatnonzero(local)                     # the identity stays the identity
            P = local[rows]
            Q = np.sum(self.rng.random(len(rows))[:, None] >= cumulative[P], axis=1).clip(0, 4**k - 1)
            weight[rows] *= np.sign(R[P, Q])*norm[P]
            bits = ((Q[:, None] >> np.arange(2*k - 1, -1, -1)) & 1).astype(bool)
            x[np.ix_(rows, qubits)], z[np.ix_(rows, qubits)] = bits[:, :k], bits[:, k:]
        return weight*~x.any(axis=1)

    def _mean(self, values):
        self.stderr = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else np.inf
        return float(values.mean())

    def expectation(self, observable):
        """<P> for a Pauli string, or <H> for a Hamiltonian [(coefficient, string), ...] (terms drawn with |coefficient|)"""
        x, z, c = pauli_terms(observable, self.n)
        total = np.abs(c).sum()
        if total == 0:
            self.stderr = 0.0
            return 0.0
        term = self.rng.choice(len(c), self.samples, p=np.abs(c)/total)
        return self._mean(self._paths(x[term].copy(), z[term].copy(), np.sign(c[term])*total))

    def probability(self, bits):
        rows, single = bit_rows(bits, self.n)
        out, errors = [], []
        for row in rows:
            z = self.rng.integers(0, 2, (self.samples, self.n)).astype(bool)
            sign = 1.0 - 2*(np.sum(z & row, axis=1) % 2)
            out.append(self._mean(self._paths(np.zeros_like(z), z, sign)))
            errors.append(self.stderr)
        self.stderr = errors[0] if single else np.array(errors)
        return out[0] if single else np.array(out)
