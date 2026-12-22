# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

IQP generative model: trained on a classical computer, sampled on a quantum one
    circuit: H^n, a diagonal unitary, H^n = prod_j exp(i theta_j X_{g_j}) on |0...0>, X_g = product of X on the qubits of g
    the expectation value of every Z word has a classical estimate (z uniform bitstrings):
        <Z_a> = E_z[ cos( sum_j theta_j (-1)^{g_j.z} (1 - (-1)^{g_j.a}) ) ]
    loss: squared maximum mean discrepancy with a Gaussian kernel of bandwidth s, a mixture of Z words:
        MMD^2(p, q) = E_a[ (<Z_a>_p - <Z_a>_q)^2 ],  a_i = 1 with probability (1 - exp(-1/(2 s^2)))/2
    so the training needs no quantum state: time O(words x samples x gates), for hundreds of qubits
    sampling is believed to be classically hard in general: here it uses the state vector (n <= 20)
    initialization: two-qubit angles proportional to the covariances of the data, one-qubit angles from the means

References: E. Recio-Armengol, S. Ahmed, J. Bowles, arXiv:2503.02934 (2025); E. Recio-Armengol and J. Bowles,
            arXiv:2501.04776 (2025); M. S. Rudolph et al., npj Quantum Inf. 10, 116 (2024) (MMD as a mixture of Z words)
"""
from itertools import combinations
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, Diagonal

def z_words(data, words):
    """<Z_a> of the data (rows of 0/1) for every row a of `words`"""
    return (1 - 2*((np.asarray(data, dtype=np.int64) @ np.asarray(words, dtype=np.int64).T) & 1)).mean(axis=0)

def mmd_squared(X, Y, bandwidth):
    """unbiased estimate of MMD^2 between two samples of bitstrings, kernel exp(-|x - y|^2/(2 s^2))"""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    k = lambda A, B: np.exp(-((A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2*A @ B.T)/(2*bandwidth**2))
    a, b = len(X), len(Y)
    return float((k(X, X).sum() - a)/(a*(a - 1)) + (k(Y, Y).sum() - b)/(b*(b - 1)) - 2*k(X, Y).mean())

class IQPGenerativeModel:
    def __init__(self, n_qubits, generators=None, max_weight=2, bandwidths=None, n_words=200, n_samples=200,
                 iterations=200, lr=0.005, seed=0):
        """generators: rows of 0/1 (default: all the sets of at most max_weight qubits); bandwidths: list of s (default: two
        values that give Z words of about 2 and n/4 letters); n_words, n_samples: Monte Carlo sizes per step (Adam)"""
        self.n_qubits = n_qubits
        if generators is None:
            sets = [s for w in range(1, max_weight + 1) for s in combinations(range(n_qubits), w)]
            generators = np.zeros((len(sets), n_qubits), dtype=np.int64)
            for row, s in zip(generators, sets):
                row[list(s)] = 1
        self.generators = np.asarray(generators, dtype=np.int64)
        if bandwidths is None:
            p = [min(0.45, 2/n_qubits), 0.25]                # mean number of letters / n
            bandwidths = [float(np.sqrt(-1/(2*np.log(1 - 2*x)))) for x in p]
        self.bandwidths = list(bandwidths)
        self.n_words, self.n_samples, self.iterations, self.lr = n_words, n_samples, iterations, lr
        self.rng = np.random.default_rng(seed)
        self.theta_ = np.zeros(len(self.generators))

    def _expectations(self, theta, words, z):
        """(estimates of <Z_a>, matrix of the angles, signs, active)"""
        signs = 1 - 2*((z @ self.generators.T) & 1)                         # (samples, gates)
        active = 2*((words @ self.generators.T) & 1)                        # (words, gates): 1 - (-1)^{g.a}
        angle = (signs*theta) @ active.T                                    # (samples, words)
        return np.cos(angle), angle, signs, active

    def expectation(self, words, theta=None, n_samples=10000, seed=None):
        """(estimates, standard errors) of <Z_a> for the rows of `words`; exact when n <= 12 and n_samples=None"""
        words = np.atleast_2d(np.asarray(words, dtype=np.int64))
        n = self.n_qubits
        if n_samples is None:
            if n > 12:
                raise ValueError("the exact average is limited to 12 qubits")
            z = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
        else:
            z = np.random.default_rng(seed).integers(0, 2, (n_samples, n))
        c = self._expectations(self.theta_ if theta is None else theta, words, z)[0]
        return c.mean(axis=0), (np.zeros(len(words)) if n_samples is None else c.std(axis=0, ddof=1)/np.sqrt(len(z)))

    def loss_and_gradient(self, theta, data, words, z):
        """unbiased estimate of MMD^2 (the squares are corrected for the finite samples) and its gradient"""
        zp = 1 - 2*((data @ words.T) & 1)
        N, S = len(data), len(z)
        mean_p = zp.mean(axis=0)
        c, angle, signs, active = self._expectations(theta, words, z)
        mean_q = c.mean(axis=0)
        square_p = (N*mean_p**2 - 1)/(N - 1)                                # E over distinct pairs (values +-1)
        square_q = (S*mean_q**2 - (c**2).mean(axis=0))/(S - 1)
        loss = float(np.mean(square_p - 2*mean_p*mean_q + square_q))
        dc = (-2*mean_p + (2*S*mean_q - 2*c)/(S - 1))/len(words)/S          # d loss / d cos(angle)
        weight = -np.sin(angle)*dc                                          # d loss / d angle, (samples, words)
        return loss, np.sum((weight @ active)*signs, axis=0)

    def _words(self, m):
        s = self.rng.choice(self.bandwidths, m)
        p = (1 - np.exp(-1/(2*s**2)))/2
        return (self.rng.random((m, self.n_qubits)) < p[:, None]).astype(np.int64)

    def fit(self, data, initialize=True):
        """data: bitstrings (rows of 0/1)"""
        data = np.asarray(data, dtype=np.int64)
        if data.ndim != 2 or data.shape[1] != self.n_qubits or np.any((data != 0) & (data != 1)):
            raise ValueError("data must be rows of n_qubits zeros and ones")
        theta = self.rng.normal(scale=0.01, size=len(self.generators))
        if initialize:
            mean, covariance = data.mean(axis=0), np.cov(data.T).reshape(self.n_qubits, -1)
            for k, g in enumerate(self.generators):
                on = np.flatnonzero(g)
                if len(on) == 1:                             # one qubit alone: P(1) = sin^2(theta)
                    theta[k] += np.arcsin(np.sqrt(mean[on[0]]))
                elif len(on) == 2:
                    theta[k] += covariance[on[0], on[1]]
        m, v, self.history_ = np.zeros_like(theta), np.zeros_like(theta), []
        for t in range(1, self.iterations + 1):
            z = self.rng.integers(0, 2, (self.n_samples, self.n_qubits))
            loss, g = self.loss_and_gradient(theta, data, self._words(self.n_words), z)
            m, v = 0.9*m + 0.1*g, 0.999*v + 0.001*g**2
            theta = theta - self.lr*(m/(1 - 0.9**t))/(np.sqrt(v/(1 - 0.999**t)) + 1e-8)
            self.history_.append(loss)
        self.theta_ = theta
        return self

    def circuit(self, theta=None):
        """H^n D H^n on a Qsun state vector (n <= 20)"""
        n, theta = self.n_qubits, self.theta_ if theta is None else theta
        if n > 20:
            raise ValueError("the state vector is limited to 20 qubits: sampling needs a quantum computer")
        z = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
        phase = np.zeros(2**n)
        for g, t in zip(self.generators, theta):
            phase += t*(1 - 2*((z @ g) & 1))
        circuit = Qubit(n)
        for q in range(n):
            H(circuit, q)
        Diagonal(circuit, np.exp(1j*phase))
        for q in range(n):
            H(circuit, q)
        return circuit

    def sample(self, n_samples, seed=None):
        """bitstrings (rows of 0/1) from the state vector"""
        p = np.asarray(self.circuit().probabilities())
        x = np.random.default_rng(seed).choice(len(p), n_samples, p=p/p.sum())
        return (x[:, None] >> np.arange(self.n_qubits - 1, -1, -1)) & 1
