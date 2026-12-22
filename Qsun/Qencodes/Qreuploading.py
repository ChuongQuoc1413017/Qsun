# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Data re-uploading: the features enter the circuit several times, between trainable blocks
    model: f(x) = a <Z_0> + b, a truncated Fourier series: the encoding gates RZ(w_j x) fix the frequencies
           {sum_j e_j w_j, e_j = -1, 0 or 1}, the trainable gates fix the coefficients
    scaling: 'constant'    w_j = 1           frequencies 0 .. L            (L encoding gates)
             'exponential' w_j = 2^j         frequencies 0 .. 2^L - 1
             'ternary'     w_j = 3^j         frequencies 0 .. (3^L - 1)/2, the largest set without gaps
             'trainable'   w_j is learned    frequencies that are not integers
    more frequencies do not mean more freedom: the coefficients share the same few trainable angles
    accessible_frequencies, fourier_coefficients: the spectrum in theory, and that of a function

References: A. Perez-Salinas et al., Quantum 4, 226 (2020) (re-uploading); M. Schuld, R. Sweke, J. J. Meyer, Phys. Rev. A 103,
            032430 (2021) (Fourier series); S. Shin, Y. S. Teo, H. Jeong, Phys. Rev. A 107, 012422 (2023) (exponential
            encoding); B. Jaderberg et al., Phys. Rev. A 109, 042421 (2024) (trainable frequencies)
"""
import numpy as np

SCALINGS = ('constant', 'exponential', 'ternary', 'trainable')

def encoding_scales(n_gates, scaling='constant'):
    """w_j of the encoding gates of one feature (first values for 'trainable')"""
    if scaling not in SCALINGS:
        raise ValueError(f"scaling must be one of {SCALINGS}")
    return {'exponential': 2.0, 'ternary': 3.0}.get(scaling, 1.0)**np.arange(n_gates)

def accessible_frequencies(scales, decimals=9):
    """non-negative frequencies of a model with gates exp(-i w_j x Z/2)"""
    frequencies = np.zeros(1)
    for w in np.atleast_1d(np.asarray(scales, dtype=float)):
        frequencies = np.unique(np.round(np.concatenate([frequencies - w, frequencies, frequencies + w]), decimals))
    return frequencies[frequencies >= 0]

def fourier_coefficients(function, max_frequency):
    """c_k, k = 0 .. max_frequency, of a real function with period 2 pi: f(x) = sum_k c_k exp(i k x)
    function: takes an array of x; exact when f has no frequency above max_frequency"""
    N = 2*max_frequency + 1
    values = np.asarray(function(2*np.pi*np.arange(N)/N), dtype=float)
    return np.fft.fft(values)[:max_frequency + 1]/N

class ReuploadingRegressor:
    def __init__(self, n_qubits=1, n_layers=3, scaling='constant', iterations=150, n_restarts=3, seed=0):
        """feature q % d goes on qubit q in every layer: n_layers*n_qubits encoding gates (at least one per feature)"""
        encoding_scales(1, scaling)
        self.n_qubits, self.n_layers, self.scaling = n_qubits, n_layers, scaling
        self.iterations, self.n_restarts, self.seed = iterations, n_restarts, seed

    def _build(self, d):
        """circuit: n_weights trainable angles, then one angle w_j x_{f(j)} per encoding gate"""
        from Qsun.Qapplication.Qoptimization.Qansatz import PauliCircuit, PauliOperator
        n, L = self.n_qubits, self.n_layers
        if n < d:
            raise ValueError(f"{d} features need at least {d} qubits")
        self.n_weights, self.feature_ = 3*n*(L + 1), np.array([q % d for _ in range(L) for q in range(n)])
        a = PauliCircuit(n)
        for layer in range(L + 1):
            for q in range(n):
                for k, c in enumerate('ZYZ'):
                    a.rotation({q: c}, 3*(n*layer + q) + k)
            for q in range(n if n > 2 else n - 1):
                a.gate('CZ', q, (q + 1) % n)
            if layer < L:                                    # RX: CZ and RZ commute, the data must not
                for q in range(n):
                    a.rotation({q: 'X'}, self.n_weights + n*layer + q)
        for q in range(n - 1):                               # light cone of qubit 0
            a.gate('CNOT', q + 1, q)
        self.ansatz, self._Z = a, PauliOperator([(1.0, 'Z' + 'I'*(n - 1))])
        scales = np.empty(n*L)
        for f in range(d):
            scales[self.feature_ == f] = encoding_scales(np.sum(self.feature_ == f), self.scaling)
        return scales

    def _outputs(self, theta, scales, X):
        """<Z_0> and its gradient for every sample: d/dw_j = x_{f(j)} d/d(angle j)"""
        out = [self.ansatz.value_and_gradient(np.concatenate([theta, scales*x[self.feature_]]), self._Z) for x in X]
        return np.array([v for v, _ in out]), np.array([g for _, g in out])

    def loss_and_gradient(self, p, X, y):
        """mean squared error; p = [trainable angles, a, b, (scales)]"""
        m = self.n_weights
        scales = p[m + 2:] if self.scaling == 'trainable' else self.scales_
        z, dz = self._outputs(p[:m], scales, X)
        r = p[m]*z + p[m + 1] - y
        g = 2*r/len(y)
        gradient = [p[m]*(g @ dz[:, :m]), [g @ z, g.sum()]]
        if self.scaling == 'trainable':
            gradient.append(p[m]*(g @ (dz[:, m:]*X[:, self.feature_])))
        return float(np.mean(r**2)), np.concatenate(gradient)

    def fit(self, X, y):
        """X: (samples,) or (samples, features); y: targets"""
        from Qsun.Qapplication.Qoptimization.Qoptimizers import bfgs
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        X = X[:, None] if X.ndim == 1 else X
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        self.scales_ = self._build(X.shape[1])
        rng, best = np.random.default_rng(self.seed), None
        for _ in range(self.n_restarts):
            start = [rng.uniform(-np.pi, np.pi, self.n_weights), [max(np.ptp(y)/2, 1e-3), y.mean()]]
            if self.scaling == 'trainable':                  # different values: equal ones would keep equal gradients
                start.append(self.scales_*rng.uniform(0.5, 1.5, len(self.scales_)))
            p, history = bfgs(lambda t: self.loss_and_gradient(t, X, y), np.concatenate(start), self.iterations)
            if best is None or history[-1] < best[1][-1]:
                best = (p, history)
        p, self.history_ = best
        self.theta_, self.scale_, self.offset_ = p[:self.n_weights], p[self.n_weights], p[self.n_weights + 1]
        if self.scaling == 'trainable':
            self.scales_ = p[self.n_weights + 2:]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        X = X[:, None] if X.ndim == 1 else X
        psi = [self.ansatz.state(np.concatenate([self.theta_, self.scales_*x[self.feature_]])) for x in X]
        z = np.array([np.real(np.vdot(v, self._Z.apply(v))) for v in psi])
        return self.scale_*z + self.offset_

    def encode(self, x):
        """Qsun circuit of one sample"""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self.ansatz.circuit(np.concatenate([self.theta_, self.scales_*x[self.feature_]]))

    def score(self, X, y):
        """coefficient of determination R^2"""
        y = np.asarray(y, dtype=float)
        return float(1 - np.sum((self.predict(X) - y)**2)/np.sum((y - y.mean())**2))
