# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Amplitude encoding with gates: circuits that prepare sum_i x_i |i> / ||x|| from |0...0> (amplitude_encode writes the
amplitudes in memory, which a quantum computer cannot do). Every circuit is exact or approximate up to a global phase
    Mottonen_encode    : any vector, exact, uniformly controlled rotations, 2^n - 2 CNOT for real data
    Sparse_encode      : s non-zero amplitudes, exact, O(s n) gates: two basis states are merged at a time
    Superposition_encode: uniform superposition of the bitstrings of a data set (Sparse_encode)
    MPS_encode         : layers of n - 1 two-qubit gates from matrix product states of bond dimension 2 (the disentangler),
                         then sweeps that replace each gate by the best one, the others being fixed (the fidelity never
                         decreases). Good for data with little entanglement: smooth functions, some images and signals
    Fourier_encode     : 2 M - 1 Fourier modes of a periodic function, exact for band-limited functions: O(M) gates for the
                         coefficients, then the inverse sign extension and a QFT, O(n^2) gates for 2^n points
    Variational_encode : fixed hardware-efficient circuit trained to maximize the fidelity
    ClusterEncoder     : one trained circuit per cluster of a data set; a new sample starts from the nearest one
    (Mottonen_encode, load_vector and FRQI_encode accept traced JAX samples: jax.grad and jax.jit work over the data)
    uniformly_controlled_rotation: RY or RZ with one angle per value of the k controls: 2^k rotations and 2^k CNOT (Gray code);
                         small rotations can be dropped, and the CNOT between them cancel

References: M. Mottonen et al., Quantum Inf. Comput. 5, 467 (2005) (uniformly controlled rotations);
            N. Gleinig and T. Hoefler, DAC 2021, p. 433 (sparse states); S.-J. Ran, Phys. Rev. A 101, 032310 (2020),
            J. Green and J. B. Wang, Phys. Rev. A 113, 052616 (2026) (matrix product states); M. Moosa et al., Quantum Sci.
            Technol. 9, 015002 (2024) (Fourier series); K. Nakaji et al., Phys. Rev. Research 4, 023136 (2022) (variational);
            J. Han et al., arXiv:2503.14473 (2025) (clusters); M. G. Amankwah et al., Sci. Rep. 12, 7712 (2022) (compression)
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, RY, RZ, Unitary, X
from Qsun.Qencodes.Qstandard import _xp
from Qsun.Qencodes.Qtensor_loading import _staircase_gates
from Qsun.Qbackend import is_jax, is_tracer

def _normalized(sample):
    """unit vector, padded with zeros to 2^n entries, and n"""
    if is_jax(sample):                                       # may be traced: the values cannot be checked
        xp = _xp(sample)
        x = sample.reshape(-1)
        n = max(int(np.ceil(np.log2(len(x)))), 1)
        return xp.concatenate([x, xp.zeros(2**n - len(x), x.dtype)])/xp.linalg.norm(x), n
    x = np.asarray(sample).reshape(-1)
    x = x.astype(complex) if np.iscomplexobj(x) else x.astype(float)
    if len(x) == 0 or not np.all(np.isfinite(x)) or not np.any(x):
        raise ValueError("the sample must be a finite non-zero vector")
    n = max(int(np.ceil(np.log2(len(x)))), 1)
    if not 1e-150 < np.linalg.norm(x) < 1e150:               # the squares would overflow or vanish
        x = x/np.max(np.abs(x))
    return np.concatenate([x, np.zeros(2**n - len(x), dtype=x.dtype)])/np.linalg.norm(x), n

def encoding_fidelity(circuit, sample):
    """|<x|circuit>|^2 with the normalized (zero-padded) sample"""
    x, n = _normalized(sample)
    if n != circuit.qubit_num:
        raise ValueError(f"the sample needs {n} qubits, the circuit has {circuit.qubit_num}")
    return float(np.abs(np.vdot(x, np.asarray(circuit.amplitude)))**2)

def uniformly_controlled_rotation(circuit, axis, controls, target, angles, threshold=0.0):
    """R_axis(angles[i]) on `target` when the controls are in |i> (controls[0] = most significant bit); axis 'Y' or 'Z'
    threshold: rotations with a smaller angle (in the Gray code form) are dropped; return the number of CNOT"""
    traced = is_tracer(angles)                               # every rotation is kept
    xp = _xp(angles) if is_jax(angles) else np
    k, angles = len(controls), angles if is_jax(angles) else np.array(angles, dtype=float)
    if len(angles) != 2**k or axis not in ('Y', 'Z'):
        raise ValueError("2^k angles are needed for k controls, axis 'Y' or 'Z'")
    gate = RY if axis == 'Y' else RZ
    for r in range(k):                                       # Walsh-Hadamard transform: angle of every parity
        a = angles.reshape(-1, 2, 2**r)
        angles = xp.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1).reshape(-1)/2
    parity, cnots = 0, 0
    def move(new):                                           # the target is flipped by the parity of controls & mask
        nonlocal parity, cnots
        for r in range(k):
            if (parity ^ new) >> r & 1:
                CNOT(circuit, controls[k - 1 - r], target)
                cnots += 1
        parity = new
    for j in range(2**k):
        mask = j ^ (j >> 1)
        if traced or abs(angles[mask]) > threshold:
            move(mask)
            gate(circuit, target, angles[mask] if traced else float(angles[mask]))
    move(0)
    return cnots

def _root(squares, xp):
    """square root with the derivative 0 (not NaN) at 0, for jax.grad"""
    positive = squares > 0
    return xp.where(positive, xp.sqrt(xp.where(positive, squares, 1.0)), 0.0)

def load_vector(circuit, qubits, sample, threshold=0.0):
    """prepare the normalized sample on `qubits` (all in |0>), up to a global phase
    Updated on Wednesday Dec 23, 2026: right derivatives with jax.grad when the sample has zeros or is padded: the angles are
    not differentiable there, so with JAX (threshold = 0) the derivative is the one of the exact state x"""
    x, n = _normalized(sample)
    if len(qubits) != n:
        raise ValueError(f"the sample needs {n} qubits")
    real, qubits, xp = not np.iscomplexobj(x), list(qubits), _xp(x) if is_jax(x) else np
    exact = _loaded_state(circuit, qubits, x) if is_jax(sample) and threshold == 0 and circuit.noise is None else None
    levels = [_root(xp.real(x)**2 + xp.imag(x)**2, xp) if not real else x]
    for _ in range(n - 1):                                   # norms of the halves, quarters, ...
        levels.append(_root(xp.sum(levels[-1].reshape(-1, 2)**2, axis=1), xp))
    for q in range(n):
        v = levels[n - 1 - q].reshape(-1, 2)                 # real data: the last level holds the signs
        empty = (v[:, 0] == 0) & (v[:, 1] == 0)              # no weight: any angle, here 0
        angles = 2*xp.arctan2(v[:, 1], xp.where(empty, 1.0, v[:, 0]))
        uniformly_controlled_rotation(circuit, 'Y', qubits[:q], qubits[q], angles, threshold)
    if not real:
        phase = xp.angle(xp.where(x == 0, 1.0, x))
        for q in range(n - 1, -1, -1):
            v = phase.reshape(-1, 2)
            uniformly_controlled_rotation(circuit, 'Z', qubits[:q], qubits[q], v[:, 1] - v[:, 0], threshold)
            phase = v.mean(axis=1)
    if exact is not None:                                    # value of the gates, derivative of the exact state
        import jax
        value = jax.lax.stop_gradient(circuit.amplitude)
        overlap = jax.lax.stop_gradient(xp.vdot(exact, value))
        exact = exact*overlap/xp.abs(overlap)                # the gates give the state up to a global phase
        circuit.amplitude = value + exact - jax.lax.stop_gradient(exact)

def _loaded_state(circuit, qubits, x):
    """state of the circuit after x is loaded on `qubits` (they are in |0...0> before)
    Created on Wednesday Dec 23, 2026"""
    xp, n = _xp(x), circuit.qubit_num
    order = list(qubits) + [q for q in range(n) if q not in qubits]
    rest = xp.transpose(circuit.amplitude.reshape((2,)*n), order).reshape(len(x), -1)[0]
    return xp.transpose(xp.outer(x, rest).reshape((2,)*n), np.argsort(order)).reshape(-1)

def Mottonen_encode(sample, threshold=0.0):
    '''Encode a vector into the amplitudes with RY, RZ and CNOT gates (exact when threshold = 0)'''
    circuit = Qubit(_normalized(sample)[1])
    load_vector(circuit, range(circuit.qubit_num), sample, threshold)
    return circuit

def Sparse_encode(sample, qubit_num=None):
    '''Encode a vector with few non-zero entries; sample: vector, or dict {bitstring or integer: amplitude}'''
    if isinstance(sample, dict):
        keys = list(sample)
        if qubit_num is None:
            qubit_num = len(keys[0]) if keys and isinstance(keys[0], str) else int(max(keys, default=0)).bit_length() or 1
        if any(isinstance(k, str) and len(k) != qubit_num for k in keys):
            raise ValueError("the bitstrings must have one bit per qubit")
        largest = max((abs(v) for v in sample.values()), default=1) or 1             # the squares could overflow or vanish
        entries = {(int(k, 2) if isinstance(k, str) else int(k)): complex(v/largest) for k, v in sample.items() if v != 0}
    else:
        x, n = _normalized(sample)
        qubit_num = n if qubit_num is None else qubit_num
        entries = {int(i): complex(x[i]) for i in np.flatnonzero(x)}
    if not entries or min(entries) < 0 or max(entries) >= 2**qubit_num:
        raise ValueError("the sample must have a non-zero entry, and every index must fit on the qubits")
    n = qubit_num
    state = {tuple((i >> (n - 1 - q)) & 1 for q in range(n)): v for i, v in entries.items()}
    gates = []
    def split(group, qubits, values):                        # smaller half of the most unbalanced split
        bits = np.array(group)
        ones = bits.sum(axis=0)
        size = np.minimum(ones, len(group) - ones)
        q = int(np.argmin(np.where(size > 0, size, len(group) + 1)))
        value = int(ones[q] <= len(group) - ones[q])
        qubits.append(q)
        values.append(value)
        return [b for b in group if b[q] == value]
    def act(kind, *q):                                       # permutation of the basis states
        nonlocal state
        def new(b):
            b = list(b)
            b[q[-1]] ^= 1 if kind == 'X' else b[q[0]]
            return tuple(b)
        state = {new(b): v for b, v in state.items()}
        gates.append((kind,) + q)
        return new
    while len(state) > 1:
        group, qubits, values = sorted(state), [], []
        while len(group) > 1:
            group = split(group, qubits, values)
        x1, d = group[0], qubits.pop()
        values.pop()
        group = [b for b in sorted(state) if b != x1 and all(b[q] == v for q, v in zip(qubits, values))]
        while len(group) > 1:
            group = split(group, qubits, values)
        x2 = group[0]
        if x1[d] == 0:
            new = act('X', d)
            x1, x2 = new(x1), new(x2)
        for q in range(n):
            if q != d and x1[q] != x2[q]:
                new = act('CX', d, q)
                x1, x2 = new(x1), new(x2)
        for q in qubits:
            if x2[q] == 0:
                new = act('X', q)
                x1, x2 = new(x1), new(x2)
        a, b = state.pop(x1), state[x2]                      # a |1> + b |0> -> norm |0> on qubit d
        norm = np.sqrt(abs(a)**2 + abs(b)**2)
        state[x2] = norm
        gates.append(('U', d, list(dict.fromkeys(qubits)), np.array([[b, -np.conj(a)], [a, np.conj(b)]])/norm))
    circuit = Qubit(n)
    for q, bit in enumerate(next(iter(state))):
        if bit:
            X(circuit, q)
    for g in reversed(gates):
        if g[0] == 'X':
            X(circuit, g[1])
        elif g[0] == 'CX':
            CNOT(circuit, g[1], g[2])
        else:
            Unitary(circuit, [g[1]], g[3], controls=g[2])
    return circuit

def Superposition_encode(dataset):
    '''Encode a set of different bitstrings (strings or rows of 0/1) as a uniform superposition'''
    words = [w if isinstance(w, str) else ''.join(str(int(b)) for b in w) for w in dataset]
    if len(words) == 0 or len(set(words)) != len(words) or any(set(w) - {'0', '1'} for w in words):
        raise ValueError("the data set must contain different bitstrings")
    return Sparse_encode({w: 1.0 for w in words})

# ---- matrix product states
def _apply_pair(psi, gate, q):
    return np.einsum('ab,xby->xay', gate, psi.reshape(2**q, 4, -1)).reshape(-1)

def _staircase(psi, n):
    """gates on (0, 1), (1, 2), ... that prepare the matrix product state of bond dimension 2 closest to psi (by SVD)"""
    tensors, rest, right = [], psi, 1
    for q in range(n - 1, 0, -1):
        U, s, Vh = np.linalg.svd(rest.reshape(-1, 2*right), full_matrices=False)
        k = min(2, len(s))
        tensors.append(Vh[:k].reshape(k, 2, right))
        rest, right = U[:, :k]*s[:k], k
    tensors.append((rest/np.linalg.norm(rest)).reshape(1, 2, right))
    return _staircase_gates(tensors[::-1])

def MPS_encode(sample, n_layers=2, sweeps=20, tol=1e-10):
    '''Encode a vector approximately with n_layers*(n - 1) two-qubit gates on neighbours'''
    x, n = _normalized(sample)
    if n_layers < 1:
        raise ValueError("n_layers must be at least 1")
    circuit = Qubit(n)
    if n == 1:
        return Mottonen_encode(sample)
    rest, gates = x, []
    for _ in range(n_layers):                                # |x> = L_1 L_2 ... |0>: each layer disentangles the rest
        layer = _staircase(rest, n)
        for q, g in reversed(layer):
            rest = _apply_pair(rest, g.conj().T, q)
        gates = layer + gates
    zero = np.zeros(2**n, dtype=x.dtype)
    zero[0] = 1
    overlap = 0.0
    for _ in range(sweeps):
        back, psi = x, zero
        for q, g in reversed(gates):
            back = _apply_pair(back, g.conj().T, q)
        for k, (q, g) in enumerate(gates):
            back = _apply_pair(back, g, q)                   # target seen from the output of gate k
            a, b = (v.reshape(2**q, 4, -1).transpose(1, 0, 2).reshape(4, -1) for v in (psi, back))
            U, s, Vh = np.linalg.svd(a @ b.conj().T)         # max |tr(G E)| for E = U s V^h: G = V U^h
            g = Vh.conj().T @ U.conj().T
            gates[k] = (q, g)
            psi = _apply_pair(psi, g, q)
        new = s.sum()
        if new - overlap < tol:
            break
        overlap = new
    for q, g in gates:
        Unitary(circuit, [q, q + 1], g)
    return circuit

# ---- Fourier series
def Fourier_encode(sample, n_modes=8, qubit_num=None):
    '''Encode the values of a periodic function on 2^n points, from its Fourier modes |k| < n_modes (a power of two)
    sample: the 2^n values, or a function of t in [0, 1) with qubit_num'''
    from Qsun.Qapplication.Qalgorithm import QFT
    if callable(sample):
        if qubit_num is None:
            raise ValueError("qubit_num is needed for a function")
        sample = np.array([sample(t) for t in np.arange(2**qubit_num)/2**qubit_num])
    x, n = _normalized(sample)
    m = int(np.log2(n_modes))
    if 2**m != n_modes or m + 1 > n:
        raise ValueError("n_modes must be a power of two, at most 2^(n - 1)")
    c = np.fft.fft(x)/len(x)                                 # x_j = sum_k c_k exp(2 pi i j k / 2^n)
    k = np.arange(-n_modes, n_modes)
    window = np.where(k == -n_modes, 0, c[k % len(x)])
    if np.linalg.norm(window) < 1e-12:
        raise ValueError("the sample has no component on these modes")
    circuit, shift = Qubit(n), n - m - 1                     # coefficients on the last m + 1 qubits (two's complement)
    load_vector(circuit, range(shift, n), window[np.argsort(k % (2*n_modes))])
    for q in range(shift):                                   # sign extension: negative modes are 2^n - |k|
        CNOT(circuit, shift, q)
    QFT(circuit)
    return circuit

# ---- trained circuits
def _real_ansatz(n, n_layers):
    """RY layers and CZ on alternating pairs (real amplitudes)"""
    from Qsun.Qapplication.Qoptimization.Qansatz import PauliCircuit
    a = PauliCircuit(n)
    for q in range(n):
        a.rotation({q: 'Y'})
    for layer in range(n_layers):
        for start in (0, 1):
            for i in range(start, n - 1, 2):
                a.gate('CZ', i, i + 1)
                a.rotation({i: 'Y'})
                a.rotation({i + 1: 'Y'})
    return a

def _train(ansatz, x, theta, iterations):
    """maximize |<x|psi(theta)>|^2 by BFGS with exact gradients; (theta, history of the fidelity)"""
    from Qsun.Qapplication.Qoptimization.Qoptimizers import bfgs
    projector = lambda psi: -x*np.vdot(x, psi)
    theta, history = bfgs(lambda t: ansatz.value_and_gradient(t, projector), theta, iterations)
    return theta, [-h for h in history]

def _ansatz_for(x, n, n_layers):
    from Qsun.Qapplication.Qoptimization.Qansatz import brickwork
    return brickwork(n, n_layers) if np.iscomplexobj(x) else _real_ansatz(n, n_layers)

def Variational_encode(sample, n_layers=3, iterations=200, n_restarts=2, seed=0):
    '''Encode a vector approximately with a trained circuit of fixed depth (best of n_restarts)'''
    x, n = _normalized(sample)
    ansatz, rng = _ansatz_for(x, n, n_layers), np.random.default_rng(seed)
    runs = [_train(ansatz, x, rng.uniform(-np.pi/2, np.pi/2, ansatz.n_params), iterations) for _ in range(n_restarts)]
    return ansatz.circuit(max(runs, key=lambda r: r[1][-1])[0])

class ClusterEncoder:
    def __init__(self, n_clusters=4, n_layers=3, iterations=200, fine_tuning=10, n_restarts=2, seed=0):
        """real data; the clusters are found by spherical k-means (x and -x are the same state);
        fine_tuning: BFGS iterations for every new sample, from the parameters of its cluster"""
        self.n_clusters, self.n_layers, self.iterations = n_clusters, n_layers, iterations
        self.fine_tuning, self.n_restarts, self.seed = fine_tuning, n_restarts, seed

    def fit(self, X):
        """X: one real sample per row"""
        X = np.array([_normalized(x)[0] for x in np.asarray(X)])
        if np.iscomplexobj(X) or len(X) < self.n_clusters:
            raise ValueError("real data with at least n_clusters samples are needed")
        self.qubit_num, rng = int(np.log2(X.shape[1])), np.random.default_rng(self.seed)
        centers = X[[int(rng.integers(len(X)))]]
        while len(centers) < self.n_clusters:                # the farthest sample is the next center
            centers = np.vstack([centers, X[np.argmin(np.max((X @ centers.T)**2, axis=1))]])
        for _ in range(50):
            labels = np.argmax((X @ centers.T)**2, axis=1)
            new = np.array([np.linalg.eigh(X[labels == k].T @ X[labels == k])[1][:, -1] if np.any(labels == k) else c
                            for k, c in enumerate(centers)])
            done = np.allclose(np.abs(np.sum(new*centers, axis=1)), 1)
            centers = new
            if done:
                break
        self.centers_, self.ansatz = centers, _real_ansatz(self.qubit_num, self.n_layers)
        self.theta_, self.center_fidelity_ = [], []
        for c in centers:
            runs = [_train(self.ansatz, c, rng.uniform(-np.pi/2, np.pi/2, self.ansatz.n_params), self.iterations)
                    for _ in range(self.n_restarts)]
            theta, history = max(runs, key=lambda r: r[1][-1])
            self.theta_.append(theta)
            self.center_fidelity_.append(history[-1])
        return self

    def encode(self, sample):
        """circuit of a new sample"""
        x, n = _normalized(sample)
        if n != self.qubit_num or np.iscomplexobj(x):
            raise ValueError(f"a real sample with at most {2**self.qubit_num} features is needed")
        theta = self.theta_[int(np.argmax((self.centers_ @ x)**2))]
        if self.fine_tuning > 0:
            theta = _train(self.ansatz, x, theta, self.fine_tuning)[0]
        return self.ansatz.circuit(theta)
