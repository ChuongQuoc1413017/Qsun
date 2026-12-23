# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

State loading for many qubits: the data stay a matrix product state (MPS), no vector of 2^n numbers is written
    an MPS is a list of n arrays (left bond, 2, right bond), the first qubit is the most significant bit
    function_tensors : MPS of a smooth function on the 2^n points t = i/2^n of [0, 1), by Chebyshev interpolation on every
                       scale: f((s + c)/2) is written again on the same K + 1 Chebyshev nodes c, for every bit s. Bond K + 1,
                       cost O(n K^3), then compression by singular values
    vector_tensors   : MPS of a vector (singular value decompositions)
    MPSLoader        : the disentangling layers and the sweeps of MPS_encode with MPS arithmetic: O(gates n bond^3) per sweep.
                       circuit() is a lazy Qsun.Qsimulator.Circuit (any n), fidelity() compares it with the data
    mps_overlap      : <a|b> of two MPS

References: S.-J. Ran, Phys. Rev. A 101, 032310 (2020); J. Green and J. B. Wang, Phys. Rev. A 113, 052616 (2026);
            M. Lindsey, arXiv:2311.12554 (2023) (multiscale interpolation)
"""
import numpy as np

def mps_overlap(a, b):
    """<a|b>"""
    E = np.ones((1, 1))
    for x, y in zip(a, b):
        E = np.einsum('ij,isk,jsl->kl', E, x.conj(), y, optimize=True)
    return complex(E[0, 0])

def compress_tensors(tensors, max_bond=64, cutoff=1e-14):
    """normalized MPS with bonds <= max_bond, center on the first qubit; cutoff: relative weight dropped per bond"""
    tensors, R = list(tensors), np.ones((1, 1))
    for q, A in enumerate(tensors):                          # QR from left to right
        A = np.tensordot(R, A, axes=(1, 0))
        l, _, r = A.shape
        if q == len(tensors) - 1:
            tensors[q] = A
        else:
            Q, R = np.linalg.qr(A.reshape(2*l, r))
            R = R/max(np.abs(R).max(), 1e-300)
            tensors[q] = Q.reshape(l, 2, -1)
    for q in range(len(tensors) - 1, 0, -1):                 # truncation from right to left
        A = tensors[q]
        U, s, Vh = np.linalg.svd(A.reshape(A.shape[0], -1), full_matrices=False)
        k = _rank(s, max_bond, cutoff)
        tensors[q] = Vh[:k].reshape(k, 2, A.shape[2])
        tensors[q - 1] = np.tensordot(tensors[q - 1], U[:, :k]*(s[:k]/np.linalg.norm(s)), axes=(2, 0))
    tensors[0] = tensors[0]/np.linalg.norm(tensors[0])
    return tensors

def _rank(s, max_bond, cutoff):
    weight = np.cumsum(s[::-1]**2)[::-1]
    return max(1, min(max_bond, int(np.sum(weight > cutoff*weight[0]))))

def vector_tensors(sample, max_bond=64, cutoff=1e-14):
    """MPS of a vector (padded with zeros to 2^n entries)"""
    from Qsun.Qencodes.Qstate_loading import _normalized
    x, n = _normalized(sample)
    tensors, left = [], 1
    for q in range(n - 1):
        Q, x = np.linalg.qr(x.reshape(2*left, -1))
        tensors.append(Q.reshape(left, 2, -1))
        left = Q.shape[1]
    return compress_tensors(tensors + [x.reshape(left, 2, 1)], max_bond, cutoff)

def function_tensors(function, qubit_num, degree=24, max_bond=64, cutoff=1e-14):
    """MPS of the values f(i/2^n), i = 0 .. 2^n - 1, of a smooth function on [0, 1]; function: accepts an array"""
    if qubit_num < 2 or degree < 1:
        raise ValueError("at least 2 qubits and degree 1 are needed")
    angles = np.pi*np.arange(degree + 1)/degree
    nodes = (1 - np.cos(angles))/2                           # Chebyshev-Lobatto nodes on [0, 1]
    weights = (-1.0)**np.arange(degree + 1)
    weights[[0, -1]] /= 2
    def lagrange(t):                                         # (len(t), K + 1): barycentric interpolation
        d = t[:, None] - nodes
        hit = np.abs(d) < 1e-14
        out = weights/np.where(hit, 1, d)
        out = out/out.sum(axis=1, keepdims=True)
        return np.where(hit.any(axis=1, keepdims=True), hit, out)
    points = (np.arange(2)[:, None] + nodes)/2               # bit s, node c
    first = np.asarray(function(points.reshape(-1))).reshape(1, 2, -1)
    middle = np.stack([lagrange(points[s]) for s in range(2)], axis=1).transpose(2, 1, 0)      # P_k((s + c_l)/2)
    last = lagrange(np.array([0.0, 0.5])).T[:, :, None]
    if not np.all(np.isfinite(first)) or not np.any(first):
        raise ValueError("the function must be finite and not zero everywhere")
    return compress_tensors([first] + [middle]*(qubit_num - 2) + [last], max_bond, cutoff)

class _Chain:
    """MPS with an orthogonality center, for gates on neighbours"""
    def __init__(self, tensors, center, max_bond, cutoff):
        self.tensors, self.center, self.max_bond, self.cutoff = list(tensors), center, max_bond, cutoff

    def _move(self, q):
        while self.center < q:
            A = self.tensors[self.center]
            Q, R = np.linalg.qr(A.reshape(-1, A.shape[2]))
            self.tensors[self.center] = Q.reshape(A.shape[0], 2, -1)
            self.center += 1
            self.tensors[self.center] = np.tensordot(R, self.tensors[self.center], axes=(1, 0))
        while self.center > q:
            A = self.tensors[self.center]
            Q, R = np.linalg.qr(A.reshape(A.shape[0], -1).T)
            self.tensors[self.center] = Q.T.reshape(-1, 2, A.shape[2])
            self.center -= 1
            self.tensors[self.center] = np.tensordot(self.tensors[self.center], R.T, axes=(2, 0))

    def apply(self, gate, q):
        """4 x 4 gate on the qubits q and q + 1"""
        if self.center not in (q, q + 1):
            self._move(q if self.center < q else q + 1)
        A, B = self.tensors[q], self.tensors[q + 1]
        T = np.einsum('abcd,lce,edr->labr', gate.reshape(2, 2, 2, 2), A, B, optimize=True)
        l, _, _, r = T.shape
        U, s, Vh = np.linalg.svd(T.reshape(2*l, 2*r), full_matrices=False)
        k = _rank(s, self.max_bond, self.cutoff)
        self.tensors[q] = U[:, :k].reshape(l, 2, k)
        self.tensors[q + 1] = (s[:k, None]*Vh[:k]).reshape(k, 2, r)
        self.center = q + 1

    def copy(self):
        return _Chain(self.tensors, self.center, self.max_bond, self.cutoff)

def _two_site_overlap(a, b, q):
    """4 x 4 matrix tr_rest |a><b| on the qubits q, q + 1"""
    left, right = np.ones((1, 1)), np.ones((1, 1))
    for x, y in zip(a.tensors[:q], b.tensors[:q]):
        left = np.einsum('ij,isk,jsl->kl', left, x, y.conj(), optimize=True)
    for x, y in zip(a.tensors[:q + 1:-1], b.tensors[:q + 1:-1]):
        right = np.einsum('ij,ksi,lsj->kl', right, x, y.conj(), optimize=True)
    pair = lambda c: np.tensordot(c.tensors[q], c.tensors[q + 1], axes=(2, 0)).reshape(c.tensors[q].shape[0], 4, -1)
    return np.einsum('ij,iak,jbl,kl->ab', left, pair(a), pair(b).conj(), right, optimize=True)

class MPSLoader:
    def __init__(self, data, qubit_num=None, n_layers=2, sweeps=10, degree=24, max_bond=32, cutoff=1e-14, tol=1e-10):
        """data: a vector, a function of t in [0, 1] (with qubit_num), or a list of MPS tensors"""
        self._data = None                                    # what `fidelity` compares with, before the truncation
        if callable(data):
            if qubit_num is None:
                raise ValueError("qubit_num is needed for a function")
            self.tensors = function_tensors(data, qubit_num, degree, max_bond, cutoff)
        elif isinstance(data, (list, tuple)) and np.ndim(data[0]) == 3:
            shapes = [np.shape(t) for t in data]
            if any(s[1] != 2 for s in shapes) or shapes[0][0] != 1 or shapes[-1][2] != 1 or \
                    any(a[2] != b[0] for a, b in zip(shapes, shapes[1:])):
                raise ValueError("the tensors must have the shapes (left bond, 2, right bond), with matching bonds")
            self._data = [np.asarray(t)/(np.max(np.abs(t)) or 1.0) for t in data]
            self.tensors = compress_tensors([np.asarray(t) for t in data], max_bond, cutoff)
        else:
            self._data = np.asarray(data)
            self.tensors = vector_tensors(data, max_bond, cutoff)
        self.qubit_num = n = len(self.tensors)
        if n < 2 or n_layers < 1:
            raise ValueError("at least 2 qubits and 1 layer are needed")
        self.max_bond, self.cutoff = max_bond, cutoff
        rest, gates = _Chain(self.tensors, 0, max_bond, cutoff), []
        for _ in range(n_layers):
            layer = _staircase_gates(compress_tensors(_right_canonical(rest), 2, 0.0))
            for q, g in reversed(layer):
                rest.apply(g.conj().T, q)
            gates = layer + gates
        self.gates, self.history_ = gates, []
        for _ in range(sweeps):
            self.history_.append(self._sweep())
            if len(self.history_) > 1 and self.history_[-1] - self.history_[-2] < tol:
                break

    def _zero(self):
        return _Chain([np.array([1.0, 0.0]).reshape(1, 2, 1)]*self.qubit_num, 0, self.max_bond, self.cutoff)

    def _sweep(self):
        """replace every gate by the best one, the others being fixed; returns the fidelity"""
        backs, back = [], _Chain(self.tensors, 0, self.max_bond, self.cutoff)
        for q, g in reversed(self.gates):
            backs.append(back.copy())                        # target seen from the output of the gate
            back.apply(g.conj().T, q)
        psi, value = self._zero(), 0.0
        for k, (q, _) in enumerate(self.gates):
            U, s, Vh = np.linalg.svd(_two_site_overlap(psi, backs[-1 - k], q))
            g = Vh.conj().T @ U.conj().T
            self.gates[k], value = (q, g), s.sum()
            psi.apply(g, q)
        return float(value**2)

    def output(self):
        """MPS of the state prepared by the gates (bonds <= max_bond)"""
        psi = self._zero()
        for q, g in self.gates:
            psi.apply(g, q)
        return psi.tensors

    def fidelity(self):
        """|<data|circuit>|^2 with the given vector or tensors (for a function: with its tensors)
        Updated on Wednesday Dec 23, 2026: it compared with the data truncated to max_bond"""
        out = self.output()
        if self._data is None:
            return float(abs(mps_overlap(self.tensors, out))**2)
        if isinstance(self._data, list):
            norm = abs(mps_overlap(self._data, self._data))
            return float(abs(mps_overlap(self._data, out))**2/norm)
        x = self._data.reshape(-1)/np.max(np.abs(self._data))                    # the squares could overflow or vanish
        x = np.concatenate([x, np.zeros(2**self.qubit_num - len(x))])
        rest = x.conj().reshape(1, -1)/np.linalg.norm(x)     # contraction from the first qubit
        for t in out:
            rest = np.einsum('asr,asb->br', rest.reshape(t.shape[0], 2, -1), t)
        return float(abs(rest.item())**2)

    def circuit(self, lazy=None):
        """Qsun circuit; lazy: gate log only (default for more than 20 qubits), to be run with Qsimulator.simulate"""
        from Qsun.Qcircuit import Qubit
        from Qsun.Qgates import Unitary
        from Qsun.Qsimulator import Circuit
        lazy = self.qubit_num > 20 if lazy is None else lazy
        circuit = Circuit(self.qubit_num) if lazy else Qubit(self.qubit_num)
        for q, g in self.gates:
            Unitary(circuit, [q, q + 1], g)
        return circuit

def _right_canonical(chain):
    chain = chain.copy()
    chain._move(0)
    return chain.tensors

def _staircase_gates(tensors):
    """gates on (0, 1), (1, 2), ... that prepare an MPS of bond dimension <= 2 with its center on the first qubit"""
    n, gates = len(tensors), []
    kind = np.result_type(*tensors)
    for q in range(n - 1):
        B = tensors[q]
        columns = np.zeros((4, B.shape[0]), dtype=kind)
        columns.reshape(2, 2, -1)[:, :B.shape[2]] = B.transpose(1, 2, 0)
        if q == n - 2:                                       # the last tensor acts on qubit n - 1 alone
            last = np.zeros((2, 2), dtype=kind)
            last[:, :B.shape[2]] = tensors[-1][:, :, 0].T
            if B.shape[2] == 1:
                last[:, 1] = [-np.conj(last[1, 0]), np.conj(last[0, 0])]
            columns = np.kron(np.eye(2), last) @ columns
        Q = np.linalg.svd(columns, full_matrices=True)[0][:, columns.shape[1]:]
        gate = np.empty((4, 4), dtype=kind)
        used = [0, 2][:columns.shape[1]]                     # inputs |bond> |0>
        gate[:, used], gate[:, [c for c in range(4) if c not in used]] = columns, Q
        gates.append((q, gate))
    return gates
