# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Mixers for QAOA: |psi_0> and U_M(beta), such that every solution stays feasible when the problem has constraints
    'x'               : exp(-i beta sum X_i), start |+>^n                                    (no constraint)
    'multi_angle_x'   : exp(-i sum beta_i X_i), one angle per qubit
    'warm_start'      : start RY(theta_i)|0> with sin^2(theta_i/2) = c_i (a relaxed or heuristic solution, kept away from 0
                        and 1 by epsilon), and the mixer whose ground state is this product state
    'xy_ring', 'xy_complete' : prod exp(-i beta (X_i X_j + Y_i Y_j)/2) over the pairs, start = Dicke state:
                        exactly k ones (budget, cardinality)
    'xy_blocks'       : a ring in every block, start = product of W states: one 1 per block (one-hot variables: colouring,
                        assignment, routing)
    'grover'          : exp(-i beta |F><F|), |F> = uniform superposition of any feasible set
    'independent_set' : exp(-i beta X_v) on v if no neighbour of v is selected, start |0...0>: independent sets of a graph
    dicke_state_circuit(n, k): deterministic circuit of O(k n) gates
    the xy and independent-set mixers are products of gates that do not all commute (one Trotter step, as in the papers):
    each factor keeps the feasible subspace, so the product does too
    a mixer object has: n_params (angles per layer), feasible (mask of 2^n, or None), initial(), apply(circuit, betas)

References: S. Hadfield et al., Algorithms 12, 34 (2019) (constraint-preserving mixers); Z. Wang et al., Phys. Rev. A 101,
            012320 (2020) (XY); A. Bartschi and S. Eidenbenz, FCT 2019 (Dicke states) and IEEE QCE 2020 (Grover mixer);
            D. J. Egger, J. Marecek, S. Woerner, Quantum 5, 479 (2021) (warm start); R. Herrman et al., Sci. Rep. 12, 6781
            (2022) (multi-angle)
"""
from itertools import combinations
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qwave import Wavefunction, basis_bits
from Qsun.Qgates import CNOT, CRY, H, RX, RY, Unitary, X
from Qsun.Qapplication.Qoptimization.Qwalks import ctqw_complete

def dicke_state_circuit(n, k, circuit=None, qubits=None):
    """uniform superposition of the C(n, k) bitstrings with k ones (Bartschi and Eidenbenz 2019), on a new circuit or on
    `qubits` of a circuit where they are in |0...0>"""
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    circuit = Qubit(n) if circuit is None else circuit
    q = list(range(n)) if qubits is None else list(qubits)
    if 2*k > n:                                              # fewer gates: exchange zeros and ones
        dicke_state_circuit(n, n - k, circuit, q)
        for i in q:
            X(circuit, i)
        return circuit
    for i in q[n - k:]:
        X(circuit, i)
    def ry(angle):
        c, s = np.cos(angle/2), np.sin(angle/2)
        return np.array([[c, -s], [s, c]])
    for m in range(n, 1, -1):                                # split and cyclic shift on the first m qubits
        last = q[m - 1]
        for l in range(1, min(k, m - 1) + 1):
            target = q[m - 1 - l]
            angle = 2*np.arccos(np.sqrt(l/m))
            CNOT(circuit, target, last)
            if l == 1:
                CRY(circuit, last, target, angle)
            else:
                Unitary(circuit, [target], ry(angle), controls=[last, q[m - l]])
            CNOT(circuit, target, last)
    return circuit

def _xy(circuit, i, j, beta):
    """exp(-i beta (XX + YY)/2): rotation between |01> and |10>"""
    c, s = np.cos(beta), -1j*np.sin(beta)
    Unitary(circuit, [i, j], np.array([[1, 0, 0, 0], [0, c, s, 0], [0, s, c, 0], [0, 0, 0, 1]]))

def _ring(qubits):
    """edges of a ring in an even-odd order"""
    m = len(qubits)
    edges = [(qubits[i], qubits[(i + 1) % m]) for i in range(m if m > 2 else m - 1)]
    return edges[::2] + edges[1::2]

"""
Updated on Tuesday Dec 22, 2026: the same mixers as products of exp(-i beta G) on plain arrays, for exact gradients
"""
class Involution:
    """G psi = (diagonal + flip part) psi with G^2 = 1 on `support` and 0 elsewhere: exp(-i b G) = 1 + (cos b - 1) - i sin b G"""
    def __init__(self, parameter, target, weight=1.0, diagonal=0.0, support=1.0):
        self.parameter, self.target = parameter, target
        self.weight, self.diagonal, self.support = weight, diagonal, support

    def generator(self, psi):
        return self.weight*psi[self.target] + self.diagonal*psi

    def evolve(self, psi, beta):
        return psi + (np.cos(beta) - 1)*self.support*psi - 1j*np.sin(beta)*self.generator(psi)

class Projection:
    """G = |v><v|: exp(-i b G) = 1 + (e^{-i b} - 1) G"""
    def __init__(self, parameter, vector):
        self.parameter, self.vector = parameter, vector

    def generator(self, psi):
        return np.vdot(self.vector, psi)*self.vector

    def evolve(self, psi, beta):
        return psi + (np.exp(-1j*beta) - 1)*self.generator(psi)

def _bit(n, q):
    return 1 << (n - 1 - q)

def x_factors(n, n_params=1):
    index = np.arange(2**n)
    return [Involution(q % n_params, index ^ _bit(n, q)) for q in range(n)]

def xy_factors(n, pairs):
    index, out = np.arange(2**n), []
    for i, j in pairs:
        differ = (((index & _bit(n, i)) != 0) != ((index & _bit(n, j)) != 0)).astype(float)
        out.append(Involution(0, index ^ _bit(n, i) ^ _bit(n, j), weight=differ, support=differ))
    return out

class Mixer:
    n_params = 1
    feasible = None

    def __init__(self, qubit_num):
        self.qubit_num = qubit_num

    def initial(self):
        circuit = Qubit(self.qubit_num)
        for q in range(self.qubit_num):
            H(circuit, q)
        return circuit

    def apply(self, circuit, betas):
        raise NotImplementedError

    def factors(self):
        """list of factors in the order of `apply` (objects with parameter, generator(psi), evolve(psi, beta)); None: the
        gradients of QAOA are computed by finite differences"""
        return None

class XMixer(Mixer):
    def __init__(self, qubit_num, multi_angle=False):
        super().__init__(qubit_num)
        self.n_params = qubit_num if multi_angle else 1

    def apply(self, circuit, betas):
        for q in range(self.qubit_num):
            RX(circuit, q, 2*betas[q % self.n_params])

    def factors(self):
        return x_factors(self.qubit_num, self.n_params)

class WarmStartMixer(Mixer):
    def __init__(self, qubit_num, relaxed, epsilon=0.25):
        """relaxed: c_i in [0, 1], or a bitstring; epsilon in (0, 0.5]: c is clipped to [epsilon, 1 - epsilon]"""
        super().__init__(qubit_num)
        c = np.array([float(b) for b in relaxed])
        if len(c) != qubit_num or np.any(c < 0) or np.any(c > 1) or not 0 < epsilon <= 0.5:
            raise ValueError("relaxed needs one number in [0, 1] per qubit, and epsilon must be in (0, 0.5]")
        self.angles = 2*np.arcsin(np.sqrt(np.clip(c, epsilon, 1 - epsilon)))

    def initial(self):
        circuit = Qubit(self.qubit_num)
        for q, a in enumerate(self.angles):
            RY(circuit, q, a)
        return circuit

    def apply(self, circuit, betas):
        for q, a in enumerate(self.angles):                  # exp(-i beta (sin a X + cos a Z)): the start is its +1 state
            s, c = np.sin(a), np.cos(a)
            Unitary(circuit, [q], np.cos(betas[0])*np.eye(2) - 1j*np.sin(betas[0])*np.array([[c, s], [s, -c]]))

    def factors(self):
        n, index = self.qubit_num, np.arange(2**self.qubit_num)
        return [Involution(0, index ^ _bit(n, q), np.sin(a), np.cos(a)*(1 - 2*((index & _bit(n, q)) != 0)))
                for q, a in enumerate(self.angles)]

class XYMixer(Mixer):
    def __init__(self, qubit_num, ones, pairs='ring'):
        """ones: number of 1s; pairs: 'ring', 'complete' or a list of (i, j)"""
        super().__init__(qubit_num)
        if not 0 <= ones <= qubit_num:
            raise ValueError("ones must be between 0 and the number of qubits")
        if isinstance(pairs, str) and pairs not in ('ring', 'complete'):
            raise ValueError("pairs must be 'ring', 'complete' or a list of (i, j)")
        self.ones = ones
        self.pairs = _ring(range(qubit_num)) if isinstance(pairs, str) and pairs == 'ring' else \
            (list(combinations(range(qubit_num), 2)) if isinstance(pairs, str) else [tuple(p) for p in pairs])
        self.feasible = basis_bits(qubit_num).sum(axis=1) == ones

    def initial(self):
        return dicke_state_circuit(self.qubit_num, self.ones)

    def apply(self, circuit, betas):
        for i, j in self.pairs:
            _xy(circuit, i, j, betas[0])

    def factors(self):
        return xy_factors(self.qubit_num, self.pairs)

class XYBlockMixer(Mixer):
    def __init__(self, blocks, qubit_num=None):
        """blocks: disjoint lists of qubits that cover all the qubits; one 1 per block"""
        blocks = [list(b) for b in blocks]
        qubits = sorted(q for b in blocks for q in b)
        n = len(qubits) if qubit_num is None else qubit_num
        if qubits != list(range(n)):
            raise ValueError("the blocks must be disjoint and cover all the qubits")
        super().__init__(n)
        self.blocks = blocks
        bits = basis_bits(n)
        self.feasible = np.all([bits[:, b].sum(axis=1) == 1 for b in blocks], axis=0)

    def initial(self):
        circuit = Qubit(self.qubit_num)
        for b in self.blocks:
            dicke_state_circuit(len(b), 1, circuit, b)
        return circuit

    def apply(self, circuit, betas):
        for b in self.blocks:
            for i, j in _ring(b):
                _xy(circuit, i, j, betas[0])

    def factors(self):
        return xy_factors(self.qubit_num, [pair for b in self.blocks for pair in _ring(b)])

class GroverMixer(Mixer):
    def __init__(self, qubit_num, feasible=None):
        """feasible: mask of 2^n booleans, indices or bitstrings (None: all the bitstrings)"""
        super().__init__(qubit_num)
        if feasible is not None:
            f = np.asarray(feasible)
            if f.dtype == bool:
                mask = f.copy()
            else:
                mask = np.zeros(2**qubit_num, dtype=bool)
                mask[[int(x, 2) if isinstance(x, str) else int(x) for x in feasible]] = True
            if len(mask) != 2**qubit_num or not mask.any():
                raise ValueError("the feasible set must be a non-empty subset of the bitstrings")
            self.feasible = mask
        self.index = None if feasible is None else np.flatnonzero(self.feasible)

    def initial(self):
        amplitude = np.ones(2**self.qubit_num, dtype=complex) if self.feasible is None else self.feasible.astype(complex)
        return Wavefunction(None, amplitude/np.linalg.norm(amplitude))

    def apply(self, circuit, betas):
        ctqw_complete(circuit, betas[0], self.index)

    def factors(self):
        return [Projection(0, np.asarray(self.initial().amplitude))]

class IndependentSetMixer(Mixer):
    def __init__(self, qubit_num, edges):
        super().__init__(qubit_num)
        self.neighbours = [sorted({b for a, b in edges if a == v} | {a for a, b in edges if b == v})
                           for v in range(qubit_num)]
        bits = basis_bits(qubit_num)
        self.feasible = np.all([bits[:, a] + bits[:, b] < 2 for a, b in edges], axis=0) if len(edges) else \
            np.ones(2**qubit_num, dtype=bool)

    def initial(self):
        return Qubit(self.qubit_num)

    def apply(self, circuit, betas):
        c, s = np.cos(betas[0]), -1j*np.sin(betas[0])
        for v, near in enumerate(self.neighbours):           # controls on |0>: X before and after
            for u in near:
                X(circuit, u)
            Unitary(circuit, [v], np.array([[c, s], [s, c]]), controls=near)
            for u in near:
                X(circuit, u)

    def factors(self):
        n, index, out = self.qubit_num, np.arange(2**self.qubit_num), []
        for v, near in enumerate(self.neighbours):
            free = np.all([(index & _bit(n, u)) == 0 for u in near], axis=0)*np.ones(2**n)
            out.append(Involution(0, index ^ _bit(n, v), weight=free, support=free))
        return out

MIXERS = ('x', 'multi_angle_x', 'warm_start', 'xy_ring', 'xy_complete', 'xy_blocks', 'grover', 'independent_set')

def build_mixer(name, qubit_num, **options):
    """options: ones (xy_ring, xy_complete), blocks (xy_blocks), relaxed and epsilon (warm_start), feasible (grover),
    edges (independent_set)"""
    if isinstance(name, Mixer):
        if options:
            raise TypeError(f"unknown options {sorted(options)}")
        if name.qubit_num != qubit_num:
            raise ValueError("the mixer and the cost have different numbers of qubits")
        return name
    if name in ('x', 'multi_angle_x'):
        return XMixer(qubit_num, name == 'multi_angle_x', **options)
    if name == 'warm_start':
        return WarmStartMixer(qubit_num, **options)
    if name in ('xy_ring', 'xy_complete'):
        return XYMixer(qubit_num, pairs=name[3:], **options)
    if name == 'xy_blocks':
        return XYBlockMixer(qubit_num=qubit_num, **options)
    if name == 'grover':
        return GroverMixer(qubit_num, **options)
    if name == 'independent_set':
        return IndependentSetMixer(qubit_num, **options)
    raise ValueError(f"the mixer must be one of {MIXERS}")
