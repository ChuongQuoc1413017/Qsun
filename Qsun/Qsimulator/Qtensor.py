# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tensor-network contraction simulator (Markov-Shi)
    every gate is a tensor and every wire segment an index; an amplitude <x|C|0> is the full contraction of the network
        closed boundary : one amplitude (all output wires fixed to x)
        open qubits     : a batch of 2^k correlated amplitudes in one contraction ("big batch")
        expectation     : <0|C^dagger P C|0>, only with the gates in the light cone of P (the others cancel), so shallow
                          circuits on hundreds of qubits are easy
    - a gate that is diagonal in a qubit (Z rotations, CP, the control of a CNOT) does not cut its wire: the tensors share
      the index (a hyperedge), which lowers the treewidth
    - contraction order: greedy, minimizing size(out) - size(A) - size(B), with randomized restarts (`trials`)
    - slicing: when an intermediate tensor would exceed max_size entries, indices are fixed to 0 and 1 and the slices are
      contracted one by one: memory goes down, the number of operations goes up (Schroedinger -> Feynman interpolation)
    cost: 2^W operations per pairwise contraction, W = number of indices involved (about the treewidth of the network);
    `plan()` reports the width, the operations and the number of slices before contracting anything

References: I. L. Markov and Y. Shi, SIAM J. Comput. 38, 963 (2008); J. Gray and S. Kourtis, Quantum 5, 410 (2021)
            (greedy and hyper-optimized orders); C. Huang et al., arXiv:2005.06787 (dynamic slicing);
            X. Xu et al., Science Bulletin 70, 4104 (2025), Section 2.3 (review)
"""
import heapq
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, bit_rows, count_rows, dense_matrix, gate_by_gate_sample

_PAULIS = {'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]]),
           'Z': np.diag([1, -1]).astype(complex)}

def gate_tensor(M, k):
    """(tensor, shared): axes on which M is block diagonal are kept once (shared[i] = True: input index = output index)
    the axes of the tensor are the output indices of all qubits, then the input indices of the qubits not shared"""
    index = np.arange(2**k)
    shared = []
    for i in range(k):
        bit = (index >> (k - 1 - i)) & 1
        shared.append(not np.any(np.abs(M[bit[:, None] != bit[None, :]]) > 1e-14))
    T = M.reshape([2]*(2*k))
    letters_in = [i if shared[i] else k + i for i in range(k)]
    return np.einsum(T, list(range(k)) + letters_in, list(range(k)) + [k + i for i in range(k) if not shared[i]]), shared

def build_network(gates, n):
    """tensors [(array, indices)] of C|0...0> and the index of every output wire
    gates: list of (qubits, matrix)"""
    zero = np.array([1, 0], dtype=complex)
    tensors = [(zero, (q,)) for q in range(n)]
    wire = list(range(n))
    fresh = n
    for qubits, M in gates:
        T, shared = gate_tensor(M, len(qubits))
        inputs = [wire[q] for q, s in zip(qubits, shared) if not s]
        for q, s in zip(qubits, shared):
            if not s:
                wire[q] = fresh
                fresh += 1
        tensors.append((T, tuple([wire[q] for q in qubits] + inputs)))
    return tensors, wire

def _fix(tensors, values):
    """fix indices to 0 / 1 (dict index -> bit)"""
    out = []
    for T, inds in tensors:
        if any(i in values for i in inds):
            T = T[tuple(values.get(i, slice(None)) for i in inds)]
            inds = tuple(i for i in inds if i not in values)
        out.append((T, inds))
    return out

def contract_pair(A, ia, B, ib, keep):
    """contraction of two tensors; the indices in `keep` stay (also when both tensors have them), the others are summed"""
    for T, inds, other in ((0, ia, ib), (1, ib, ia)):              # an index of one tensor only, not needed later
        lonely = [i for i in inds if i not in other and i not in keep]
        if lonely:
            axes = tuple(inds.index(i) for i in lonely)
            if T == 0:
                A, ia = A.sum(axis=axes), tuple(i for i in ia if i not in lonely)
            else:
                B, ib = B.sum(axis=axes), tuple(i for i in ib if i not in lonely)
    batch = [i for i in ia if i in ib and i in keep]
    summed = [i for i in ia if i in ib and i not in keep]
    left = [i for i in ia if i not in ib]
    right = [i for i in ib if i not in ia]
    a = A.transpose([ia.index(i) for i in batch + left + summed]).reshape(2**len(batch), 2**len(left), 2**len(summed))
    b = B.transpose([ib.index(i) for i in batch + summed + right]).reshape(2**len(batch), 2**len(summed), 2**len(right))
    out = tuple(batch + left + right)
    return (a @ b).reshape([2]*len(out)), out

def _order(inds, output, rng, temperature, max_width=np.inf):
    """greedy contraction order: list of pairs (i, j) in SSA form (every result is appended to the list), or None when an
    intermediate tensor has more than max_width indices"""
    alive = {i: frozenset(s) for i, s in enumerate(inds)}
    where = {}
    for i, s in alive.items():
        for x in s:
            where.setdefault(x, set()).add(i)
    heap, count = [], len(inds)
    def result(i, j):
        a, b = alive[i], alive[j]
        return frozenset(x for x in a | b if x in output or len(where[x] - {i, j}) > 0)
    def push(i, j):
        score = _pow2(len(result(i, j))) - _pow2(len(alive[i])) - _pow2(len(alive[j]))
        if temperature:
            score -= temperature*np.log(rng.random())*max(abs(score), 1)*(1 if rng.random() < 0.5 else -1)
        heapq.heappush(heap, (score, i, j))
    def neighbours(i, limit=12):
        near = set()
        for x in alive[i]:
            others = where[x] - {i}
            near.update(others if len(others) <= limit else sorted(others, key=lambda j: len(alive[j]))[:limit])
        return near
    for i in list(alive):
        for j in neighbours(i):
            if i < j:
                push(i, j)
    order = []
    while len(alive) > 1:
        while heap:
            _, i, j = heapq.heappop(heap)
            if i in alive and j in alive:
                break
        else:                                                      # disconnected parts: smallest tensors first
            i, j = sorted(alive, key=lambda t: len(alive[t]))[:2]
        s = result(i, j)
        if len(s) > max_width:
            return None
        order.append((i, j))
        for t in (i, j):
            for x in alive.pop(t):
                where[x].discard(t)
        alive[count] = s
        for x in s:
            where[x].add(count)
        for t in neighbours(count):
            push(t, count)
        count += 1
    return order

def _order_cost(inds, output, order, sliced=()):
    """(log2 of the largest intermediate, operations per slice, index sets) of a contraction order"""
    sets = [frozenset(s) - set(sliced) for s in inds]
    uses = {}
    for s in sets:
        for x in s:
            uses[x] = uses.get(x, 0) + 1
    width, operations = max((len(s) for s in sets), default=0), 0.0
    for i, j in order:
        a, b = sets[i], sets[j]
        for s in (a, b):
            for x in s:
                uses[x] -= 1
        out = frozenset(x for x in a | b if x in output or uses[x] > 0)
        for x in out:
            uses[x] += 1
        sets.append(out)
        width = max(width, len(out))
        operations += _pow2(len(a | b))
    return width, operations, sets

def _pow2(k):
    """2^k without overflow (only compared with other costs)"""
    return 2.0**min(k, 1000)

_MAX_SLICED = 40                                   # more sliced indices (2^40 contractions) are never feasible

def plan_contraction(inds, output=(), max_size=2**26, trials=8, seed=0):
    """contraction plan of a network given by the index tuples of its tensors
    returns dict(order, sliced, width, operations (all slices), slices, feasible)"""
    rng = np.random.default_rng(seed)
    output = frozenset(output)
    best = None
    limit = max(np.log2(max_size), len(output))
    for trial in range(max(1, trials)):
        order = _order(inds, output, rng, 0.0 if trial == 0 else 0.3, limit + _MAX_SLICED)
        if order is None:
            continue
        width, operations, _ = _order_cost(inds, output, order)
        if best is None or operations < best[1]:
            best = (order, operations, width)
    if best is None:                               # slicing one index lowers the width by at most one: not feasible
        return {'order': None, 'sliced': [], 'width': int(limit) + _MAX_SLICED + 1, 'operations': np.inf, 'slices': 1,
                'feasible': False}
    order, operations, width = best
    sliced = []
    while width > limit:
        _, _, sets = _order_cost(inds, output, order, sliced)
        candidates = set(max(sets, key=len)) - output
        if not candidates:
            break
        scored = [(_order_cost(inds, output, order, sliced + [x])[:2], x) for x in sorted(candidates)]
        (width, operations), x = min(scored, key=lambda s: (s[0][1], s[0][0]))
        sliced.append(x)
    return {'order': order, 'sliced': sliced, 'width': int(width), 'operations': operations*2.0**len(sliced), 'feasible': bool(width <= limit),
            'slices': 2**len(sliced)}

def contract_network(tensors, output=(), plan=None, **options):
    """contract a network [(array, indices)]; returns the tensor with its axes in the order of `output`"""
    output = tuple(output)
    if plan is None:
        plan = plan_contraction([inds for _, inds in tensors], output, **options)
    sliced = plan['sliced']
    total = 0
    for s in range(2**len(sliced)):
        part = _fix(tensors, {x: (s >> i) & 1 for i, x in enumerate(sliced)}) if sliced else list(tensors)
        uses = {}
        for _, inds in part:
            for x in inds:
                uses[x] = uses.get(x, 0) + 1
        for i, j in plan['order']:
            (A, ia), (B, ib) = part[i], part[j]
            for x in ia + ib:
                uses[x] -= 1
            keep = {x for x in ia + ib if x in output or uses[x] > 0}
            C, ic = contract_pair(A, ia, B, ib, keep)
            for x in ic:
                uses[x] += 1
            part[i] = part[j] = None                               # free the memory
            part.append((C, ic))
        T, inds = part[-1]
        lonely = tuple(k for k, x in enumerate(inds) if x not in output)
        if lonely:
            T, inds = T.sum(axis=lonely), tuple(x for x in inds if x in output)
        total = total + T.transpose([inds.index(x) for x in output])
    return total

class TensorNetworkSimulator(Simulator):
    """amplitudes, batches of amplitudes and Pauli expectations by tensor-network contraction (exact)
    max_size: largest intermediate tensor (entries, 16 bytes each) before slicing; trials: random greedy restarts"""
    method = 'tensor_network'
    native = ('amplitude', 'batch_amplitudes', 'expectation', 'sample (shallow circuits)')

    def __init__(self, n, max_size=2**26, trials=8, seed=0):
        super().__init__(n)
        self.max_size, self.trials, self.seed = max_size, trials, seed
        self.gates = []
        self._plans = {}
        self.last_plan = None

    def apply(self, entry):
        super().apply(entry)
        self.gates.append(dense_matrix(entry))
        self._plans = {}

    def _contract(self, gates, n, fixed, open_qubits, key):
        """amplitudes with the output bits `fixed` (dict qubit -> bit) and the listed open qubits"""
        tensors, wire = build_network(gates, n)
        tensors = _fix(tensors, {wire[q]: int(b) for q, b in fixed.items()})
        output = [wire[q] for q in open_qubits]
        if key not in self._plans:                                 # the order does not depend on the bits
            self._plans[key] = plan_contraction([i for _, i in tensors], output, self.max_size, self.trials, self.seed)
        self.last_plan = self._plans[key]
        if not self.last_plan['feasible']:
            raise MemoryError(f"the contraction needs tensors with 2^{self.last_plan['width']} or more entries > max_size = {self.max_size}")
        return contract_network(tensors, output, self.last_plan)

    def plan(self, pauli=None, open_qubits=()):
        """cost of one amplitude (or of <pauli>) without contracting: dict(width, operations, slices, ...)"""
        if pauli is None:
            tensors, wire = build_network(self.gates, self.n)
            output = [wire[q] for q in open_qubits]
            tensors = _fix(tensors, {wire[q]: 0 for q in range(self.n) if q not in set(open_qubits)})
        else:
            gates, m = self._light_cone(pauli)
            tensors, wire = build_network(gates, m)
            tensors, output = _fix(tensors, {w: 0 for w in wire}), []
        return plan_contraction([i for _, i in tensors], output, self.max_size, self.trials, self.seed)

    def amplitude(self, bits):
        """<x|psi> for one bitstring, or an array of amplitudes for several (one contraction each, same order)"""
        rows, single = bit_rows(bits, self.n)
        out = np.array([complex(self._contract(self.gates, self.n, dict(enumerate(row)), (), 'closed')) for row in rows])
        return out[0] if single else out

    def batch_amplitudes(self, pattern):
        """all amplitudes matching a pattern such as '01??0' in one contraction; the '?' qubits are open
        returns an array of 2^k amplitudes (first '?' = most significant bit)"""
        if len(pattern) != self.n or set(pattern) - set('01?'):
            raise ValueError("the pattern needs one character 0, 1 or ? per qubit")
        open_qubits = tuple(q for q, c in enumerate(pattern) if c == '?')
        fixed = {q: int(c) for q, c in enumerate(pattern) if c != '?'}
        return self._contract(self.gates, self.n, fixed, open_qubits, ('open', open_qubits)).reshape(-1)

    def _light_cone(self, pauli):
        """gates of C^dagger P C restricted to the light cone of P, on renumbered qubits"""
        pauli = pauli.upper()
        if len(pauli) != self.n or set(pauli) - set('IXYZ'):
            raise ValueError("the Pauli string needs one letter I, X, Y, Z per qubit")
        active = {q for q, c in enumerate(pauli) if c != 'I'}
        kept = []
        for qubits, M in reversed(self.gates):
            if active & set(qubits):
                active |= set(qubits)
                kept.append((qubits, M))
        order = {q: i for i, q in enumerate(sorted(active))}
        rename = lambda qubits: [order[q] for q in qubits]
        gates = [(rename(q), M) for q, M in reversed(kept)]
        gates += [([order[q]], _PAULIS[c]) for q, c in enumerate(pauli) if c != 'I']
        gates += [(rename(q), M.conj().T) for q, M in kept]
        return gates, len(order)

    def expectation(self, pauli):
        """<psi|P|psi>, contracting only the light cone of P"""
        gates, m = self._light_cone(pauli)
        if m == 0:
            return 1.0
        value = self._contract(gates, m, dict.fromkeys(range(m), 0), (), ('pauli', pauli.upper()))
        return float(np.real(value))

    def sample(self, shots, seed=None):
        """exact samples: from the state vector for small n, otherwise gate by gate (Bravyi, Gosset, Liu 2022)"""
        if self.n <= self.dense_limit:
            return super().sample(shots, seed)
        def batch(t, x, qubits):
            fixed = {q: int(b) for q, b in enumerate(x) if q not in qubits}
            return self._contract(self.gates[:t], self.n, fixed, tuple(qubits), ('prefix', t)).reshape(-1)
        return count_rows(gate_by_gate_sample(self.log, self.n, shots, batch, np.random.default_rng(seed)))
