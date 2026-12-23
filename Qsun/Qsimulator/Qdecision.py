# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Decision-diagram simulator (QuIDD / QMDD)
    a state vector is split recursively on its qubits:  |psi> = w0 |0>|psi_0> + w1 |1>|psi_1>
    every distinct (normalized) sub-vector is stored once as a node; an amplitude is the product of the edge weights
    along the path of its bits. Matrices are split into four blocks in the same way.
        size = number of nodes: n for product, GHZ and basis states, O(n) for W states, up to 2^n - 1 for a random state
        a gate costs about (nodes of the state) x (nodes of the gate) operations, with memoized recursions
    this exploits repeated structure rather than low entanglement: a uniform superposition over a structured set can have
    a large Schmidt rank and a small diagram. The size cannot be bounded well from the gate log (see `size`, `max_size`)
    - nodes are normalized (|w0|^2 + |w1|^2 = 1, first non-zero weight real and positive), so equal sub-vectors are found
      by hashing, and sampling reads |w0|^2 at every node
    - weights closer than `tol` are identified
    DecisionDiagram holds the node tables and is also used to check the equivalence of circuits (Qsun.Qperformance.Qverify)

References: G. F. Viamontes, I. L. Markov, J. P. Hayes, Quantum Inf. Process. 2, 347 (2003) (QuIDD);
            A. Zulehner and R. Wille, IEEE TCAD 38, 848 (2019) (DD-based simulation);
            S. Hillmich, I. L. Markov, R. Wille, DAC 2020 (sampling); L. Burgholzer and R. Wille, IEEE TCAD 40, 1810 (2021)
"""
import sys
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, bit_rows
from Qsun.Qsimulator.Qgates_log import entry_matrix

_ZERO = (0j, 0)                                    # an edge is (weight, node); node 0 is the terminal

class DecisionDiagram:
    """node tables for vectors (2 children) and matrices (4 children: blocks 00, 01, 10, 11) on n qubits"""
    def __init__(self, n, tol=1e-10):
        self.n, self.tol = n, tol
        self.lost = 0.0                            # sum of the changes of the weights by the rounding
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 20*n + 2000))        # the recursions go n levels deep
        self.clear()

    def clear(self):
        self.level, self.children, self.unique = [self.n], [()], {}
        self.values = {}
        self.cache = {}
        self.identity = [0]*(self.n + 1)
        for l in range(self.n - 1, -1, -1):
            below = (1 + 0j, self.identity[l + 1])
            self.identity[l] = self.node(l, (below, _ZERO, _ZERO, below))[1]

    def weight(self, w):
        """representative of all the weights within tol of w"""
        if abs(w) < self.tol:
            self.lost += abs(w)
            return 0j
        a, b = round(w.real/self.tol), round(w.imag/self.tol)
        found = self.values.get((a, b))
        if found is not None:
            self.lost += abs(found - w)
            return found
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                found = self.values.get((a + i, b + j))
                if found is not None and abs(found - w) < self.tol:
                    self.lost += abs(found - w)
                    return found
        w = complex(w)
        self.values[(a, b)] = w
        return w

    def node(self, level, edges):
        """normalized edge to the (unique) node with the given children"""
        self.lost += sum(abs(e[0]) for e in edges if abs(e[0]) < self.tol)
        weights = [e[0] if abs(e[0]) >= self.tol else 0j for e in edges]
        if not any(weights):
            return _ZERO
        if len(edges) == 2:
            scale = abs(complex(abs(weights[0]), abs(weights[1])))
            first = weights[0] or weights[1]
            scale = scale*first/abs(first)
        else:
            largest = max(abs(w) for w in weights)
            scale = next(w for w in weights if abs(w) > largest*(1 - 1e-7))
        edges = tuple((self.weight(w/scale), e[1]) if w else _ZERO for w, e in zip(weights, edges))
        edges = tuple(e if e[0] else _ZERO for e in edges)
        key = (level, edges)
        index = self.unique.get(key)
        if index is None:
            index = len(self.level)
            self.level.append(level)
            self.children.append(edges)
            self.unique[key] = index
        return scale, index

    # ---- construction
    def basis_state(self, bits):
        edge = (1 + 0j, 0)
        for l in range(self.n - 1, -1, -1):
            edge = self.node(l, (_ZERO, edge) if bits[l] else (edge, _ZERO))
        return edge

    def gate(self, qubits, M):
        """matrix diagram of a gate (identity on the other qubits); M: matrix, or ('diagonal', d)"""
        diagonal = isinstance(M, tuple)
        k = len(qubits)
        T = np.asarray(M[1] if diagonal else M, dtype=complex)
        order = list(np.argsort(qubits))
        T = T.reshape([2]*k).transpose(order) if diagonal else \
            T.reshape([2]*(2*k)).transpose([a for i in order for a in (i, k + i)])        # axes r0, c0, r1, c1, ...
        targets = set(qubits)
        memo = {}
        def build(l, block):
            if l == self.n:
                return (complex(block), 0)
            key = (l, block.tobytes())
            if key in memo:
                return memo[key]
            if l not in targets:
                e = build(l + 1, block)
                out = self.node(l, (e, _ZERO, _ZERO, e))
            elif diagonal:
                out = self.node(l, (build(l + 1, block[0]), _ZERO, _ZERO, build(l + 1, block[1])))
            else:
                out = self.node(l, tuple(build(l + 1, block[r, c]) if np.any(block[r, c]) else _ZERO
                                         for r in (0, 1) for c in (0, 1)))
            memo[key] = out
            return out
        return build(0, np.ascontiguousarray(T))

    # ---- operations (memoized on nodes, weights factored out)
    def add(self, e, f):
        if not e[0]:
            return f
        if not f[0]:
            return e
        if e[1] == f[1]:
            w = e[0] + f[0]
            return (w, e[1]) if abs(w) >= self.tol else _ZERO
        if e[1] > f[1]:
            e, f = f, e
        ratio = self.weight(f[0]/e[0])
        if not ratio:
            return e
        key = ('+', e[1], f[1], ratio)
        out = self.cache.get(key)
        if out is None:
            out = self.node(self.level[e[1]], tuple(self.add(a, (ratio*b[0], b[1]) if b[0] else _ZERO)
                                                    for a, b in zip(self.children[e[1]], self.children[f[1]])))
            self.cache[key] = out
        return (e[0]*out[0], out[1]) if out[0] else _ZERO

    def multiply(self, A, B):
        """matrix x vector, or matrix x matrix"""
        if not A[0] or not B[0]:
            return _ZERO
        w = A[0]*B[0]
        l = self.level[A[1]]
        if A[1] == self.identity[l]:
            return (w, B[1])
        if B[1] == self.identity[l]:
            return (w, A[1])
        key = ('*', A[1], B[1])
        out = self.cache.get(key)
        if out is None:
            a, b = self.children[A[1]], self.children[B[1]]
            m = self.multiply
            if len(b) == 2:
                out = self.node(l, (self.add(m(a[0], b[0]), m(a[1], b[1])), self.add(m(a[2], b[0]), m(a[3], b[1]))))
            else:
                out = self.node(l, (self.add(m(a[0], b[0]), m(a[1], b[2])), self.add(m(a[0], b[1]), m(a[1], b[3])),
                                    self.add(m(a[2], b[0]), m(a[3], b[2])), self.add(m(a[2], b[1]), m(a[3], b[3]))))
            self.cache[key] = out
        return (w*out[0], out[1]) if out[0] else _ZERO

    def inner(self, e, f):
        """<e|f> of two vectors"""
        if not e[0] or not f[0]:
            return 0j
        w = e[0].conjugate()*f[0]
        if e[1] == f[1]:                           # nodes have unit norm
            return w
        key = ('.', e[1], f[1])
        out = self.cache.get(key)
        if out is None:
            out = sum(self.inner(a, b) for a, b in zip(self.children[e[1]], self.children[f[1]]))
            self.cache[key] = out
        return w*out

    def trace(self, A):
        """tr(A)/2^n of a matrix"""
        if not A[0]:
            return 0j
        if A[1] == 0:
            return A[0]
        key = ('t', A[1])
        out = self.cache.get(key)
        if out is None:
            c = self.children[A[1]]
            out = (self.trace(c[0]) + self.trace(c[3]))/2
            self.cache[key] = out
        return A[0]*out

    def distance(self, e, f):
        """min over phi of ||e - e^{i phi} f|| for two vectors, or of the Frobenius norm / 2^(n/2) for two matrices
        (the difference is a diagram: no cancellation error, contrary to 2 - 2|<e|f>|)"""
        matrix = len(self.children[e[1]]) == 4
        memo = {0: 1.0}
        def norm2(i):                              # squared norm of a node
            if i not in memo:
                memo[i] = sum(abs(w)**2*norm2(j) for w, j in self.children[i] if w)/(2 if matrix else 1)
            return memo[i]
        overlap = self.trace(self.multiply(self.adjoint(f), e)) if matrix else self.inner(f, e)
        phase = overlap/abs(overlap) if abs(overlap) > 0 else 1.0
        w, i = self.add(e, (-phase*f[0], f[1]))
        return float(abs(w)*np.sqrt(norm2(i))) if w else 0.0

    def adjoint(self, A):
        """conjugate transpose of a matrix"""
        if not A[0] or A[1] == 0:
            return (A[0].conjugate(), A[1])
        key = ('h', A[1])
        out = self.cache.get(key)
        if out is None:
            a = self.children[A[1]]
            out = self.node(self.level[A[1]], tuple(self.adjoint(a[i]) for i in (0, 2, 1, 3)))
            self.cache[key] = out
        return (A[0].conjugate()*out[0], out[1])

    def size(self, e):
        """number of nodes of a diagram (without the terminal)"""
        seen, stack = set(), [e[1]]
        while stack:
            i = stack.pop()
            if i and i not in seen:
                seen.add(i)
                stack.extend(c[1] for c in self.children[i] if c[0])
        return len(seen)

    def compact(self, e):
        """drop every node that the edge e does not use; returns e in the new tables"""
        level, children = self.level, self.children
        self.clear()
        memo = {}
        if e[1] == 0:
            return e
        def copy_edge(i):
            if i == 0:
                return (1 + 0j, 0)
            if i not in memo:
                edges = []
                for w, j in children[i]:
                    if w:
                        s, new = copy_edge(j)
                        edges.append((w*s, new))
                    else:
                        edges.append(_ZERO)
                memo[i] = self.node(level[i], tuple(edges))
            return memo[i]
        s, new = copy_edge(e[1])
        return (e[0]*s, new)

class DecisionDiagramSimulator(Simulator):
    """state vector stored as a decision diagram; table_limit: nodes kept before the unused ones are dropped"""
    method = 'decision_diagram'
    native = ('amplitude', 'sample', 'expectation')

    def __init__(self, n, tol=1e-10, table_limit=200000):
        super().__init__(n)
        self.dd = DecisionDiagram(n, tol)
        self.table_limit = table_limit
        self.state = self.dd.basis_state([0]*n)
        self.max_size = n

    @property
    def size(self):
        """number of nodes of the state"""
        return self.dd.size(self.state)

    def apply(self, entry):
        super().apply(entry)
        qubits, M = entry_matrix(entry)
        self.state = self.dd.multiply(self.dd.gate(qubits, M), self.state)
        if len(self.dd.level) > self.table_limit or len(self.dd.cache) > 5*self.table_limit:
            self.state = self.dd.compact(self.state)
            self.max_size = max(self.max_size, len(self.dd.level) - 1 - self.n)
            self.table_limit = max(self.table_limit, 4*len(self.dd.level))

    def norm(self):
        return abs(self.state[0])

    def amplitude(self, bits):
        rows, single = bit_rows(bits, self.n)
        out = np.empty(len(rows), complex)
        for r, row in enumerate(rows):
            w, i = self.state
            for b in row:
                e = self.dd.children[i][int(b)]
                w, i = w*e[0], e[1]
                if not e[0]:
                    break
            out[r] = w
        return out[0] if single else out

    def statevector(self, max_qubits=24):
        if self.n > max_qubits:
            raise MemoryError(f"a state vector of {self.n} qubits needs 2^{self.n} amplitudes")
        memo = {0: np.ones(1, complex)}
        def expand(i):
            if i not in memo:
                half = 2**(self.n - self.dd.level[i] - 1)
                memo[i] = np.concatenate([w*expand(j) if w else np.zeros(half, complex) for w, j in self.dd.children[i]])
            return memo[i]
        psi = self.state[0]*expand(self.state[1])
        return psi/np.linalg.norm(psi)

    def expectation(self, pauli):
        """<psi|P|psi> for a Pauli string such as 'XZIY' (qubit 0 first)"""
        pauli = pauli.upper()
        if len(pauli) != self.n or set(pauli) - set('IXYZ'):
            raise ValueError("the Pauli string needs one letter I, X, Y, Z per qubit")
        edge = (1 + 0j, 0)
        for l in range(self.n - 1, -1, -1):
            minus = (-edge[0], edge[1])
            children = {'I': (edge, _ZERO, _ZERO, edge), 'Z': (edge, _ZERO, _ZERO, minus), 'X': (_ZERO, edge, edge, _ZERO),
                        'Y': (_ZERO, (-1j*edge[0], edge[1]), (1j*edge[0], edge[1]), _ZERO)}[pauli[l]]
            edge = self.dd.node(l, children)
        value = self.dd.inner(self.state, self.dd.multiply(edge, self.state))
        return float(value.real/self.norm()**2)

    def sample(self, shots, seed=None):
        """exact samples: the shots are split between the two children of every node (binomial), O(n) per outcome"""
        rng = np.random.default_rng(seed)
        states, counts = [], []
        stack = [(self.state[1], '', shots)] if shots else []
        while stack:
            i, prefix, m = stack.pop()
            if i == 0:
                states.append(prefix)
                counts.append(m)
                continue
            (w0, a), (w1, b) = self.dd.children[i]
            p = abs(w0)**2/(abs(w0)**2 + abs(w1)**2)
            zeros = int(rng.binomial(m, min(p, 1.0)))
            if m - zeros:
                stack.append((b, prefix + '1', m - zeros))
            if zeros:
                stack.append((a, prefix + '0', zeros))
        return states, np.array(counts, dtype=int)
