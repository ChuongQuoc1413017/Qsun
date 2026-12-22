# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Feynman path-integral and hybrid Schroedinger-Feynman simulators
    FeynmanSimulator: <x|C|0> = sum over the paths 0 -> z_1 -> z_2 ... -> x of the product of the gate entries
        - a gate with one non-zero entry per column (diagonal, permutation, CNOT, Toffoli) does not branch; H, RX, RY
          branch in two
        - after the last gate that can change qubit q, its bit must be x_q: other paths are dropped at once
        - memory O(n * chunk + number of gates): paths are followed depth first in vectorized chunks, never merged
          (merging equal basis states is what the sparse simulator does)
        - time O(gates * 2^h), h = number of branching gates left after the pruning
    SchrodingerFeynmanSimulator: the qubits are cut into two halves A and B, each simulated with its own state vector;
        a gate across the cut is written as M = sum_r A_r (x) B_r (operator Schmidt decomposition) and the
        simulation branches over r:   |psi> = sum_paths |a_path> |b_path>
        - memory 2 * 2^(n/2) amplitudes per level of the recursion, instead of 2^n
        - time O(paths * gates * 2^(n/2)), paths = product of the Schmidt ranks across the cut (CNOT, CP: 2; SWAP: 4)
        - amplitudes are summed path by path; samples and expectations keep the two factors (2^(n/2) x paths)

References: R. P. Feynman, Rev. Mod. Phys. 20, 367 (1948); E. Bernstein and U. Vazirani, SIAM J. Comput. 26, 1411 (1997);
            S. Aaronson and L. Chen, CCC 2017 (hybrid algorithms); I. L. Markov et al., arXiv:1807.10749 (Rollright);
            K. Young, M. Scese, A. Ebnenasir, arXiv:2311.16505 (2023), Sections 4 and 5 (review)
"""
import numpy as np
from Qsun.Qsimulator.Qbase import (Simulator, apply_dense, bit_rows, count_rows, gate_by_gate_sample,
                                   monomial, set_bits, sub_index)
from Qsun.Qsimulator.Qgates_log import entry_matrix

"""
Feynman paths
"""
class FeynmanSimulator(Simulator):
    """sum over computational paths; chunk: number of paths followed together (memory)"""
    method = 'feynman'
    native = ('amplitude', 'sample (few shots)')

    def __init__(self, n, chunk=2**14, tol=1e-14):
        super().__init__(n)
        self.chunk, self.tol = chunk, tol
        self.gates = []
        self.paths = 0                             # paths that reached the end in the last call

    def apply(self, entry):
        super().apply(entry)
        qubits, M = entry_matrix(entry)
        if isinstance(M, tuple):
            self.gates.append((qubits, np.zeros(len(M[1]), int) + np.arange(len(M[1])), np.asarray(M[1]), None, []))
            return
        simple = monomial(M, self.tol)
        k = len(qubits)
        index = np.arange(2**k)
        changed = []                               # qubits whose bit can change
        for i, q in enumerate(qubits):
            bit = (index >> (k - 1 - i)) & 1
            if np.any(np.abs(M[bit[:, None] != bit[None, :]]) > self.tol):
                changed.append(q)
        if simple is not None:
            self.gates.append((qubits, simple[0], simple[1], None, changed))
        else:
            self.gates.append((qubits, None, None, M, changed))

    def _walk(self, gates, target=None):
        """follow every path from |0...0>; yields (bit rows, path amplitudes) at the end
        target: only the paths ending in this basis state (pruned as soon as a bit is final)"""
        final = [[] for _ in gates]                # qubits that no later gate changes
        if target is not None:
            seen = set()
            for t in range(len(gates) - 1, -1, -1):
                final[t] = [q for q in gates[t][4] if q not in seen]
                seen |= set(gates[t][4])
            if any(target[q] for q in range(self.n) if q not in seen):
                return
        stack = [(0, np.zeros((1, self.n), bool), np.ones(1, complex))]
        while stack:
            t, rows, amp = stack.pop()
            while t < len(gates):
                qubits, permutation, phase, M, _ = gates[t]
                sub = sub_index(rows, qubits)
                if M is None:
                    amp = amp*phase[sub]
                    set_bits(rows, qubits, permutation[sub])
                else:
                    columns = M[:, sub]
                    out, path = np.nonzero(np.abs(columns) > self.tol)
                    rows = rows[path]
                    amp = columns[out, path]*amp[path]
                    set_bits(rows, qubits, out)
                if final[t]:
                    good = np.all(rows[:, final[t]] == target[final[t]], axis=1)
                    if not good.all():
                        rows, amp = rows[good], amp[good]
                t += 1
                if len(rows) == 0:
                    break
                if len(rows) > self.chunk and t < len(gates):
                    half = len(rows)//2
                    stack.append((t, rows[half:].copy(), amp[half:]))
                    rows, amp = rows[:half].copy(), amp[:half]
            if len(rows):
                yield rows, amp

    def _amplitude(self, gates, row):
        total = 0j
        for rows, amp in self._walk(gates, np.asarray(row, bool)):
            total += amp.sum()
            self.paths += len(amp)
        return total

    def amplitude(self, bits):
        rows, single = bit_rows(bits, self.n)
        self.paths = 0
        out = np.array([self._amplitude(self.gates, row) for row in rows])
        return out[0] if single else out

    def statevector(self, max_qubits=24):
        if self.n > max_qubits:
            raise MemoryError(f"a state vector of {self.n} qubits needs 2^{self.n} amplitudes")
        psi = np.zeros(2**self.n, complex)
        for rows, amp in self._walk(self.gates):
            np.add.at(psi, sub_index(rows, range(self.n)), amp)
        return psi

    def sample(self, shots, seed=None):
        """exact samples: from the state vector for small n, otherwise gate by gate (amplitudes only)"""
        if self.n <= self.dense_limit:
            return super().sample(shots, seed)
        def batch(t, x, qubits):
            rows = np.repeat(x[None], 2**len(qubits), axis=0)
            set_bits(rows, qubits, np.arange(2**len(qubits)))
            return np.array([self._amplitude(self.gates[:t], row) for row in rows])
        return count_rows(gate_by_gate_sample(self.log, self.n, shots, batch, np.random.default_rng(seed)))

"""
Schroedinger-Feynman
"""
def split_gate(M, left, right, tol=1e-12):
    """operator Schmidt decomposition M = sum_r A_r (x) B_r; left, right: positions of the gate's qubits on each side
    M: matrix or ('diagonal', d); returns a list of (A_r, B_r) in the same form"""
    k = len(left) + len(right)
    a, b = 2**len(left), 2**len(right)
    if isinstance(M, tuple):
        R = np.asarray(M[1], dtype=complex).reshape([2]*k).transpose(list(left) + list(right)).reshape(a, b)
        shape = lambda v, d: ('diagonal', v)
    else:
        axes = list(left) + [k + i for i in left] + list(right) + [k + i for i in right]
        R = M.reshape([2]*(2*k)).transpose(axes).reshape(a*a, b*b)
        shape = lambda v, d: v.reshape(d, d)
    U, s, Vh = np.linalg.svd(R, full_matrices=False)
    keep = s > tol*s[0]
    return [(shape(U[:, r]*np.sqrt(s[r]), a), shape(Vh[r]*np.sqrt(s[r]), b)) for r in np.nonzero(keep)[0]]

class SchrodingerFeynmanSimulator(Simulator):
    """hybrid simulator with a cut between qubits cut-1 and cut (default: the cut with the smallest estimated time)
    max_factors: largest number of stored amplitudes for sample / expectation"""
    method = 'schrodinger_feynman'
    native = ('amplitude', 'sample', 'expectation')

    def __init__(self, n, cut=None, max_factors=2**27):
        super().__init__(n)
        if n < 2:
            raise ValueError("the Schroedinger-Feynman simulator needs at least 2 qubits")
        self.cut, self.max_factors = cut, max_factors
        self._prepared = None

    def apply(self, entry):
        super().apply(entry)
        self._prepared = None

    def _prepare(self):
        """(cut, steps): steps are ('A', qubits, M), ('B', qubits, M) or ('AB', qubits_a, qubits_b, terms)"""
        if self._prepared is not None:
            return self._prepared
        entries = [entry_matrix(e) for e in self.log]
        n = self.n
        def steps_of(cut):
            steps, log_paths = [], 0.0
            for qubits, M in entries:
                left = [i for i, q in enumerate(qubits) if q < cut]
                right = [i for i, q in enumerate(qubits) if q >= cut]
                if not right:
                    steps.append(('A', qubits, M))
                elif not left:
                    steps.append(('B', [q - cut for q in qubits], M))
                else:
                    key = (cut, tuple(left), M[1].tobytes() if isinstance(M, tuple) else M.tobytes(), len(qubits))
                    if key not in cache:
                        cache[key] = split_gate(M, left, right)
                    steps.append(('AB', [qubits[i] for i in left], [qubits[i] - cut for i in right], cache[key]))
                    log_paths += np.log2(len(cache[key]))
            return steps, log_paths
        cache = {}
        cuts = [self.cut] if self.cut is not None else [c for c in range(1, n) if max(c, n - c) <= max((n + 1)//2, min(n - 1, 26))]
        if any(not 0 < c < n for c in cuts):
            raise ValueError("the cut must be between 1 and n - 1")
        best = None
        for c in cuts:
            steps, log_paths = steps_of(c)
            cost = np.logaddexp2(c, n - c) + log_paths
            if best is None or cost < best[0]:
                best = (cost, c, steps, log_paths)
        self._prepared = best[1], best[2], best[3]
        return self._prepared

    @property
    def paths(self):
        """number of Schroedinger simulations (product of the Schmidt ranks across the cut)"""
        return int(round(2**self._prepare()[2]))

    def _leaves(self):
        """the pairs (state of A, state of B) of every path; common prefixes are simulated once"""
        cut, steps, _ = self._prepare()
        na, nb = cut, self.n - cut
        a, b = np.zeros(2**na, complex), np.zeros(2**nb, complex)
        a[0] = b[0] = 1
        stack = [(0, a, b)]
        while stack:
            t, a, b = stack.pop()
            while t < len(steps):
                step = steps[t]
                t += 1
                if step[0] == 'A':
                    a = apply_dense(a, na, step[1], step[2])
                elif step[0] == 'B':
                    b = apply_dense(b, nb, step[1], step[2])
                else:
                    for A, B in step[3][1:]:
                        stack.append((t, apply_dense(a, na, step[1], A), apply_dense(b, nb, step[2], B)))
                    A, B = step[3][0]
                    a, b = apply_dense(a, na, step[1], A), apply_dense(b, nb, step[2], B)
            yield a, b

    def amplitude(self, bits):
        rows, single = bit_rows(bits, self.n)
        cut = self._prepare()[0]
        ia, ib = sub_index(rows[:, :cut], range(cut)), sub_index(rows[:, cut:], range(self.n - cut))
        out = np.zeros(len(rows), complex)
        for a, b in self._leaves():
            out += a[ia]*b[ib]
        return out[0] if single else out

    def statevector(self, max_qubits=26):
        if self.n > max_qubits:
            raise MemoryError(f"a state vector of {self.n} qubits needs 2^{self.n} amplitudes")
        cut = self._prepare()[0]
        psi = np.zeros((2**cut, 2**(self.n - cut)), complex)
        for a, b in self._leaves():
            psi += np.outer(a, b)
        return psi.reshape(-1)

    def _factors(self):
        """|psi> = sum_r A[:, r] B[:, r], with at most min(2^cut, 2^(n - cut)) terms"""
        cut = self._prepare()[0]
        da, db = 2**cut, 2**(self.n - cut)
        size = min(self.paths, da, db)*(da + db)
        if size > self.max_factors:
            raise MemoryError(f"{self.paths} paths need {float(size):.3g} stored amplitudes > max_factors = {self.max_factors}")
        if self.paths > min(da, db):               # more paths than the Schmidt rank: add them to one da x db matrix
            psi = np.zeros((da, db), complex)
            for a, b in self._leaves():
                psi += np.outer(a, b)
            return (np.eye(da, dtype=complex), psi.T) if da <= db else (psi, np.eye(db, dtype=complex))
        leaves = list(self._leaves())
        return np.array([a for a, _ in leaves]).T, np.array([b for _, b in leaves]).T

    def expectation(self, pauli):
        """<psi|P|psi> = sum_{r,s} <a_r|P_A|a_s><b_r|P_B|b_s>"""
        pauli = pauli.upper()
        if len(pauli) != self.n or set(pauli) - set('IXYZ'):
            raise ValueError("the Pauli string needs one letter I, X, Y, Z per qubit")
        from Qsun.Qsimulator.Qtensor import _PAULIS
        cut = self._prepare()[0]
        grams = []
        for F, letters in zip(self._factors(), (pauli[:cut], pauli[cut:])):
            G = F
            for q, c in enumerate(letters):
                if c != 'I':
                    G = apply_dense(G, len(letters), [q], _PAULIS[c])
            grams.append(F.conj().T @ G)
        return float(np.real(np.sum(grams[0]*grams[1])))

    def sample(self, shots, seed=None):
        """exact samples: the bits of A from p(x_A) = <x_A|rho_A|x_A>, then the bits of B given x_A"""
        rng = np.random.default_rng(seed)
        cut = self._prepare()[0]
        A, B = self._factors()
        p = np.real(np.sum((A.conj() @ (B.conj().T @ B))*A, axis=1)).clip(0)
        values, counts = np.unique(rng.choice(len(p), shots, p=p/p.sum()), return_counts=True)
        states, totals = [], []
        for x, m in zip(values, counts):
            pb = np.abs(B @ A[x])**2
            ys, c = np.unique(rng.choice(len(pb), m, p=pb/pb.sum()), return_counts=True)
            states += [format(x, f'0{cut}b') + format(y, f'0{self.n - cut}b') for y in ys]
            totals += list(c)
        return states, np.array(totals, dtype=int)
