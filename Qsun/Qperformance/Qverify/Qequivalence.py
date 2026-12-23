# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Equivalence checking of two gate logs beyond the 2^n x 2^n unitary
    U = V up to a global phase  <=>  the miter W = V^dagger U is the identity up to a global phase
    rewriting        : the miter is simplified by the exact passes of Qsun.Qcompiler; an empty circuit is a proof
    stabilizer       : Clifford circuits, comparison of the images of X_j and Z_j: exact, polynomial, any number of qubits
    path_sum         : W|x> = 2^{-m} sum_y exp(2 pi i phi(x, y)) |f(x, y)>; the variables y are eliminated by rewriting
                       rules. All the variables gone: exact answer (yes or no); otherwise nothing is concluded
    decision_diagram : W is multiplied from the middle, E <- g E and E <- E h^dagger in proportion, so that E stays close to
                       the identity (n nodes) for similar circuits; exact, exponential in the worst case
    unitary_error    : how far two unitaries are: operator norm, diamond norm, process fidelity
    equivalence_auto : these methods in the order of their cost, a random-input test gives a fast 'no' (n <= 16)

References: M. Amy, QPL 2018, EPTCS 287, 1 (2019) (path sums and their rewriting rules);
            L. Burgholzer and R. Wille, IEEE TCAD 40, 1810 (2021) (alternating decision-diagram scheme, random stimuli);
            D. Aharonov, A. Kitaev, N. Nisan, STOC 1998 (diamond distance of two unitaries)
"""
import numpy as np
from Qsun.Qperformance.Qverify.Qresult import VerificationResult

class Undecided(ValueError):
    """the method cannot decide within its limits"""

def _logs(reference, implementation):
    if not (hasattr(reference, 'visual') and hasattr(implementation, 'visual')):
        raise ValueError("this method needs two circuits with a gate log")
    if reference.qubit_num != implementation.qubit_num:
        raise ValueError("the two circuits act on different numbers of qubits")
    return reference.qubit_num, [list(e) for e in reference.visual], [list(e) for e in implementation.visual]

def miter(reference, implementation):
    """(number of qubits, gate log of implementation^dagger reference)"""
    from Qsun.Qcompiler.Qgate_tools import inverse_entry
    n, a, b = _logs(reference, implementation)
    return n, a + [inverse_entry(e) for e in reversed(b)]

def equivalence_rewriting(reference, implementation, max_rounds=5):
    """proof of equivalence by simplification of the miter (accepted), otherwise Undecided is raised"""
    from Qsun.Qcompiler.Qpeephole import cancel_gates
    from Qsun.Qcompiler.Qphase_folding import fold_phases
    n, log = miter(reference, implementation)
    for _ in range(max_rounds):
        size = len(log)
        log = cancel_gates(fold_phases(cancel_gates(log), n))
        if not log:
            return VerificationResult(True, 'rewriting', 1.0)
        if len(log) >= size:
            break
    raise Undecided(f"{len(log)} gates of the miter are left")

def _clifford_deviation(log):
    """sum over the gates of the distance to the Clifford gate that the tableau uses instead"""
    from Qsun.Qcompiler.Qgate_tools import Gate
    total, seen = 0.0, {}
    for entry in log:
        g = Gate(entry)
        if g.name in ('RX', 'RY', 'RZ', 'P', 'CRX', 'CRY', 'CRZ', 'CP'):
            step = np.pi/2 if len(g.qubits) == 1 else np.pi
            x = float(np.real(g.extras[0]))
            total += abs(x - step*round(x/step))
        elif g.name == 'U' and g.matrix is not None and not isinstance(g.matrix, tuple):
            key = g.matrix.tobytes()
            if key not in seen:                    # images of the Pauli matrices: largest coefficient against 1, i, -1, -i
                M, worst = g.matrix, 0.0
                for name in ('X', 'Z'):
                    P = {'X': np.array([[0, 1], [1, 0]]), 'Z': np.diag([1, -1])}[name]
                    for j in range(len(g.qubits)):
                        full = np.kron(np.kron(np.eye(2**j), P), np.eye(2**(len(g.qubits) - 1 - j)))
                        image = M @ full @ M.conj().T
                        worst = max(worst, float(np.linalg.norm(image - _nearest_pauli(image))/np.sqrt(len(M))))
                seen[key] = worst
            total += seen[key]
    return total

def _nearest_pauli(M):
    """the Pauli matrix with a phase 1, i, -1 or -i with the largest overlap with M"""
    from Qsun.Qsimulator.Qpauli import pauli_decomposition, pauli_matrix
    x, z, alpha = pauli_decomposition(M, 1e-6)
    k = int(np.argmax(np.abs(alpha)))
    return 1j**int(round(np.angle(alpha[k])/(np.pi/2)))*pauli_matrix(x[k], z[k])

def equivalence_stabilizer(reference, implementation, zero_input=False, tolerance=1e-8):
    """exact decision for two Clifford circuits (estimate: fraction of equal generators)
    Updated on Wednesday Dec 23, 2026: undecided when rotations close to Clifford gates add up to more than the tolerance"""
    from Qsun.Qcompiler.Qclifford import clifford_tableau
    n, a, b = _logs(reference, implementation)
    try:
        if zero_input:                             # W|0> = |0> : W Z_j W^dagger is a product of Z with a + sign
            x, z, k = clifford_tableau(miter(reference, implementation)[1], n)
            good = ~x[n:].any(axis=1) & (k[n:] % 4 == 0)
        else:
            (x, z, k), (x2, z2, k2) = clifford_tableau(a, n), clifford_tableau(b, n)
            good = (x == x2).all(axis=1) & (z == z2).all(axis=1) & ((k - k2) % 4 == 0)
    except ValueError as error:
        raise Undecided(str(error))
    if _clifford_deviation(a) + _clifford_deviation(b) > tolerance:
        raise Undecided("small rotations next to Clifford gates add up to more than the tolerance")
    return VerificationResult(good.all(), 'stabilizer', good.mean(), generators=len(good))

def equivalence_decision_diagram(reference, implementation, tolerance=1e-8, max_nodes=200000, zero_input=False):
    """exact decision with matrix (or, for zero_input, vector) decision diagrams
    estimate: ||U - e^{i phi} V||_F/2^(n/2) (or the distance of the output states); details: process (state) fidelity
    Updated on Wednesday Dec 23, 2026: undecided when the rounding of the weights could change the verdict"""
    from Qsun.Qsimulator.Qdecision import DecisionDiagram
    from Qsun.Qsimulator.Qgates_log import entry_matrix
    n, a, b = _logs(reference, implementation)
    dd = DecisionDiagram(n)
    largest = 0
    def limit(edges):
        nonlocal largest
        if len(dd.level) > max_nodes:              # keep only the nodes in use
            size = sum(dd.size(e) for e in edges)
            if size > max_nodes//4 or len(edges) > 1:
                raise Undecided(f"the decision diagram has more than {max_nodes//4} nodes")
            edges = [dd.compact(edges[0])]
        return edges
    if zero_input:
        states = []
        for log in (a, b):
            e = dd.basis_state([0]*n)
            for entry in log:
                dd.cache.clear()                   # dd.lost must count the rounding of every product
                e = dd.multiply(dd.gate(*entry_matrix(entry)), e)
                if len(dd.level) > max_nodes:
                    raise Undecided(f"the decision diagram has more than {max_nodes} nodes")
            largest = max(largest, dd.size(e))
            states.append(e)
        fidelity = abs(dd.inner(*states))**2
        distance = dd.distance(*states)
    else:
        E = (1 + 0j, dd.identity[0])
        i = j = 0
        while i < len(a) or j < len(b):            # both circuits advance at the same relative speed
            dd.cache.clear()                       # dd.lost must count the rounding of every product
            if j >= len(b) or i < len(a) and i*len(b) <= j*len(a):
                E = dd.multiply(dd.gate(*entry_matrix(a[i])), E)
                i += 1
            else:
                qubits, M = entry_matrix(b[j])
                M = ('diagonal', np.conj(M[1])) if isinstance(M, tuple) else np.asarray(M).conj().T
                E = dd.multiply(E, dd.gate(qubits, M))
                j += 1
            E, = limit([E])
        largest = dd.size(E)
        fidelity = abs(dd.trace(E))**2
        distance = dd.distance(E, (1 + 0j, dd.identity[0]))
    if dd.lost > tolerance and distance <= tolerance + dd.lost:
        raise Undecided(f"the rounding of the weights of the decision diagram ({dd.lost:.1g}) is above the tolerance")
    return VerificationResult(distance <= tolerance, 'decision_diagram', distance, threshold=tolerance,
                              fidelity=float(fidelity), nodes=largest)

"""
path sums: a boolean polynomial is a set of monomials (XOR), a monomial is a bit mask of variables, 0 is the constant 1
a phase polynomial is a dictionary monomial -> coefficient modulo 1
"""
_EPS = 1e-9

def _bool_product(f, g):
    out = set()
    for a in f:
        for b in g:
            out ^= {a | b}
    return out

class _Phase(dict):
    """phase polynomial; lost: sum of the small coefficients that were dropped
    Created on Wednesday Dec 23, 2026: many small rotations were dropped one by one, and different circuits were accepted"""
    lost = 0.0

def _add_phase(phase, monomial, c):
    c = (phase.get(monomial, 0.0) + c) % 1.0
    if c < _EPS or c > 1 - _EPS:
        phase.pop(monomial, None)
        phase.lost += min(c, 1 - c)
    else:
        phase[monomial] = c

def _lift(f, c, times=0, limit=4096):
    """c * (value of the boolean polynomial f as 0 or 1) * (monomial `times`), modulo 1:
    a XOR b = a + b - 2ab, so the products of k monomials appear with c (-2)^(k-1)"""
    out = _Phase()
    for m in f:
        new = _Phase(out)
        new.lost = out.lost
        _add_phase(new, m | times, c)
        for p, v in out.items():
            _add_phase(new, p | m, -2*v)
        out = new
        if len(out) > limit:
            raise Undecided("the path sum has too many terms")
    return out

class PathSum:
    """path sum of a gate log on n qubits; variables 0..n-1 are the input bits (set to 0 for zero_input)"""
    def __init__(self, log, n, zero_input=False, max_terms=20000):
        from Qsun.Qcompiler.Qdecompose import decompose
        from Qsun.Qcompiler.Qgate_tools import Gate, axis_angle
        self.n, self.max_terms = n, max_terms
        self.out = [set() if zero_input else {1 << q} for q in range(n)]
        self.goal = [set(f) for f in self.out]
        self.phase = _Phase()
        self.fresh = n
        self.paths = set()
        try:
            gates = [e for entry in log for e in ([entry] if entry[-1] == 'CCX' else decompose([entry], max_qubits=5))]
        except ValueError as error:
            raise Undecided(str(error))
        for entry in gates:
            g = Gate(entry)
            q = g.qubits
            if g.name == 'CX':
                self.out[q[1]] = self.out[q[1]] ^ self.out[q[0]]
            elif g.name == 'CCX':
                self.out[q[2]] = self.out[q[2]] ^ _bool_product(self.out[q[0]], self.out[q[1]])
            else:
                axis = axis_angle(g.name, g.extras)
                if axis is None and g.name != 'H':
                    from Qsun.Qcompiler.Qgate_tools import one_qubit_gates
                    for e in one_qubit_gates(g.matrix, q[0]):
                        self._one_qubit(q[0], Gate(e), axis_angle)
                else:
                    self._one_qubit(q[0], g, axis_angle)
            if len(self.phase) > max_terms or max(map(len, self.out)) > max_terms:
                raise Undecided("the path sum has too many terms")
            if g.name == 'H':
                self.reduce()
        self.reduce()

    def _one_qubit(self, q, g, axis_angle):
        if g.name == 'X':
            self.out[q] = self.out[q] ^ {0}
            return
        if g.name == 'H':
            return self._hadamard(q)
        axis, angle = axis_angle(g.name, g.extras)
        if axis == 'Z':
            return self._z(q, angle)
        if axis == 'Y':                            # RY = S H RZ H S^dagger
            self._z(q, -np.pi/2)
        self._hadamard(q)
        self._z(q, angle)
        self._hadamard(q)
        if axis == 'Y':
            self._z(q, np.pi/2)

    def _add(self, terms):
        self.phase.lost += terms.lost
        for m, c in terms.items():
            _add_phase(self.phase, m, c)

    def _z(self, q, angle):
        self._add(_lift(self.out[q], angle/(2*np.pi)))

    def _hadamard(self, q):
        y = 1 << self.fresh
        self.fresh += 1
        self.paths.add(y)
        for m in self.out[q]:
            _add_phase(self.phase, m | y, 0.5)
        self.out[q] = {y}

    def _substitute(self, y, f):
        """variable y <- boolean polynomial f"""
        for q in range(self.n):
            with_y = {m for m in self.out[q] if m & y}
            if with_y:
                self.out[q] = (self.out[q] - with_y) ^ _bool_product({m & ~y for m in with_y}, f)
        for m in [m for m in self.phase if m & y]:
            c = self.phase.pop(m)
            self._add(_lift(f, c, m & ~y))
        self.paths.discard(y)

    def reduce(self):
        """apply the rules until none matches"""
        changed = True
        while changed:
            changed = False
            used = 0                               # variables of the outputs
            for f in self.out:
                for m in f:
                    used |= m
            inside = {y: {} for y in sorted(self.paths, reverse=True) if not y & used}
            if not inside:
                return
            free = sum(inside)
            for m, c in self.phase.items():        # terms that contain each of the other path variables
                rest = m & free
                while rest:
                    y = rest & -rest
                    inside[y][m & ~y] = c
                    rest ^= y
            for y, terms in inside.items():
                if not terms:                      # sum over a free variable
                    self.paths.discard(y)
                    changed = True
                    break
                single = terms.get(0, 0.0)
                others = {m for m, c in terms.items() if m}
                if any(abs(terms[m] - 0.5) > _EPS for m in others):
                    continue
                if abs(abs(single - 0.5) - 0.25) < _EPS:           # y/4 + y Q/2: sum = sqrt(2) exp(i pi/4) (-i)^Q
                    for m in [m for m in self.phase if m & y]:
                        del self.phase[m]
                    sign = 1 if single < 0.5 else -1
                    self._add(_lift(others, -0.25*sign))
                    self.paths.discard(y)
                    changed = True
                    break
                if min(single, abs(single - 0.5)) > _EPS:
                    continue
                Q = others | ({0} if single > 0.25 else set())     # y Q/2: sum = 2 [Q = 0], solve Q = 0 for a variable
                for v in sorted((m for m in others if m in self.paths), reverse=True):
                    rest = Q - {v}
                    if not any(m & v for m in rest) and len(rest) <= 12:
                        for m in [m for m in self.phase if m & y]:
                            del self.phase[m]
                        self.paths.discard(y)
                        self._substitute(v, rest)
                        changed = True
                        break
                if changed:
                    break
            if len(self.phase) > self.max_terms:
                raise Undecided("the path sum has too many terms")

    def is_identity(self, tolerance=1e-8):
        """True or False when every path variable is eliminated, else None (also when the only difference is a phase below
        1e-6: it can be rounding or a real small rotation, a numerical method has to decide)"""
        if self.paths:
            return None
        if self.out != self.goal:
            return False
        left = [min(c, 1 - c) for m, c in self.phase.items() if m]
        if 2*np.pi*self.phase.lost > tolerance and (not left or max(left) < 1e-6):
            return None
        return True if not left else (None if max(left) < 1e-6 else False)

def equivalence_path_sum(reference, implementation, zero_input=False, max_terms=20000, tolerance=1e-8):
    """symbolic decision for any number of qubits (best for Clifford+T, Toffoli and QFT-like circuits)"""
    n, log = miter(reference, implementation)
    answer = PathSum(log, n, zero_input, max_terms).is_identity(tolerance)
    if answer is None:
        raise Undecided("some path variables or very small phases are left")
    return VerificationResult(answer, 'path_sum', float(answer))

def unitary_error(U, V):
    """dict: operator_norm = min_phi ||U - e^{i phi} V||, diamond_norm = ||U.U^dagger - V.V^dagger||_diamond (0 to 2),
    process_fidelity, average_gate_fidelity"""
    from Qsun.Qcompiler.Qapproximate import phase_arc
    U, V = np.asarray(U, dtype=complex), np.asarray(V, dtype=complex)
    d = len(U)
    W = V.conj().T @ U
    arc = phase_arc(np.linalg.eigvals(W))
    f = min(float(abs(np.trace(W))**2/d**2), 1.0)
    return {'operator_norm': float(2*np.sin(arc/4)), 'diamond_norm': float(2*np.sin(arc/2)) if arc < np.pi else 2.0,
            'process_fidelity': f, 'average_gate_fidelity': (d*f + 1)/(d + 1)}

def equivalence_auto(reference, implementation, tolerance=1e-8, seed=None, zero_input=False, max_nodes=200000):
    """the cheapest method that decides; ValueError when none does. The verdict is exact within the numerical tolerance"""
    from Qsun.Qperformance.Qverify.Qcircuit_verify import circuit_equivalence
    n = _logs(reference, implementation)[0]
    small = 16 if zero_input else 8
    steps = [lambda: equivalence_stabilizer(reference, implementation, zero_input, tolerance),
             lambda: equivalence_rewriting(reference, implementation)]
    if n <= small:
        steps.append(lambda: circuit_equivalence(reference, implementation, method='unitary', tolerance=tolerance,
                                                 zero_input=zero_input))
    else:
        if n <= 16:                                # a different output is a proof that the circuits differ
            def stimuli():
                result = circuit_equivalence(reference, implementation, method='random', n_tests=3, tolerance=tolerance,
                                             seed=seed)
                if result.accepted:
                    raise Undecided("3 random inputs agree")
                return result
            steps.append(stimuli)
        steps += [lambda: equivalence_path_sum(reference, implementation, zero_input, tolerance=tolerance),
                  lambda: equivalence_decision_diagram(reference, implementation, tolerance, max_nodes, zero_input)]
    tried = []
    for step in steps:
        try:
            result = step()
        except Undecided as error:
            tried.append(str(error))
            continue
        result.details['tried'] = tried
        return result
    raise Undecided("no method can decide the equivalence: " + "; ".join(tried))
