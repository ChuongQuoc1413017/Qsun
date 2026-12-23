# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Approximate compilation
errors are operator norms without the global phase, min_phi ||U - e^{i phi} V||. For a unitary W = U^dagger V whose
eigenphases lie in an arc of length L this is 2 sin(L/4); the errors of successive gates add up at most
(triangle inequality), so every pass returns a rigorous bound
    drop_small_gates       : remove the gates closest to the identity while the total error is <= epsilon
    approximate_one_qubit  : Clifford+T word within epsilon of a one-qubit gate. The words are enumerated in normal form
                             (T | 1)(HT | SHT)* C, which is unique for every Clifford+T unitary, and pairs of words are
                             matched (meet in the middle), so the T count is the smallest one for T <= 27; beyond
                             that precision Qgridsynth is used: about 3 log2(1/epsilon) T gates per Z rotation, and at
                             most three rotations (Euler angles) for a general gate
                             Updated on Tuesday Dec 22, 2026: before, the Solovay-Kitaev recursion (about 500 T gates
                             instead of 42 for a Z rotation at 1e-4)
    clifford_t             : all the arbitrary rotations of a circuit with this synthesis
    compile_unitary, compile_state : variational search for a circuit with few CNOTs, maximizing
                             |tr(U^dagger V)|^2/4^n (or |<psi|V|0>|^2); every one-qubit gate is set to its exact
                             optimum (polar decomposition of its environment), CNOTs are added one by one (beam search)

References: M. A. Nielsen and I. L. Chuang, Section 4.5.3 (errors add); K. Matsumoto and K. Amano, arXiv:0806.3834 (2008)
            (normal form); N. J. Ross and P. Selinger, Quantum Inf. Comput. 16, 901 (2016) (Z rotations);
            S. Khatri et al., Quantum 3, 140 (2019) (cost |tr(U^dagger V)|^2);
            M. G. Davis et al., IEEE QCE (2020) (QSearch: circuits grown by CNOTs)
"""
import numpy as np
from Qsun.Qcompiler.Qgate_tools import (Gate, axis_angle, axis_gate, clifford_words, entry_info, one_qubit_gates,
                                         rotation_cost)
from Qsun.Qcompiler.Qgridsynth import approximate_rz
from Qsun.Qqasm import zyz_angles

def phase_arc(eigenvalues):
    """length of the shortest arc of the unit circle that contains the eigenvalues"""
    a = np.sort(np.angle(eigenvalues))
    gaps = np.append(np.diff(a), 2*np.pi - (a[-1] - a[0]))
    return max(2*np.pi - gaps.max(), 0.0)

def distance_to_identity(M):
    """min_phi ||M - e^{i phi} I|| of a unitary matrix or of a ('diagonal', d) gate"""
    values = M[1] if isinstance(M, tuple) else np.linalg.eigvals(M)
    return float(2*np.sin(phase_arc(values)/4))

def drop_small_gates(log, epsilon):
    """(new log, error bound <= epsilon): the smallest gates are removed first"""
    gates = [Gate(e) for e in log]
    norms = np.array([distance_to_identity(g.matrix) if g.matrix is not None and len(g.qubits) <= 3 else 2.0 for g in gates])
    order = np.argsort(norms, kind='stable')
    n_drop = int(np.searchsorted(np.cumsum(norms[order]), epsilon, side='right'))
    dropped = set(order[:n_drop].tolist())
    return [g.entry for i, g in enumerate(gates) if i not in dropped], float(norms[order[:n_drop]].sum())

"""
Clifford+T approximation of one-qubit gates
"""
_LEFT_T, _RIGHT_T = 15, 12
_DATABASE = {}

def _quaternion(U):
    """real unit vectors q of U/sqrt(det U) = q0 I - i (q1 X + q2 Y + q3 Z): ||q - p|| is the operator-norm distance"""
    U = np.asarray(U)
    phase = np.sqrt(U[..., 0, 0]*U[..., 1, 1] - U[..., 0, 1]*U[..., 1, 0])
    a, b = U[..., 0, 0]/phase, U[..., 1, 0]/phase
    return np.stack([a.real, -b.imag, b.real, -a.imag], axis=-1)

def _multiply(p, q):
    """quaternion product (broadcast), same order as the matrix product"""
    p0, p1, p2, p3 = np.moveaxis(p, -1, 0)
    q0, q1, q2, q3 = np.moveaxis(q, -1, 0)
    return np.stack([p0*q0 - p1*q1 - p2*q2 - p3*q3, p0*q1 + p1*q0 + p2*q3 - p3*q2,
                     p0*q2 - p1*q3 + p2*q0 + p3*q1, p0*q3 + p1*q2 - p2*q1 + p3*q0], axis=-1)

def _level(t):
    """quaternions of the 3 2^(t-1) normal forms with t T gates and no final Clifford gate; the index of a word is
    lead*2^m + (bits of the syllables, 0: HT, 1: SHT)"""
    if ('level', t) not in _DATABASE:
        if t == 0:
            _DATABASE['level', 0] = np.array([[1.0, 0, 0, 0]])
        else:
            h, s, tt = (_quaternion(entry_info([0, g])[2]) for g in 'HST')
            syllable = np.stack([_multiply(h, tt), _multiply(s, _multiply(h, tt))])
            def words(m):
                q = np.array([[1.0, 0, 0, 0]])
                for _ in range(m):
                    q = _multiply(q[:, None], syllable[None]).reshape(-1, 4)
                return q
            _DATABASE['level', t] = np.concatenate([words(t), _multiply(tt[None], words(t - 1))])
    return _DATABASE['level', t]

def _word(t, index):
    """matrix-product word (leftmost factor first) of an element of _level(t)"""
    m, lead = (t, []) if index < 2**t else (t - 1, ['T'])
    bits = index if index < 2**t else index - 2**t
    out = lead
    for i in range(m - 1, -1, -1):
        out = out + (['S', 'H', 'T'] if bits >> i & 1 else ['H', 'T'])
    return out

def _right_table(t):
    """(+-quaternions of all the words with t T gates and a final Clifford gate, sorted by the first component, index)"""
    if ('right', t) not in _DATABASE:
        cliffords = _quaternion(np.stack([_product(w) for w in _clifford_list()]))
        q = _multiply(_level(t)[:, None], cliffords[None]).reshape(-1, 4)
        q = np.concatenate([q, -q])
        order = np.argsort(q[:, 0])
        _DATABASE['right', t] = (q[order], order % (len(q)//2))
    return _DATABASE['right', t]

def _clifford_list():
    return list(clifford_words().values())

def _product(word):
    U = np.eye(2, dtype=complex)
    for g in word:
        U = entry_info([0] + list(g))[2] @ U
    return U

def _search(target, left_t, right_t, chunk=2**20):
    """closest product (left word)(right word) to the unit quaternion: (distance, left index, right index)"""
    left = _level(left_t)
    table, index = _right_table(right_t)
    wanted = _multiply(left*np.array([1, -1, -1, -1]), target[None])               # left^dagger target
    guess = np.searchsorted(table[:, 0], wanted[:, 0]).clip(0, len(table) - 1)
    d0 = np.linalg.norm(table[guess] - wanted, axis=1)
    radius = float(d0.min())
    for r in (radius/64, radius/8, radius):        # windows of the sorted component, enlarged until they are sufficient
        lo = np.searchsorted(table[:, 0], wanted[:, 0] - r)
        hi = np.searchsorted(table[:, 0], wanted[:, 0] + r, side='right')
        best = (np.inf, 0, 0)
        ends = np.cumsum(hi - lo)
        start = 0
        while start < len(left):
            stop = max(int(np.searchsorted(ends, (ends[start - 1] if start else 0) + chunk, side='right')), start + 1)
            counts = (hi - lo)[start:stop]
            if counts.sum():
                rows = np.repeat(np.arange(start, stop), counts)
                offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
                j = lo[rows] + offset
                overlap = np.einsum('ij,ij->i', table[j], wanted[rows])
                k = int(np.argmax(overlap))
                distance = float(np.linalg.norm(table[j[k]] - wanted[rows[k]]))
                if distance < best[0]:
                    best = (distance, int(rows[k]), int(index[j[k]]))
            start = stop
        if best[0] <= r:                           # everything closer than r was inside the window
            return best
    return best

def _database_word(U, epsilon):
    """(gate list, error) of the word with the fewest T gates within epsilon, or the closest word found"""
    target = _quaternion(U)
    best = (np.inf, [], 0)
    cliffords = _clifford_list()
    for t in range(_LEFT_T + _RIGHT_T + 1):
        right_t = min(t, _RIGHT_T)
        distance, i, j = _search(target, t - right_t, right_t)
        if distance < best[0]:
            factors = _word(t - right_t, i) + _word(right_t, j//24)               # leftmost = applied last
            best = (distance, [list(g) for g in cliffords[j % 24]] + [[g] for g in factors[::-1]], t)
        if best[0] <= epsilon:
            break
    return best[1], best[0]

def _word_distance(U, V):
    p, q = _quaternion(U), _quaternion(V)
    return float(min(np.linalg.norm(p - q), np.linalg.norm(p + q)))

def _euler_angles(U):
    """angles of U = RZ(a) H RZ(b) H RZ(c) (up to a phase), nearest multiples of pi/4, and which ones are exact"""
    theta, phi, lam, _ = zyz_angles(U)                       # RZ(phi) RY(theta) RZ(lam), RY(b) = S H RZ(b) H S^dagger
    angles = [lam - np.pi/2, theta, phi + np.pi/2]
    if abs(np.sin(theta/2)) < 1e-15:                         # diagonal gate
        angles = [lam + phi]
    steps = [int(round(a/(np.pi/4))) for a in angles]
    return angles, steps, [abs(a - k*np.pi/4) < 1e-14 for a, k in zip(angles, steps)]

def _euler_word(U, epsilon):
    """word of U = RZ(a) H RZ(b) H RZ(c) (up to a phase): the angles that are multiples of pi/4 are exact"""
    angles, steps, exact = _euler_angles(U)
    share = 0.999*epsilon/max(exact.count(False), 1)
    out = []
    for i, (a, k, e) in enumerate(zip(angles, steps, exact)):
        k = k % 8
        out += [['Z']]*(k//4) + [['S']]*(k//2 % 2) + [['T']]*(k % 2) if e else approximate_rz(a, share)
        out += [['H']] if i < len(angles) - 1 else []
    return out

def approximate_one_qubit(U, epsilon=1e-2, qubit=0):
    """(gate list, error): Clifford+T gates (H, S, T, Paulis and inverses) with min_phi ||U - e^{i phi} V|| <= epsilon
    Updated on Tuesday Dec 22, 2026: a rotation about X, Y or Z with epsilon < 0.02 uses approximate_rz directly: about 3 %
    more T gates than the search for the shortest word, which took several seconds for every gate"""
    U = np.asarray(U, dtype=complex)
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if U.shape != (2, 2) or not np.allclose(U @ U.conj().T, np.eye(2), rtol=0, atol=1e-8):
        raise ValueError("a 2 x 2 unitary matrix is needed")
    if epsilon < 1e-13:
        raise ValueError("epsilon must be at least 1e-13 (double precision)")
    search = epsilon >= 0.02 or epsilon >= 5e-4 and _euler_angles(U)[2].count(False) > 1
    word, error = _database_word(U, epsilon) if search else ([], np.inf)
    if error > epsilon:
        word = _euler_word(U, epsilon)
        error = _word_distance(U, _product(word))
    if error > epsilon:
        raise ValueError(f"precision {epsilon} not reached: the best error is {error:.2e}")
    return [[qubit] + list(g) for g in word], error

def clifford_t(log, epsilon):
    """(new log, error bound): the arbitrary one-qubit rotations of a circuit of CNOTs and one-qubit gates are replaced by
    Clifford+T words; the budget epsilon is shared equally"""
    gates = [Gate(e) for e in log]
    todo = [rotation_cost(g)[1] > 0 for g in gates]
    if any(t and len(g.qubits) > 1 for t, g in zip(todo, gates)):
        raise ValueError("decompose the circuit into CNOTs and one-qubit gates first")
    out, bound, left, seen = [], 0.0, sum(todo), {}
    for g, t in zip(gates, todo):
        if not t:
            out.append(g.entry)
            continue
        share = max(epsilon - bound, 1e-12)/left   # what the previous gates did not use is shared again
        left -= 1
        key = g.matrix.tobytes()
        if key not in seen or seen[key][1] > share:
            seen[key] = approximate_one_qubit(g.matrix, share)
        word, error = seen[key]
        out += [[g.qubits[0]] + list(e[1:]) for e in word]
        bound += error
    return out, bound

def expand_rotations(log):
    """RX, RY, RZ and sqrt(X) by multiples of pi/4 written with H and phase gates (S, T, Z, and P(angle) for the inverses):
    RX = H RZ H, RY = S RX S^dagger (up to a global phase; same number of T gates)
    Created on Wednesday Dec 23, 2026: compile_circuit left these rotations in the basis 'clifford+t', and the gates given
    as a matrix that are exact products of Clifford and T gates"""
    out = []
    for entry in log:
        g = Gate(entry)
        if g.name == 'U' and len(g.qubits) == 1:
            out += expand_rotations(one_qubit_gates(g.matrix, g.qubits[0]))
            continue
        if g.name not in ('RX', 'RY', 'RZ', 'XS'):
            out.append(entry)
            continue
        axis, angle = axis_angle(g.name, g.extras)
        q = g.qubits[0]
        core = axis_gate('Z', angle, q)
        if axis != 'Z' and core:
            core = [[q, 'H']] + core + [[q, 'H']]
        if axis == 'Y' and core:
            core = [[q, 'P', -np.pi/2]] + core + [[q, 'S']]
        out += core
    return out

"""
variational compilation
"""
_CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

def _sweep(target, gates, n, sweeps, tol):
    """alternating optimization of the one-qubit gates; target: 2^n x m matrix T, objective |tr(T^dagger V E)| with E the
    first m columns of the identity. gates: list of [qubit, 2x2 matrix] and [control, target, None]"""
    from Qsun.Qsimulator.Qbase import apply_dense
    m = target.shape[1]
    old = -1.0
    def environment(L, R, q):
        shape = (2**q, 2, -1)
        return np.einsum('iaj,ibj->ab', L.reshape(shape).conj(), R.reshape(shape))
    for _ in range(sweeps):
        R = np.eye(2**n, m, dtype=complex)         # L[k]: target pulled back through the gates after k
        L = [target]
        for g in reversed(gates):
            M = _CX if len(g) == 3 else g[1].conj().T
            L.append(apply_dense(L[-1], n, g[:2] if len(g) == 3 else [g[0]], M))
        L = L[::-1]
        value = 0.0
        for k, g in enumerate(gates):
            if len(g) == 2:
                E = environment(L[k + 1], R, g[0])                                # objective |sum_ab E_ab M_ab|
                A, s, B = np.linalg.svd(E.conj())
                g[1] = A @ B
                value = float(s.sum())/m
                R = apply_dense(R, n, [g[0]], g[1])
            else:
                R = apply_dense(R, n, g[:2], _CX)
        if value - old < tol:
            break
        old = value
    return value

def _variational(target, n, epsilon, pairs, max_cnots, sweeps, restarts, seed, beam):
    rng = np.random.default_rng(seed)
    pairs = [tuple(p) for p in (pairs or [(a, b) for a in range(n) for b in range(a + 1, n)])]
    goal = np.sqrt(1 - epsilon)                    # |overlap| that gives the fidelity 1 - epsilon
    def random_gate():
        Q, R = np.linalg.qr(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)))
        return Q*(np.diag(R)/np.abs(np.diag(R)))
    def copy(gates):
        return [list(g) for g in gates]
    current = [[q, random_gate()] for q in range(n)]
    value = _sweep(target, current, n, sweeps, 1e-12)
    history, front = [value**2], [(value, current)]
    for _ in range(max_cnots):
        if value >= goal:
            break
        trials = []                                # short sweeps for every circuit of the beam and every new CNOT
        for _, start in front:
            for a, b in pairs:
                if len(start) > n and start[-3][:2] == [a, b] and sum(len(g) == 3 for g in start) >= 3 and \
                        [g[:2] for g in start if len(g) == 3][-3:] == [[a, b]]*3:
                    continue                       # more than 3 CNOTs in a row on a pair are never needed
                found = []
                for r in range(restarts):
                    trial = copy(start) + [[a, b, None], [a, random_gate()], [b, random_gate()]]
                    if r % 2:                      # also restart the gates before it
                        trial = [g if len(g) == 3 else [g[0], random_gate()] for g in trial]
                    found.append((_sweep(target, trial, n, max(sweeps//8, 5), 1e-9), trial))
                trials.append(max(found, key=lambda f: f[0]))
        if not trials:
            break
        trials = sorted(trials, key=lambda f: -f[0])[:beam]
        front = sorted(((_sweep(target, c, n, sweeps, 1e-13), c) for _, c in trials), key=lambda f: -f[0])
        if front[0][0] > value:
            value, current = front[0]
        history.append(value**2)
    log = []
    for g in current:
        log += [[g[0], g[1], 'CX']] if len(g) == 3 else one_qubit_gates(g[1], g[0])
    return log, history

def compile_unitary(U, epsilon=1e-6, pairs=None, max_cnots=20, sweeps=400, restarts=4, seed=0, beam=4):
    """(gate log, process fidelity of every CNOT count): circuit V with |tr(U^dagger V)|^2/4^n >= 1 - epsilon when it is
    reached within max_cnots. pairs: allowed CNOTs (hardware connectivity), beam: circuits kept for every CNOT count.
    A heuristic search: the number of CNOTs is an upper bound of the minimum. For few qubits (n <= 4)"""
    U = np.asarray(U, dtype=complex)
    n = len(U).bit_length() - 1
    if U.shape != (2**n, 2**n) or not np.allclose(U @ U.conj().T, np.eye(2**n), rtol=0, atol=1e-8):
        raise ValueError("a 2^n x 2^n unitary matrix is needed")
    return _variational(U, n, epsilon, pairs, max_cnots, sweeps, restarts, seed, beam)

def compile_state(psi, epsilon=1e-6, pairs=None, max_cnots=20, sweeps=400, restarts=4, seed=0, beam=4):
    """(gate log, fidelity of every CNOT count): circuit V with |<psi|V|0...0>|^2 >= 1 - epsilon"""
    psi = np.asarray(psi, dtype=complex).reshape(-1, 1)
    n = len(psi).bit_length() - 1
    if len(psi) != 2**n:
        raise ValueError("the length of the state must be a power of two")
    if not np.linalg.norm(psi) > 0:
        raise ValueError("the state is zero")
    return _variational(psi/np.linalg.norm(psi), n, epsilon, pairs, max_cnots, sweeps, restarts, seed, beam)
