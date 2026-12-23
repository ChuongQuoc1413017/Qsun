# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Decomposition of gates into CNOT and one-qubit gates (exact, up to a global phase)
    kak                 : U = (A1 (x) B1) exp(i (a XX + b YY + c ZZ)) (A2 (x) B2), pi/4 >= a >= b >= |c| (Weyl chamber)
    two_qubit_cnots     : minimal number of CNOTs of a two-qubit unitary: 0 (local), 1 (a = pi/4, b = c = 0), 2 (c = 0), 3
    two_qubit_circuit   : a circuit with that number of CNOTs
    multiplexed_rotation: RY or RZ with an angle for every value of the control qubits, 2^k CNOTs (Gray code)
    diagonal_circuit    : diagonal unitary on k qubits, at most 2^k - 2 CNOTs
    unitary_circuit     : any unitary on k qubits: quantum Shannon decomposition (cosine-sine decomposition, then
                          demultiplexing), at most (9/16) 4^k - (3/2) 2^k CNOTs (24 for k = 3)
    decompose           : a gate log rewritten in a gate set: 'cx' (CNOT + one-qubit gates), 'zyz' (CNOT, RZ, RY),
                          'cz' (CPhase(pi) + one-qubit gates)

References: G. Vidal and C. M. Dawson, Phys. Rev. A 69, 010301 (2004); F. Vatan and C. Williams, Phys. Rev. A 69, 032315
            (2004) (3 CNOTs); V. V. Shende, S. S. Bullock, I. L. Markov, IEEE TCAD 25, 1000 (2006) (Shannon decomposition);
            M. Mottonen et al., Phys. Rev. Lett. 93, 130502 (2004) (multiplexed rotations)
"""
import numpy as np
from Qsun.Qcompiler.Qgate_tools import Gate, axis_gate, one_qubit_gates, zyz_angles
from Qsun.Qcompiler.Qpeephole import cancel_gates

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1]).astype(complex)
_MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]])/np.sqrt(2)
_DIAGONALS = np.array([np.real(np.diag(_MAGIC.conj().T @ np.kron(P, P) @ _MAGIC)) for P in (_X, _Y, _Z)])
_CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
_XC = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)            # control = second qubit
_SQRT = {i: (np.eye(2) - 1j*P)/np.sqrt(2) for i, P in enumerate((_X, _Y, _Z))}                      # exp(-i pi/4 P)

def interaction(a, b, c):
    """exp(i (a XX + b YY + c ZZ))"""
    return (_MAGIC*np.exp(1j*(np.array([a, b, c]) @ _DIAGONALS))) @ _MAGIC.conj().T

def split_local(K):
    """A, B with K = A (x) B (up to a global phase), both unitary"""
    U, s, Vh = np.linalg.svd(K.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
    return U[:, 0].reshape(2, 2)*np.sqrt(2), Vh[0].reshape(2, 2)*np.sqrt(2)

def _simultaneous_eigenbasis(A, B, rng):
    """real orthogonal (or unitary) matrix diagonalizing two commuting symmetric (Hermitian) matrices"""
    best = None
    for _ in range(20):
        t = rng.uniform(0, np.pi)
        _, P = np.linalg.eigh(np.cos(t)*A + np.sin(t)*B)
        residual = max(np.abs(M - np.diag(np.diag(M))).max() for M in (P.conj().T @ A @ P, P.conj().T @ B @ P))
        if best is None or residual < best[0]:
            best = (residual, P)
        if residual < 1e-13:
            break
    return best[1]

def kak(U):
    """(K1, (a, b, c), K2): U = phase * K1 interaction(a, b, c) K2 with local K1, K2 and pi/4 >= a >= b >= |c|"""
    U = np.asarray(U, dtype=complex)
    with np.errstate(all='ignore'):                 # LAPACK on macOS raises spurious floating-point flags here
        U = U/np.linalg.det(U)**0.25
    V = _MAGIC.conj().T @ U @ _MAGIC
    M = V.T @ V
    P = _simultaneous_eigenbasis(M.real, M.imag, np.random.default_rng(0))
    if np.linalg.det(P) < 0:
        P[:, 0] *= -1
    d = np.angle(np.einsum('ia,ij,ja->a', P, M, P))/2
    Q = np.real((V @ P)*np.exp(-1j*d))
    if np.linalg.det(Q) < 0:
        d[0] += np.pi
        Q[:, 0] *= -1
    K1, K2 = _MAGIC @ Q @ _MAGIC.conj().T, _MAGIC @ P.T @ _MAGIC.conj().T
    x = _DIAGONALS @ d/4                           # coordinates (the rest of d is a global phase)
    paulis = [np.kron(R, R) for R in (_X, _Y, _Z)]
    def shift(i, k):                               # exp(i k pi/2 PP) = (i PP)^k
        nonlocal K1
        x[i] -= k*np.pi/2
        if k % 2:
            K1 = K1 @ paulis[i]
    def exchange(i, j):                            # conjugation by exp(-i pi/4 P) on both qubits, P = third axis
        nonlocal K1, K2
        V2 = np.kron(_SQRT[3 - i - j], _SQRT[3 - i - j])
        x[i], x[j] = x[j], x[i]
        K1, K2 = K1 @ V2.conj().T, V2 @ K2
    def flip(i, j):                                # conjugation by P (x) I changes the sign of the two other coordinates
        nonlocal K1, K2
        F = np.kron((_X, _Y, _Z)[3 - i - j], np.eye(2))
        x[i], x[j] = -x[i], -x[j]
        K1, K2 = K1 @ F, F @ K2
    for i in range(3):
        k = int(np.ceil(x[i]/(np.pi/2) - 0.5 - 1e-12))                               # into (-pi/4, pi/4]
        if k:
            shift(i, k)
    for i, j in ((0, 1), (1, 2), (0, 1)):
        if abs(x[i]) < abs(x[j]) - 1e-12:
            exchange(i, j)
    if x[0] < 0 and x[1] < 0:
        flip(0, 1)
    elif x[0] < 0:
        flip(0, 2)
    elif x[1] < 0:
        flip(1, 2)
    if x[2] < -1e-12 and x[0] > np.pi/4 - 1e-12:   # on this face (pi/4, b, c) and (pi/4, b, -c) are the same class
        flip(0, 2)
        shift(0, -1)
    return K1, tuple(x), K2

def two_qubit_cnots(U, tol=1e-9):
    """minimal number of CNOTs (with free one-qubit gates)"""
    a, b, c = kak(U)[1]
    if abs(c) > tol:
        return 3
    if abs(b) > tol:
        return 2
    return 0 if abs(a) < tol else (1 if abs(a - np.pi/4) < tol else 2)

def two_qubit_circuit(U, qubits=(0, 1), style='zyz'):
    """gate list with the minimal number of CNOTs for a 4x4 unitary (qubits[0] = most significant)"""
    U = np.asarray(U, dtype=complex)
    K1, (a, b, c), K2 = kak(U)
    p, q = qubits
    count = two_qubit_cnots(U)
    rx = lambda t: np.array([[np.cos(t/2), -1j*np.sin(t/2)], [-1j*np.sin(t/2), np.cos(t/2)]])
    ry = lambda t: np.array([[np.cos(t/2), -np.sin(t/2)], [np.sin(t/2), np.cos(t/2)]], dtype=complex)
    rz = lambda t: np.diag([np.exp(-0.5j*t), np.exp(0.5j*t)])
    if count == 0:
        parts = [K1 @ K2]
    else:
        if count == 1:
            parts = [_CX]
        elif count == 2:                           # CX (exp(iaX) (x) exp(ibZ)) CX = exp(i (a XX + b ZZ))
            parts = [_CX, np.kron(rx(-2*a), rz(-2*b)), _CX]
        else:                                      # Vatan and Williams 2004
            parts = [_XC, np.kron(rz(np.pi/2 - 2*c), ry(2*a - np.pi/2)), _CX, np.kron(np.eye(2), ry(np.pi/2 - 2*b)), _XC]
        V = np.eye(4, dtype=complex)
        for part in parts:
            V = part @ V
        L1, _, L2 = kak(V)                         # same Weyl coordinates: only the local gates differ
        parts = [L2.conj().T @ K2] + parts + [K1 @ L1.conj().T]
    out, check = [], np.eye(4, dtype=complex)
    for part in parts:
        check = part @ check
        if part is _CX or part is _XC:
            out.append([p, q, 'CX'] if part is _CX else [q, p, 'CX'])
        else:
            A, B = split_local(part)
            out += one_qubit_gates(A, p, style) + one_qubit_gates(B, q, style)
    if abs(abs(np.vdot(check, U)) - 4) > 1e-7:
        raise ArithmeticError("the two-qubit decomposition did not converge")
    return out

def multiplexed_rotation(axis, angles, controls, target):
    """rotation about 'Y' or 'Z' of the target by angles[value of the controls] (first control = most significant)"""
    angles = np.asarray(angles, dtype=float)
    if not np.any(np.abs(angles) > 1e-13):
        return []
    if len(controls) == 0:
        return axis_gate(axis, angles[0], target, 'R' + axis) if abs(angles[0]) % (2*np.pi) > 1e-13 or \
            round(angles[0]/(2*np.pi)) % 2 == 0 else [[target, 'R' + axis, angles[0]]]
    half = len(angles)//2
    plus, minus = (angles[:half] + angles[half:])/2, (angles[:half] - angles[half:])/2
    first = multiplexed_rotation(axis, plus, controls[1:], target)
    second = multiplexed_rotation(axis, minus, controls[1:], target)
    if not second:
        return first
    # the second half is reversed: its first CNOTs cancel the last CNOTs of the first half (Gray code)
    return cancel_gates(first + [[controls[0], target, 'CX']] + second[::-1] + [[controls[0], target, 'CX']])

def diagonal_circuit(d, qubits):
    """gate list of the diagonal unitary with entries d on the listed qubits"""
    phases = np.angle(np.asarray(d, dtype=complex))
    out = []
    for k in range(len(qubits), 0, -1):            # Z rotation of the last qubit controlled by the others
        pairs = phases.reshape(-1, 2)
        out += multiplexed_rotation('Z', pairs[:, 1] - pairs[:, 0], list(qubits[:k - 1]), qubits[k - 1])
        phases = pairs.mean(axis=1)
    return out

def _cosine_sine(U):
    """L0, L1, theta, R0, R1 with U = (L0 + L1) [[C, -S], [S, C]] (R0 + R1) (+ = direct sum)"""
    h = len(U)//2
    L0, c, R0 = np.linalg.svd(U[:h, :h])
    L0, c, R0 = L0[:, ::-1], c[::-1].clip(0, 1), R0[::-1]                          # sines in decreasing order
    Q, R = np.linalg.qr(U[h:, :h] @ R0.conj().T)                                  # orthogonal columns of norm s
    r = np.diag(R)
    L1 = Q*np.where(np.abs(r) > 1e-14, r/np.where(np.abs(r) > 1e-14, np.abs(r), 1), 1)
    s = np.abs(r)
    R1 = -s[:, None]*(L0.conj().T @ U[:h, h:]) + c[:, None]*(L1.conj().T @ U[h:, h:])
    return L0, L1, np.arctan2(s, c), R0, R1

def _demultiplex(V0, V1, qubits, style):
    """gates of the block-diagonal unitary V0 + V1, selected by qubits[0]:  (I (x) A) (D + D^dagger) (I (x) B)"""
    if np.allclose(V0, V1, rtol=0, atol=1e-11):
        return unitary_circuit(V0, qubits[1:], style)
    M = V0 @ V1.conj().T
    A = _simultaneous_eigenbasis((M + M.conj().T)/2, (M - M.conj().T)/2j, np.random.default_rng(0))
    phi = np.angle(np.einsum('ia,ij,ja->a', A.conj(), M, A))/2
    B = (np.exp(1j*phi)[:, None]*A.conj().T) @ V1
    return (unitary_circuit(B, qubits[1:], style) + multiplexed_rotation('Z', -2*phi, list(qubits[1:]), qubits[0]) +
            unitary_circuit(A, qubits[1:], style))

def unitary_circuit(U, qubits, style='zyz'):
    """CNOTs and one-qubit gates of a 2^k x 2^k unitary (qubits[0] = most significant), up to a global phase"""
    U = np.asarray(U, dtype=complex)
    qubits = list(qubits)
    k = len(qubits)
    if U.shape != (2**k, 2**k) or not np.allclose(U @ U.conj().T, np.eye(2**k), rtol=0, atol=1e-8):
        raise ValueError("a 2^k x 2^k unitary matrix is needed")
    if k == 1:
        return one_qubit_gates(U, qubits[0], style)
    if np.allclose(U, np.diag(np.diag(U)), rtol=0, atol=1e-11):
        return diagonal_circuit(np.diag(U), qubits)
    if k == 2:
        return two_qubit_circuit(U, qubits, style)
    h = 2**(k - 1)
    if np.allclose(U[:h, h:], 0, rtol=0, atol=1e-11):
        return _demultiplex(U[:h, :h], U[h:, h:], qubits, style)
    L0, L1, theta, R0, R1 = _cosine_sine(U)
    return (_demultiplex(R0, R1, qubits, style) + multiplexed_rotation('Y', 2*theta, qubits[1:], qubits[0]) +
            _demultiplex(L0, L1, qubits, style))

"""
rewriting a gate log
"""
def _toffoli(a, b, t):
    q = np.pi/4
    return [[t, 'H'], [b, t, 'CX'], [t, 'P', -q], [a, t, 'CX'], [t, 'T'], [b, t, 'CX'], [t, 'P', -q], [a, t, 'CX'],
            [b, 'T'], [t, 'T'], [t, 'H'], [a, b, 'CX'], [a, 'T'], [b, 'P', -q], [a, b, 'CX']]

"""
Updated on Tuesday Dec 22, 2026: one-qubit gates with several controls, without any extra qubit
    a rotation (determinant 1) with k controls: 4 multi-controlled X on half of the controls, which borrow the other half
    as dirty qubits: O(k) CNOTs; any other gate also needs a phase on the controls, by recursion: O(k^2) CNOTs
References: A. Barenco et al., Phys. Rev. A 52, 3457 (1995); D. Maslov, Phys. Rev. A 93, 022311 (2016) (relative phases)
"""
def _margolus(a, b, t):
    """Toffoli gate up to a phase, 3 CNOTs, its own inverse"""
    q = np.pi/4
    return [[t, 'RY', q], [b, t, 'CX'], [t, 'RY', q], [a, t, 'CX'], [t, 'RY', -q], [b, t, 'CX'], [t, 'RY', -q]]

def multi_controlled_x(controls, target, dirty=()):
    """X with k controls and at least k - 2 dirty qubits (any state, given back unchanged): 12 k - 18 CNOTs for k >= 3"""
    c, k = list(controls), len(controls)
    if k <= 2:
        return [[target, 'X']] if k == 0 else ([[c[0], target, 'CX']] if k == 1 else _toffoli(c[0], c[1], target))
    if len(dirty) < k - 2:
        raise ValueError(f"{k} controls need {k - 2} dirty qubits")
    a = list(dirty)[:k - 2]
    top = _toffoli(c[-1], a[-1], target)
    down = [g for i in range(k - 3, 0, -1) for g in _margolus(c[i + 1], a[i - 1], a[i])]
    up = [g for i in range(1, k - 2) for g in _margolus(c[i + 1], a[i - 1], a[i])]
    ladder = down + _margolus(c[0], c[1], a[0]) + up
    return top + ladder + top + ladder

def controlled_gate(M, controls, target):
    """CNOTs and one-qubit gates of the 2 x 2 unitary M with k controls, up to a global phase, without extra qubits"""
    M, controls = np.asarray(M, dtype=complex), list(controls)
    k, alpha = len(controls), float(np.angle(M[0, 0]*M[1, 1] - M[0, 1]*M[1, 0]))/2
    if k == 0:
        return one_qubit_gates(M, target)
    values, V = np.linalg.eigh(1j*(M*np.exp(-1j*alpha) - (M*np.exp(-1j*alpha)).conj().T)/2)       # W = c - i s n.sigma
    c = float(np.trace(M*np.exp(-1j*alpha)).real)/2
    theta = 2*float(np.arctan2(values[1], c))                # W = V RZ(-theta) V^dagger, eigenvalues in increasing order
    out = []
    if abs(theta) > 1e-14:
        half = (k + 1)//2
        A, B, a = controls[:half], controls[half:], theta/4
        if k == 1:
            core = [[controls[0], target, 'CX'], [target, 'RZ', theta/2], [controls[0], target, 'CX'],
                    [target, 'RZ', -theta/2]]
        else:
            on_a, on_b = multi_controlled_x(A, target, B), multi_controlled_x(B, target, A)
            core = on_a + [[target, 'RZ', a]] + on_b + [[target, 'RZ', -a]]
            core = core + core
        out = one_qubit_gates(V.conj().T, target) + core + one_qubit_gates(V, target)
    if abs(alpha) > 1e-14:                                   # phase e^{i alpha} when all the controls are 1
        out += controlled_gate(np.diag([1, np.exp(1j*alpha)]), controls[:-1], controls[-1])
    return out

_CONTROLLED_COST = {}

def controlled_cnots(M, k):
    """number of CNOTs of controlled_gate"""
    key = (k, abs(M[0, 0]*M[1, 1] - M[0, 1]*M[1, 0] - 1) < 1e-12, bool(np.abs(M - M[0, 0]*np.eye(2)).max() < 1e-12),
           bool(np.abs(M - np.eye(2)).max() < 1e-12))        # I and -I have different costs
    if key not in _CONTROLLED_COST:
        _CONTROLLED_COST[key] = sum(g[-1] == 'CX' for g in controlled_gate(M, range(k), k))
    return _CONTROLLED_COST[key]

def controlled_entry(entry):
    """(M, controls, target) of a one-qubit Unitary gate with at least two controls, else None"""
    if isinstance(entry[-1], dict) and entry[-2] == 'U':
        c = entry[-1].get('controls', 0)
        if c >= 2 and len(entry) == c + 3:
            return np.asarray(entry[-1]['matrix'], dtype=complex), [int(q) for q in entry[:c]], int(entry[c])
    return None

def decompose_entry(entry, max_qubits=8):
    """CNOTs and one-qubit gates of one log entry (known circuits for the named gates)"""
    special = controlled_entry(entry)
    if special is not None:
        return controlled_gate(*special)
    g = Gate(entry)
    q, k = g.qubits, len(g.qubits)
    if g.name == 'CX' or k == 1 and g.name not in ('Perm', 'Diag', 'Oracle', 'Diffusion'):
        return [list(entry)]
    if g.name == 'SWAP':
        return [[q[0], q[1], 'CX'], [q[1], q[0], 'CX'], [q[0], q[1], 'CX']]
    if g.name == 'ISWAP':
        return [[q[0], 'S'], [q[1], 'S'], [q[0], 'H'], [q[0], q[1], 'CX'], [q[1], q[0], 'CX'], [q[1], 'H']]
    if g.name == 'CCX':
        return _toffoli(*q)
    if g.name == 'OR':
        flips = [[q[0], 'X'], [q[1], 'X']]
        return flips + _toffoli(*q) + flips + [[q[2], 'X']]
    if g.name == 'CSWAP':                                          # log order: target_1, target_2, control
        return [[q[1], q[0], 'CX']] + _toffoli(q[2], q[0], q[1]) + [[q[1], q[0], 'CX']]
    if g.name in ('CP', 'CRX', 'CRY', 'CRZ'):
        a, (c, t) = float(np.real(g.extras[0])), q
        if g.name == 'CP' and abs(abs(a) - np.pi) < 1e-12:
            return [[t, 'H'], [c, t, 'CX'], [t, 'H']]
        axis = {'CRY': 'Y'}.get(g.name, 'Z')
        name = 'P' if g.name == 'CP' else 'R' + axis
        turn = lambda qubit, angle: axis_gate(axis, angle, qubit, name) if abs(angle) < np.pi else [[qubit, name, angle]]
        core = turn(t, a/2) + [[c, t, 'CX']] + turn(t, -a/2) + [[c, t, 'CX']]
        if g.name == 'CP':
            return core + turn(c, a/2)
        return [[t, 'H']] + core + [[t, 'H']] if g.name == 'CRX' else core
    if g.matrix is None:                                           # Grover diffusion 2|s><s| - I
        if k > max_qubits:
            raise ValueError(f"the Grover diffusion on {k} > {max_qubits} qubits is not decomposed")
        return unitary_circuit(np.full((2**k, 2**k), 2/2**k) - np.eye(2**k), q)
    if isinstance(g.matrix, tuple):
        if k > 14:
            raise ValueError(f"a diagonal gate on {k} > 14 qubits is not decomposed")
        return diagonal_circuit(g.matrix[1], q)
    if k > max_qubits:
        raise ValueError(f"a black-box gate on {k} > {max_qubits} qubits is not decomposed")
    return unitary_circuit(g.matrix, q)

def decompose(log, basis='cx', max_qubits=8):
    """gate log in the gate set 'cx', 'zyz' or 'cz'"""
    if basis not in ('cx', 'zyz', 'cz'):
        raise ValueError("basis must be 'cx', 'zyz' or 'cz'")
    out = [e for entry in log for e in decompose_entry(entry, max_qubits)]
    if basis == 'cz':
        out = [e for g in out for e in ([[g[1], 'H'], [g[0], g[1], 'CP', np.pi], [g[1], 'H']] if g[-1] == 'CX' else [g])]
    if basis == 'zyz':
        new = []
        for entry in out:
            g = Gate(entry)
            if g.name in ('CX', 'RZ', 'RY'):
                new.append(entry)
                continue
            theta, phi, lam, _ = zyz_angles(g.matrix)
            new += [[g.qubits[0], name, a] for name, a in (('RZ', lam), ('RY', theta), ('RZ', phi)) if abs(a) > 1e-13]
        out = new
    return out
