# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Gate-log tools shared by the compiler passes (a circuit is a list of log entries [qubits..., 'NAME', extras...])
    entry_info      : name, qubits, matrix and, for every qubit, whether the gate is Z-type (block diagonal in Z: controls,
                      phases) or X-type (commutes with X: targets of CNOT, RX)
    commute         : True when the two gates commute because they are of the same type on every shared qubit
    axis_gate       : rotation about X, Y or Z with a named gate when possible (Z, S, T, X, Xsquare, Y)
    one_qubit_gates : shortest known gate list of a 2x2 unitary (24 Clifford gates by table, one rotation, or RZ RY RZ)
    inverse_entry   : the inverse gate
    circuit_metrics : gates, CNOT-equivalent cost, T gates, arbitrary rotations, depth
all identities hold up to a global phase
"""
import numpy as np
from Qsun.Qnoise.Qdensity import gate_matrix
from Qsun.Qnoise.Qnoise_model import entry_qubits
from Qsun.Qqasm import zyz_angles
from Qsun.Qvisual import layers

TOL = 1e-9
_Z_ANGLE = {'Z': np.pi, 'S': np.pi/2, 'T': np.pi/4}
_X_ANGLE = {'X': np.pi, 'XS': np.pi/2}
_TYPES, _WORDS, _WORD_MATRICES, _CX = {}, {}, {}, {}

def as_log(circuit):
    """(number of qubits, gate log) of a Circuit or of a Qsun circuit"""
    return circuit.qubit_num, [list(e) for e in circuit.visual]

def entry_info(entry):
    """(name, qubits, matrix or ('diagonal', d) or None for the Grover diffusion, extras)"""
    name, qubits = entry_qubits(entry)
    M = gate_matrix(entry)[1]
    if isinstance(M, tuple) and M[0] == 'diffusion':
        M = np.array([[0, 1], [1, 0]], dtype=complex) if len(qubits) == 1 else None     # 2|+><+| - I = X
    if isinstance(M, tuple) and len(qubits) == 1:                  # one-qubit gates always have a 2x2 matrix
        M = np.diag(np.asarray(M[1], dtype=complex))
    return name, qubits, M, entry[len(qubits) + 1:]

def angle_of(entry):
    k = len(entry_qubits(entry)[1])
    return float(np.real(entry[k + 1]))

def gate_types(M, k):
    """for every qubit of a gate: 'Z' (block diagonal), 'X' (commutes with X), 'I' (both) or None"""
    if M is None:
        return (None,)*k
    if isinstance(M, tuple):
        return ('Z',)*k
    key = (k, M.tobytes())
    if key not in _TYPES:
        index = np.arange(2**k)
        out = []
        for i in range(k):
            bit = 1 << (k - 1 - i)
            differ = ((index[:, None] ^ index[None, :]) & bit) != 0
            z = not np.any(np.abs(M[differ]) > TOL)
            x = np.allclose(M[np.ix_(index ^ bit, index ^ bit)], M, rtol=0, atol=TOL)
            out.append('I' if z and x else ('Z' if z else ('X' if x else None)))
        if len(_TYPES) > 20000:
            _TYPES.clear()
        _TYPES[key] = tuple(out)
    return _TYPES[key]

class Gate:
    """a log entry with its cached properties"""
    __slots__ = ('entry', 'name', 'qubits', 'matrix', 'types', 'extras')

    def __init__(self, entry):
        self.entry = entry
        self.name, self.qubits, self.matrix, self.extras = entry_info(entry)
        self.types = dict(zip(self.qubits, gate_types(self.matrix, len(self.qubits))))

def commute(g, h):
    """sufficient test: on every shared qubit both gates are Z-type, or both are X-type"""
    for q in g.qubits:
        if q in h.types:
            a, b = g.types[q], h.types[q]
            if a == 'I' or b == 'I':
                continue
            if a is None or a != b:
                return False
    return True

def axis_angle(name, extras):
    """('X' | 'Y' | 'Z', angle) of a one-qubit rotation (up to a global phase), else None"""
    if name in _Z_ANGLE:
        return 'Z', _Z_ANGLE[name]
    if name in _X_ANGLE:
        return 'X', _X_ANGLE[name]
    if name == 'Y':
        return 'Y', np.pi
    if name in ('P', 'RZ', 'RX', 'RY'):
        return {'P': 'Z', 'RZ': 'Z', 'RX': 'X', 'RY': 'Y'}[name], float(np.real(extras[0]))
    return None

def wrap(angle, period=2*np.pi):
    """angle in (-period/2, period/2], exact multiples of pi/4 restored"""
    a = angle % period
    k = round(a/(np.pi/4))
    if abs(a - k*np.pi/4) < 1e-12:
        a = k*np.pi/4
    if a >= period - 1e-15:
        a = 0.0
    return a - period if a > period/2 + 1e-15 else a

def axis_gate(axis, angle, qubit, name=None):
    """list with zero or one log entry for the rotation (named gate when possible)"""
    a = wrap(angle)
    if abs(a) < 1e-12:
        return []
    named = {'Z': _Z_ANGLE, 'X': _X_ANGLE, 'Y': {'Y': np.pi}}[axis]
    for gate, value in named.items():
        if abs(a - value) < 1e-12 or value == np.pi and abs(a + np.pi) < 1e-12:
            return [[qubit, gate]]
    return [[qubit, name or {'Z': 'P', 'X': 'RX', 'Y': 'RY'}[axis], a]]

def _phase_key(U):
    """hashable form of a 2x2 unitary without its global phase"""
    flat = np.asarray(U, dtype=complex).reshape(-1)
    first = flat[np.argmax(np.abs(flat) > 0.3)]
    return tuple(np.round(flat*abs(first)/first, 6).view(float) + 0.0)

def equal_up_to_phase(U, V, tol=1e-10):
    """largest entry of U - e^{i phi} V <= tol (|tr(U^dagger V)| would only see the square of the difference)"""
    overlap = np.vdot(V, U)
    return abs(overlap) > 0 and np.abs(U - overlap/abs(overlap)*V).max() <= tol

def clifford_words():
    """shortest gate lists of the 24 one-qubit Clifford gates (built once by breadth-first search)"""
    if not _WORDS:
        gates = [['H'], ['X'], ['Y'], ['Z'], ['S'], ['P', -np.pi/2], ['XS'], ['RX', -np.pi/2]]
        matrices = [entry_info([0] + g)[2] for g in gates]
        level = {_phase_key(np.eye(2)): ([], np.eye(2, dtype=complex))}
        found = dict(level)
        while level:
            new = {}
            for word, U in level.values():
                for g, M in zip(gates, matrices):
                    V = M @ U
                    key = _phase_key(V)
                    if key not in found and key not in new:
                        new[key] = (word + [g], V)
            found.update(new)
            level = new
        _WORDS.update({k: w for k, (w, _) in found.items()})
        _WORD_MATRICES.update({k: U for k, (_, U) in found.items()})
    return _WORDS

def one_qubit_gates(U, qubit, style='zyz'):
    """gate list of a 2x2 unitary up to a global phase; style 'zyz' (rotations) or 'u' (one Unitary gate)"""
    U = np.asarray(U, dtype=complex)
    key = _phase_key(U)
    word = clifford_words().get(key)
    if word is not None and equal_up_to_phase(U, _WORD_MATRICES[key]):           # the key is rounded to 6 digits
        return [[qubit] + list(g) for g in word]
    for axis, (a, b) in {'Z': (U[0, 0], U[1, 1]), 'X': (U[0, 0] + U[0, 1], U[0, 0] - U[0, 1]),
                         'Y': (U[0, 0] + 1j*U[0, 1], U[0, 0] - 1j*U[0, 1])}.items():
        G = {'Z': U[0, 1], 'X': U[0, 0] - U[1, 1], 'Y': U[0, 0] - U[1, 1]}[axis]
        H = {'Z': U[1, 0], 'X': U[0, 1] - U[1, 0], 'Y': U[0, 1] + U[1, 0]}[axis]
        if abs(G) < 1e-11 and abs(H) < 1e-11:          # eigenvalues a, b: a rotation about one axis
            return axis_gate(axis, float(np.angle(b/a)), qubit)
    if style == 'u':
        return [[qubit, 'U', {'controls': 0, 'matrix': U}]]
    theta, phi, lam, _ = zyz_angles(U)             # u3 = RZ(phi) RY(theta) RZ(lam)
    return axis_gate('Z', lam, qubit, 'RZ') + axis_gate('Y', theta, qubit) + axis_gate('Z', phi, qubit, 'RZ')

_SELF_INVERSE = {'H', 'X', 'Y', 'Z', 'CX', 'CCX', 'OR', 'SWAP', 'CSWAP', 'Diffusion'}

def inverse_entry(entry):
    """log entry of the inverse gate (up to a global phase)"""
    name, qubits, M, extras = entry_info(entry)
    if name in _SELF_INVERSE:
        return list(entry)
    if name in ('RX', 'RY', 'RZ', 'P', 'CRX', 'CRY', 'CRZ', 'CP'):
        return qubits + [name, -float(np.real(extras[0]))]
    if name in ('S', 'T'):
        return qubits + ['P', -_Z_ANGLE[name]]
    if name == 'XS':
        return qubits + ['RX', -np.pi/2]
    if name == 'Perm':
        meta = extras[0]
        return qubits + ['Perm', {'controls': meta.get('controls', 0), 'permutation': np.argsort(meta['permutation'])}]
    if isinstance(M, tuple):
        return qubits + ['Diag', {'diagonal': np.conj(M[1])}]
    if name == 'U':
        meta = extras[0]
        return qubits + ['U', {'controls': meta.get('controls', 0), 'matrix': np.asarray(meta['matrix']).conj().T}]
    return qubits + ['U', {'controls': 0, 'matrix': M.conj().T}]

"""
cost of a circuit
"""
def cx_cost(gate):
    """number of CNOTs needed by a gate: exact minimum on two qubits, 6 / 7 for Toffoli / Fredkin, otherwise the count of
    the decompositions of Qsun.Qcompiler.Qdecompose"""
    k = len(gate.qubits)
    if k == 1:
        return 0
    if gate.name == 'CX':
        return 1
    if k == 2:
        M = np.diag(gate.matrix[1]) if isinstance(gate.matrix, tuple) else gate.matrix
        if M is None:
            return 3
        key = M.tobytes()
        if key not in _CX:
            from Qsun.Qcompiler.Qdecompose import two_qubit_cnots
            _CX[key] = two_qubit_cnots(M)
        return _CX[key]
    if gate.name in ('CCX', 'OR'):
        return 6
    if gate.name == 'CSWAP':
        return 8
    if isinstance(gate.matrix, tuple):
        return 2**k - 2
    from Qsun.Qcompiler.Qdecompose import controlled_cnots, controlled_entry
    special = controlled_entry(gate.entry)
    if special is not None:                                  # Updated on Tuesday Dec 22, 2026: linear in the controls
        return controlled_cnots(special[0], len(special[1]))
    return int(9*4**k/16 - 3*2**k/2)

def rotation_cost(gate):
    """(T gates, arbitrary rotations) of a gate"""
    axis = axis_angle(gate.name, gate.extras) if len(gate.qubits) == 1 else None
    def count(angles):
        t = rot = 0
        for a in angles:
            k = a/(np.pi/4)
            if abs(k - round(k)) > 1e-9:
                rot += 1
            else:
                t += round(k) % 2
        return t, rot
    if axis is not None:
        return count([axis[1]])
    if gate.name in ('H', 'CX', 'SWAP', 'ISWAP'):
        return 0, 0
    if gate.name in ('CCX', 'OR', 'CSWAP'):
        return 7, 0
    if gate.name == 'SISWAP':
        return 2, 0
    if gate.name in ('CRX', 'CRY', 'CRZ', 'CP'):
        a = float(np.real(gate.extras[0]))
        return count([a/2]*(3 if gate.name == 'CP' else 2))
    k = len(gate.qubits)
    if k == 1:
        return count([axis_angle(g[1], g[2:])[1] for g in one_qubit_gates(gate.matrix, 0) if g[1] != 'H'])
    from Qsun.Qsimulator.Qpauli import clifford_table
    if k <= 3 and gate.matrix is not None and not isinstance(gate.matrix, tuple) and clifford_table(gate.matrix) is not None:
        return 0, 0
    return 0, 2**k - 1 if isinstance(gate.matrix, tuple) else 4**k - 1

def circuit_metrics(log):
    """dict: gates, cx (CNOT-equivalent), t (T gates), rotations (arbitrary angles), depth, two_qubit_depth"""
    gates = [g if isinstance(g, Gate) else Gate(g) for g in log]
    rotations = [rotation_cost(g) for g in gates]
    entries = [g.entry for g in gates]
    return {'gates': len(gates), 'cx': int(sum(cx_cost(g) for g in gates)), 't': int(sum(r[0] for r in rotations)),
            'rotations': int(sum(r[1] for r in rotations)), 'depth': len(layers(entries, compact=True, span=False)),
            'two_qubit_depth': len(layers([g.entry for g in gates if len(g.qubits) > 1], compact=True, span=False))}
