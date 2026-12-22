# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tests of Qsun.Qcompiler and of the equivalence checks of Qsun.Qperformance.Qverify.Qequivalence: every pass is compared with the dense
unitary of the original circuit, every equivalence method with the dense answer (equal and different circuits)
"""
import numpy as np
import pytest
from reference import random_circuit, random_unitary, run
from Qsun import Qcompiler as Q
from Qsun.Qcompiler.Qgate_tools import Gate
from Qsun.Qsimulator import Circuit
from Qsun.Qperformance.Qverify import (circuit_equivalence, circuit_unitary, process_fidelity, replay, unitary_distance,
                                       unitary_error)
from Qsun.Qcircuit import Qubit

def _native(rng, n, gates):
    """random circuit with every Qsun gate"""
    return run(random_circuit(rng, n, gates), n)[0].visual

def _named(rng, n, gates, names):
    out = []
    for _ in range(gates):
        g = str(rng.choice(names))
        k = {'CX': 2, 'SWAP': 2, 'ISWAP': 2, 'CCX': 3}.get(g, 1)
        out.append([int(q) for q in rng.choice(n, k, replace=False)] + [g])
    return out

def _unitary(log, n):
    return circuit_unitary(Circuit.from_log(n, log))

def _cx(log):
    return sum(e[-1] == 'CX' for e in log if isinstance(e[-1], str))

CLIFFORD_T = ('H', 'S', 'T', 'X', 'Z', 'CX', 'CX', 'CCX')
CLIFFORD = ('H', 'S', 'X', 'Y', 'XS', 'CX', 'CX', 'SWAP', 'ISWAP')

def test_kak_and_minimal_number_of_cnots():
    rng = np.random.default_rng(0)
    CX = np.eye(4)[[0, 1, 3, 2]]
    local = lambda: np.kron(random_unitary(rng, 2), random_unitary(rng, 2))
    for k in range(4):
        for _ in range(15):
            U = random_unitary(rng, 4) if k == 3 else local()
            for _ in range(k if k < 3 else 0):
                U = local() @ CX @ U
            K1, (a, b, c), K2 = Q.kak(U)
            assert np.pi/4 + 1e-9 >= a >= b - 1e-9 and b >= abs(c) - 1e-9
            assert unitary_distance(K1 @ Q.interaction(a, b, c) @ K2, U) < 1e-10
            log = Q.two_qubit_circuit(U)
            assert _cx(log) == k and unitary_distance(_unitary(log, 2), U) < 1e-10
    assert [Q.two_qubit_cnots(Gate([0, 1, g]).matrix) for g in ('SWAP', 'ISWAP', 'SISWAP')] == [3, 2, 2]

def test_unitary_and_diagonal_synthesis():
    rng = np.random.default_rng(1)
    for k in (1, 2, 3, 4):
        U = random_unitary(rng, 2**k)
        log = Q.unitary_circuit(U, list(range(k)))
        assert unitary_distance(_unitary(log, k), U) < 1e-9 and _cx(log) <= max(9*4**k/16 - 1.5*2**k, 0)
        d = np.exp(1j*rng.uniform(0, 6, 2**k))
        log = Q.diagonal_circuit(d, list(range(k)))
        assert unitary_distance(_unitary(log, k), np.diag(d)) < 1e-10 and _cx(log) <= 2**k - 2 + (k == 1)
    P = np.eye(8)[rng.permutation(8)]                       # degenerate cosine-sine decomposition
    assert unitary_distance(_unitary(Q.unitary_circuit(P, [0, 1, 2]), 3), P) < 1e-9

@pytest.mark.parametrize('basis', ['cx', 'cz', 'zyz'])
def test_decompose_every_gate(basis):
    rng = np.random.default_rng(2)
    allowed = {'cx': None, 'cz': None, 'zyz': {'CX', 'RZ', 'RY'}}[basis]
    for _ in range(12):
        n = int(rng.integers(2, 5))
        log = _native(rng, n, 14)
        new = Q.decompose(log, basis)
        gates = [Gate(e) for e in new]
        assert all(len(g.qubits) == 1 or g.name == {'cz': 'CP'}.get(basis, 'CX') for g in gates)
        assert allowed is None or {g.name for g in gates} <= allowed
        assert unitary_distance(_unitary(new, n), _unitary(log, n)) < 1e-9

def test_every_pass_keeps_the_unitary():
    rng = np.random.default_rng(3)
    for t in range(16):
        n = int(rng.integers(2, 5))
        log = _native(rng, n, 16) if t % 2 else Q.decompose(_named(rng, max(n, 3), 20, CLIFFORD_T))
        n = max(n, 3)
        U = _unitary(log, n)
        for f in (Q.cancel_gates, Q.fuse_one_qubit, lambda l: Q.fold_phases(l, n), Q.resynthesize_blocks,
                  lambda l: Q.resynthesize_clifford(l, n), lambda l: [Q.inverse_entry(Q.inverse_entry(e)) for e in l]):
            assert unitary_distance(_unitary(f(log), n), U) < 1e-9
        zero = _unitary(Q.simplify_zero_input(log, n), n)[:, 0]
        assert abs(abs(np.vdot(zero, U[:, 0])) - 1) < 1e-9
        both = _unitary(log + [Q.inverse_entry(e) for e in reversed(log)], n)
        assert unitary_distance(both, np.eye(2**n)) < 1e-9

def test_cancellation_through_commuting_gates():
    log = [[0, 'T'], [0, 1, 'CX'], [1, 'X'], [0, 'P', -np.pi/4], [0, 1, 'CX'], [1, 'X']]
    assert Q.cancel_gates(log) == []
    assert Q.cancel_gates([[0, 1, 'CRZ', 2*np.pi]]) != []   # CRZ(2 pi) = Z on the control, not the identity
    assert Q.cancel_gates([[0, 1, 'CRZ', 2*np.pi], [0, 1, 'CRZ', 2*np.pi]]) == []

def test_phase_folding_known_t_counts():
    two = Q.decompose([[0, 1, 2, 'CCX'], [0, 1, 3, 'CCX']])
    assert Q.circuit_metrics(two)['t'] == 14
    assert Q.circuit_metrics(Q.fold_phases(two, 4))['t'] == 8
    adder = []                                              # Cuccaro adder on 4 + 4 bits: 56 -> 32 T gates
    a, b, c = [2, 4, 6, 8], [1, 3, 5, 7], [0, 2, 4, 6]
    for i in range(4):
        adder += [[a[i], b[i], 'CX'], [a[i], c[i], 'CX'], [c[i], b[i], a[i], 'CCX']]
    adder += [[8, 9, 'CX']]
    for i in (3, 2, 1, 0):
        adder += [[c[i], b[i], a[i], 'CCX'], [a[i], c[i], 'CX'], [c[i], b[i], 'CX']]
    result = Q.compile_circuit(Circuit.from_log(10, adder), objective='t_count')
    assert result.before['t'] == 56 and result.after['t'] == 32 and result.verification.accepted

def test_clifford_resynthesis():
    rng = np.random.default_rng(4)
    before = after = 0
    for _ in range(15):
        n = int(rng.integers(2, 6))
        log = _named(rng, n, 40, CLIFFORD)
        new = Q.clifford_circuit(Q.clifford_tableau(log, n), n)
        assert unitary_distance(_unitary(new, n), _unitary(log, n)) < 1e-9
        before, after = before + Q.circuit_metrics(log)['cx'], after + Q.circuit_metrics(new)['cx']
    assert after < before/2
    log = _named(rng, 50, 800, CLIFFORD)
    new = Q.clifford_circuit(Q.clifford_tableau(log, 50), 50)
    assert circuit_equivalence(Circuit.from_log(50, log), Circuit.from_log(50, new), method='stabilizer').accepted
    with pytest.raises(ValueError):
        Q.clifford_tableau([[0, 'T']], 1)

OPTIONS = [dict(level=1), dict(), dict(level=3), dict(objective='t_count'), dict(objective='depth'), dict(objective='gates'),
           dict(zero_input=True), dict(basis='cz'), dict(basis='zyz'), dict(coupling='line'), dict(coupling='ring', basis='cz')]

@pytest.mark.parametrize('options', OPTIONS, ids=str)
def test_compile_circuit(options):
    rng = np.random.default_rng(5)
    options = dict(options)
    for t in range(4):
        n = int(rng.integers(3, 5))
        log = _native(rng, n, 10) if t % 2 else _named(rng, n, 25, CLIFFORD_T)
        circuit = Circuit.from_log(n, log)
        coupling = options.get('coupling')
        edges = Q.coupling_edges(coupling, n + 1) if coupling else None
        r = Q.compile_circuit(circuit, coupling_map=edges, **{k: v for k, v in options.items() if k != 'coupling'})
        a, b = (_unitary(c.visual, c.qubit_num) for c in r.restored())           # independent of r.verification
        if r.zero_input:
            assert abs(abs(np.vdot(a[:, 0], b[:, 0])) - 1) < 1e-9
        else:
            assert unitary_distance(a, b) < 1e-8
        assert r.verification.accepted and r.error_bound == 0 and 'verification' in r.summary()
        if edges:
            allowed = {frozenset(e) for e in edges}
            assert all(frozenset(Gate(e).qubits) in allowed for e in r.circuit.visual if len(Gate(e).qubits) > 1)
        elif 'basis' not in options:
            key = Q.OBJECTIVES[options.get('objective', 'two_qubit')]
            assert tuple(r.after[k] for k in key) <= tuple(r.before[k] for k in key)

def test_compile_accepts_a_qsun_circuit_and_checks_arguments():
    w = Qubit(2)
    replay([[0, 'H']], w)
    w.visual += [[0, 'H'], [0, 'H'], [0, 1, 'CX'], [0, 1, 'CX']]
    assert len(Q.compile_circuit(w).circuit) == 1 - 1 + len(Q.cancel_gates(w.visual))
    c = Circuit(3)
    for bad in (dict(objective='speed'), dict(basis='u9'), dict(level=7), dict(basis='clifford+t'), dict(epsilon=-1),
                dict(coupling_map=[(0, 1)])):
        with pytest.raises(ValueError):
            Q.compile_circuit(c, **bad)
    assert len(Q.compile_circuit(c).circuit) == 0           # the empty circuit

def test_mapping_layouts():
    rng = np.random.default_rng(6)
    log = [[int(q) for q in rng.choice(9, 2, replace=False)] + ['CX'] for _ in range(40)]
    edges = Q.coupling_edges('grid', 3, 4)
    routed, first, final = Q.route_circuit(log, 9, edges)
    allowed = {frozenset(e) for e in edges}
    assert all(frozenset(e[:2]) in allowed for e in routed) and len(set(first)) == len(set(final)) == 9
    a = Circuit.from_log(12, [[first[e[0]], first[e[1]], 'CX'] for e in log])
    b = Circuit.from_log(12, routed + Q.undo_layout(first, final))
    assert circuit_equivalence(a, b, method='stabilizer').accepted
    assert Q.route_circuit([[0, 1, 'CX']], 2, [(0, 1)], initial_layout=[1, 0])[1] == [1, 0]

def test_approximate_compilation_bounds():
    log = []
    for i in range(4):
        log += [[j, i, 'CP', 0.05*np.pi/2**(i - j)] for j in range(i)] + [[i, 'RX', 0.4 + 0.02*i]]
    circuit, U = Circuit.from_log(4, log), _unitary(log, 4)
    cost = []
    for eps in (0.05, 0.1, 0.3):
        r = Q.compile_circuit(circuit, epsilon=eps)
        error = unitary_error(_unitary(r.circuit.visual, 4), U)['operator_norm']
        assert error <= r.error_bound + 1e-9 and r.error_bound <= eps
        cost.append(r.after['cx'])
    assert cost == sorted(cost, reverse=True) and cost[-1] < cost[0]
    r = Q.compile_circuit(Circuit.from_log(2, [[0, 'RY', 0.3], [0, 1, 'CP', 0.7]]), basis='clifford+t', epsilon=0.05)
    assert r.after['rotations'] == 0 and r.verification.accepted and r.error_bound <= 0.05

def test_clifford_t_words():
    rng = np.random.default_rng(7)
    for eps in (0.1, 0.01, 0.003):
        for U in (random_unitary(rng, 2), np.diag([1, np.exp(0.3j)])):
            log, error = Q.approximate_one_qubit(U, eps)
            true = unitary_error(_unitary(log, 1), U)['operator_norm']
            assert abs(true - error) < 1e-7 and true <= eps
    exact = _unitary([[0, 'H'], [0, 'T'], [0, 'H'], [0, 'T']], 1)
    log, error = Q.approximate_one_qubit(exact, 1e-6)
    assert error < 1e-7 and Q.circuit_metrics(log)['t'] == 2

def test_variational_compilation():
    log = [[0, 'RY', 0.3], [1, 'RX', 1.1], [0, 1, 'CX'], [1, 'RY', 0.8], [1, 2, 'CX'], [2, 'RZ', 0.5]]
    U = _unitary(log, 3)
    new, history = Q.compile_unitary(U, max_cnots=4)
    assert len(history) - 1 == 2 and process_fidelity(U, _unitary(new, 3)) > 1 - 1e-5
    w = np.zeros(8)
    w[[1, 2, 4]] = 1/np.sqrt(3)
    new, history = Q.compile_state(w, 1e-6, max_cnots=5, pairs=[(0, 1), (1, 2)])
    assert abs(np.vdot(w, _unitary(new, 3)[:, 0]))**2 > 1 - 1e-5 and _cx(new) <= 3

"""
equivalence checking
"""
@pytest.mark.parametrize('names', [CLIFFORD_T, CLIFFORD, None], ids=['clifford+t', 'clifford', 'native'])
def test_equivalence_methods_agree_with_the_unitaries(names):
    rng = np.random.default_rng(8)
    decided = {}
    for t in range(8):
        n = 3
        log = _native(rng, n, 10) if names is None else _named(rng, n, 16, names)
        a = Circuit.from_log(n, log)
        good = Q.compile_circuit(a, verify=False).circuit
        for extra, equal in ([], True), ([[t % 3, 'T']], False), ([[0, 1, 'CX']], False):
            b = Circuit.from_log(n, list(good.visual) + extra)
            assert circuit_equivalence(a, b).accepted == equal
            for zero in (False, True):
                truth = circuit_equivalence(a, b, zero_input=zero).accepted
                for method in ('stabilizer', 'path_sum', 'decision_diagram', 'auto'):
                    try:
                        answer = circuit_equivalence(a, b, method=method, zero_input=zero).accepted
                    except ValueError:              # undecided
                        assert method in ('stabilizer', 'path_sum')
                        continue
                    decided[method] = decided.get(method, 0) + 1
                    assert answer == truth, (method, zero, extra)
    assert decided['decision_diagram'] == decided['auto'] == 48
    assert names is None or decided['path_sum'] > 10

def test_equivalence_of_large_circuits():
    n = 40                                                  # Toffoli ladder and its compiled version: 80 qubits
    up = [[0, 1, n, 'CCX']] + [[n + i - 1, i + 1, n + i, 'CCX'] for i in range(1, n - 2)]
    a = Circuit.from_log(2*n, up + [[2*n - 3, 2*n - 1, 'CX']] + up[::-1])
    r = Q.compile_circuit(a)
    assert r.after['t'] < r.before['t'] and r.after['cx'] < r.before['cx'] and r.verification.accepted
    wrong = Circuit.from_log(2*n, list(r.circuit.visual) + [[17, 'T']])
    assert not circuit_equivalence(a, wrong, method='path_sum').accepted
    assert not circuit_equivalence(a, wrong, method='auto').accepted
    a = Circuit.from_log(16, [[0, 1, 8, 'CCX']] + [[7 + i, i + 1, 8 + i, 'CCX'] for i in range(1, 6)])
    good = Q.compile_circuit(a, verify=False).circuit
    wrong = Circuit.from_log(16, list(good.visual) + [[12, 'T']])
    assert circuit_equivalence(a, good, method='decision_diagram').accepted
    assert not circuit_equivalence(a, wrong, method='decision_diagram').accepted
    with pytest.raises(ValueError):                         # undecided within the limit, never a wrong verdict
        circuit_equivalence(a, wrong, method='decision_diagram', max_nodes=20)

def test_equivalence_epsilon_and_errors():
    a, b = Circuit.from_log(2, [[0, 'RX', 0.5]]), Circuit.from_log(2, [[0, 'RX', 0.52]])
    r = circuit_equivalence(a, b, epsilon=0.02)
    assert r.accepted and abs(r.estimate - 2*np.sin(0.02/4)) < 1e-10
    assert abs(r['diamond_norm'] - 2*np.sin(0.02/2)) < 1e-10
    assert not circuit_equivalence(a, b, epsilon=0.005).accepted and not circuit_equivalence(a, b).accepted
    with pytest.raises(ValueError):
        circuit_equivalence(a, Circuit(3), method='auto')
    with pytest.raises(ValueError):
        circuit_equivalence(a, b, method='random', epsilon=0.1)
    with pytest.raises(ValueError):
        circuit_equivalence(a, b, method='nothing')

def test_circuit_unitary_of_a_log_equals_column_by_column():
    rng = np.random.default_rng(9)
    log = _native(rng, 4, 30) + [[0, 1, 2, 'Diffusion']]
    fast = _unitary(log, 4)
    slow = circuit_unitary(lambda w: replay(log, w), 4)
    assert np.allclose(fast, slow, atol=1e-12)

"""
regression tests of the bugs found on Dec 22, 2026
"""
def test_small_differences_are_never_accepted_nor_lost():
    for x in (1e-3, 1e-5, 1e-6, 3e-7, 1e-7):
        c, s = np.cos(x), -1j*np.sin(x)
        small = np.kron([[c, s], [s, c]], np.eye(2))
        gate = lambda M: [0, 1, 'U', {'controls': 0, 'matrix': np.asarray(M, dtype=complex)}]
        log = [gate(small), gate(np.eye(4))]                # cancel_gates compared traces: blind below 1e-5
        assert unitary_distance(_unitary(Q.cancel_gates(log), 2), _unitary(log, 2)) < 1e-10
        for log in ([[0, 'H'], [0, 'RX', x], [0, 'H']],     # one-qubit gates were rounded to Clifford gates at 1e-6
                    [[0, 1, 'CX'], [1, 'RX', np.pi + x], [0, 1, 'CX'], [0, 1, 'CP', np.pi], [1, 0, 'CX']]):
            r = Q.compile_circuit(Circuit.from_log(2, log))
            assert unitary_distance(_unitary(r.circuit.visual, 2), _unitary(log, 2)) < 1e-8
        a = Circuit.from_log(3, [[0, 1, 'CX'], [1, 'T'], [1, 2, 'CX'], [2, 'RY', 0.7]])
        b = Circuit.from_log(3, list(a.visual) + [[2, 'RX', x]])
        for method in ('unitary', 'decision_diagram', 'auto'):               # decision diagrams accepted x = 1e-4
            for zero in (False, True):
                r = circuit_equivalence(a, b, method=method, zero_input=zero)
                assert not r.accepted and circuit_equivalence(a, a, method=method, zero_input=zero).accepted
    assert Gate([0, 'RX', np.pi + 3e-7]).types[0] == 'X' and Gate([0, 'RZ', 1e-6]).types[0] == 'Z'

def test_random_circuits_with_angles_close_to_special_values():
    rng = np.random.default_rng(10)
    near = [1e-7, 1e-6, np.pi/2 + 1e-8, np.pi + 3e-7, np.pi/4 - 1e-6, np.pi, np.pi/2, 0.0, 2*np.pi]
    for _ in range(25):
        log = _named(rng, 3, 14, ('H', 'S', 'X', 'CX', 'SWAP', 'ISWAP', 'RX', 'RY', 'RZ', 'P'))
        log = [e + [float(rng.choice(near))] if e[-1] in ('RX', 'RY', 'RZ', 'P') else e for e in log]
        for options in (dict(), dict(level=1), dict(basis='zyz')):
            r = Q.compile_circuit(Circuit.from_log(3, log), **options)
            assert unitary_distance(_unitary(r.circuit.visual, 3), _unitary(log, 3)) < 1e-7

def test_zyz_angles_of_almost_diagonal_gates():
    from Qsun.Qqasm import u3_matrix, zyz_angles
    rng = np.random.default_rng(11)
    for e in (1e-7, 1e-9, 1e-11):
        for _ in range(20):
            U = random_unitary(rng, 2) @ np.diag(np.exp(1j*rng.uniform(0, 6, 2)))
            U = U @ np.array([[np.cos(e), -np.sin(e)], [np.sin(e), np.cos(e)]]) @ U.conj().T @ np.diag([1, 1j])
            assert unitary_distance(u3_matrix(*zyz_angles(U)[:3]), U) < 1e-13

def test_path_sum_leaves_tiny_phases_undecided():
    a = Circuit.from_log(20, [[q, q + 1, 'CX'] for q in range(19)])
    b = Circuit.from_log(20, list(a.visual) + [[3, 'P', 1e-8]])
    with pytest.raises(ValueError):                         # rounding or a real gate: not for path sums to say
        circuit_equivalence(a, b, method='path_sum')
    assert circuit_equivalence(a, b, method='auto', tolerance=1e-7).accepted
    assert not circuit_equivalence(a, Circuit.from_log(20, list(a.visual) + [[3, 'P', 1e-5]]), method='auto').accepted

def test_compiler_input_checks_and_one_qubit_diagonal():
    d = np.exp(1j*np.array([0.3, 1.9]))
    log = [[0, 'Diag', {'diagonal': d}], [0, 'H'], [0, 1, 'CX'], [1, 'Diag', {'diagonal': d}]]
    for basis in (None, 'cx', 'zyz'):
        assert Q.compile_circuit(Circuit.from_log(2, log), basis=basis).verification.accepted
    big = Circuit.from_log(40, [[0, 'RY', 1e-4], [0, 1, 'CX']])
    with pytest.raises(ValueError):                         # it asked for 2^40 amplitudes
        circuit_equivalence(big, big, zero_input=True)
    assert Q.compile_circuit(big, epsilon=0.01, zero_input=True).verification is None
    for f in (lambda: Q.approximate_one_qubit(np.array([[1, 1], [0, 1]]), 0.1), lambda: Q.compile_state(np.zeros(4))):
        with pytest.raises(ValueError):
            f()
