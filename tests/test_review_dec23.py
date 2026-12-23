# -*- coding: utf-8 -*-
"""
Created on Wednesday Dec 23, 2026

Regression tests for the review of December 23, 2026 (all the packages read against independent references)
"""
import itertools
import numpy as np
import pytest
from Qsun import Qgates
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, CRY, H, OR, RX, RY, RZ, S, T, Unitary
from Qsun.Qbackend import get_backend, set_backend
from Qsun.Qsimulator import Circuit, simulate
from Qsun.Qwave import Wavefunction

"""
core
"""
@pytest.mark.parametrize('fusion', [False, True])
def test_small_rotations_are_not_dropped(fusion):
    from Qsun import Qbackend
    before = Qbackend._STATE['fusion']
    Qbackend._STATE['fusion'] = fusion
    try:
        c = Qubit(12)
        H(c, 0)
        for _ in range(200):
            RZ(c, 0, 1e-5)
            c.amplitude
        a = np.asarray(c.amplitude).reshape(2, -1)
        assert np.isclose(2*np.imag(np.vdot(a[0], a[1])), np.sin(2e-3), rtol=1e-6)
    finally:
        Qbackend._STATE['fusion'] = before

def _angles():
    yield 0.7
    yield np.array(0.7)
    yield np.float32(0.7)
    try:
        import jax.numpy as jnp
        yield jnp.array([0.7, 1.0])[0]
    except ImportError:
        pass

def test_angles_given_as_arrays():
    from Qsun.Qnoise import NoiseModel, density_matrix
    expected = np.kron([np.cos(0.35)**2, np.sin(0.35)**2], [1, 0])
    for angle in _angles():
        w, c = Qubit(2), Circuit(2)
        RX(w, 0, angle)
        RX(c, 0, angle)
        for circuit in (w, c):
            assert isinstance(circuit.visual[0][-1], float)
            assert np.allclose([simulate(circuit, 'state_vector').probability(b) for b in ('00', '01', '10', '11')],
                               expected[[0, 1, 2, 3]], atol=1e-6)
        assert np.allclose(density_matrix(w, NoiseModel()).probabilities(), expected, atol=1e-6)
        assert 'rx(0.7' in w.to_qasm() or 'rx(0.69999' in w.to_qasm()

def test_collapse_of_a_state_that_is_not_normalized():
    c, s = round(np.cos(0.7), 4), round(np.sin(0.7), 4)
    from Qsun.Qmeas import collapse_one
    for seed in range(20000):
        w = Wavefunction(None, np.array([c, s, 0, 0], dtype=complex))
        np.random.seed(seed)
        assert collapse_one(w, 0) == 0
    assert np.isclose(np.linalg.norm(w.amplitude), 1)

def test_small_integer_qubit_indices():
    w = Qubit(10)
    H(w, np.int8(0))
    CNOT(w, np.int8(0), np.int8(9))
    H(Qubit(10), 0)
    assert np.isclose(abs(w.amplitude[0])**2, 0.5) and np.isclose(abs(w.amplitude[2**9 + 1])**2, 0.5)

def test_qasm_measurements_and_gate_names():
    from Qsun.Qqasm import from_qasm
    two = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[2]; '
    c = from_qasm(two + 'x q[0]; measure q[0]->c[0]; reset q[0]; measure q[0]->c[1];')
    assert c.qasm['mid_circuit_outcomes'] == {('c', 0): 1} and np.isclose(c.probabilities()[0], 1)
    three = 'OPENQASM 3; include "stdgates.inc"; qubit[2] q; x q[0]; '
    c = from_qasm(three + 'bit a = measure q[0]; bit b = measure q[1]; h q[0]; h q[1];')
    assert c.qasm['mid_circuit_outcomes'] == {('a', 0): 1, ('b', 0): 0} and c.qasm['registers']['cregs'] == {'a': 1, 'b': 1}
    c = from_qasm(three + 'bit[2] d = measure q;')
    assert c.qasm['measurements'] == [(0, ('d', 0)), (1, ('d', 1))]
    c = from_qasm('OPENQASM 2.0; include "qelib1.inc"; gate xgate a {x a;} qreg q[1]; xgate q[0]; gate hh a {h a;} hh q[0];')
    assert np.allclose(c.amplitude, np.array([1, -1])/np.sqrt(2))

"""
simulators and noise
"""
def test_exact_simulation_is_exact_or_refused():
    c = Circuit(40)
    for i in range(7):
        c.H(i).CNOT(i, 39 - i)
    for q in range(40):
        c.RY(q, 0.3)
    exact = np.cos(0.15)**(2*26)/2**7
    r = simulate(c, max_bond=16, max_terms=2**10, max_memory=2**20, exact=False)
    assert r.chosen_method == 'mps' and r.truncation_error > 0.1
    with pytest.raises(MemoryError, match='exact=False'):
        simulate(c, max_bond=16, max_terms=2**10, max_memory=2**20)
    assert np.isclose(simulate(c, max_bond=128, max_terms=2**10).probability('0'*40), exact)

def test_sparse_is_not_chosen_above_its_limit():
    rng, c = np.random.default_rng(0), Circuit(12)
    for q in range(11):
        c.H(q)
    for _ in range(30):
        a, b, t = (int(q) for q in rng.choice(11, 3, replace=False))
        c.CCNOT(a, b, t).T(t)
    from Qsun.Qperformance.Qanalysis import simulation_cost
    assert not simulation_cost(c, max_terms=2**8)['methods']['sparse']['applicable']           # 2^11 amplitudes are needed
    assert simulation_cost(c)['methods']['sparse']['applicable']
    r = simulate(c, max_terms=2**8)
    assert r.chosen_method != 'sparse'
    assert np.isclose(r.probability('0'*12), simulate(c, 'state_vector').probability('0'*12))

def test_noise_after_one_gate_name():
    from Qsun.Qnoise import NoiseModel, bit_flip
    for gates in ('CX', ['CX'], 'all', ('all',), 'two'):
        c = Qubit(2, noise=NoiseModel().add_all_qubit_error(bit_flip(1.0), gates))
        CNOT(c, 0, 1)
        assert np.allclose(c.probabilities(), [0, 0, 0, 1])
        c = Qubit(2, noise=NoiseModel().add_qubit_error(bit_flip(1.0), gates, [1]))
        CNOT(c, 0, 1)
        assert np.allclose(c.probabilities(), [0, 1, 0, 0])

def test_small_coherent_errors_in_trajectories():
    from Qsun.Qnoise import NoiseModel, coherent_rotation
    c = Qubit(1, noise=NoiseModel().add_all_qubit_error(coherent_rotation('Z', 1e-5), 'S'))
    H(c, 0)
    for _ in range(400):
        S(c, 0)
    assert np.isclose(2*np.imag(np.conj(c.amplitude[0])*c.amplitude[1]), np.sin(4e-3), rtol=1e-6)

"""
networks
"""
@pytest.mark.parametrize('n', [3, 5, 7])
def test_erasure_decoder_corrects_the_other_errors(n):
    """one erased qubit and k flips: the majority of the n - 1 other qubits (Z on the erased qubit fails half of the time)"""
    from Qsun.Qnetwork import repetition_code
    code = repetition_code(n, 'bit')
    for k in range((n - 1)//2):
        for flipped in itertools.combinations(range(1, n), k):
            assert code.erasure_failure_probability((0,), {q: 'X' for q in flipped}) == 0.5
    if n == 7:
        aware, unaware = (code.logical_error_rate(0.05, n_shots=20000, erased=np.eye(1, n, dtype=bool).repeat(20000, 0),
                                                  erasure_aware=a, seed=0)['logical_error_rate'] for a in (True, False))
        assert abs(aware - 0.5) < 0.015 and aware <= unaware + 0.015

@pytest.mark.parametrize('free', [(0,), (1, 3), (0, 2, 4)])
def test_erasure_table_has_minimum_weight_corrections(free):
    """every syndrome is solved, with the smallest number of errors on the qubits that are not erased (all the errors tried)"""
    from Qsun.Qnetwork import five_qubit_code, repetition_code, steane_code
    for code in (five_qubit_code(), steane_code(), repetition_code(7, 'bit'), repetition_code(6, 'phase')):
        others = [q for q in range(code.n) if q not in free]
        kind = np.array(list(itertools.product(range(4), repeat=code.n)), dtype=np.uint8)
        x, z = ((kind == 1) | (kind == 2)).astype(np.uint8), (kind >= 2).astype(np.uint8)
        best = np.full(2**len(code.stabilizers), 99)
        np.minimum.at(best, code._syndrome_index(x, z)[0], (kind[:, others] > 0).sum(axis=1))
        tx, tz = code._erasure_table(free)
        assert np.array_equal(code._syndrome_index(tx, tz)[0], np.arange(len(best)))
        assert np.array_equal((tx | tz)[:, others].sum(axis=1), best)

def test_erasure_decoder_of_a_long_code():
    """15 qubits, one erased: up to 6 flips of the 14 others are corrected, 8 are not"""
    from Qsun.Qnetwork import repetition_code
    code, rng = repetition_code(15, 'bit'), np.random.default_rng(0)
    for k, failure in ((4, 0.5), (6, 0.5), (8, 1.0)):
        assert code.erasure_failure_probability((3,), {int(q): 'X' for q in rng.choice(np.delete(np.arange(15), 3), k, replace=False)}) == failure

def test_misspelled_options_are_rejected():
    from Qsun.Qapplication.Qml import QSVC
    from Qsun.Qapplication.Qoptimization.Qmixers import XYMixer
    from Qsun.Qnetwork import grid_network, repetition_code
    from Qsun.Qnetwork.Qqec import qubit_pauli_noise
    from Qsun.Qnetwork.Qsampling import functional_sampling, route_sampling, spectral_objective
    from Qsun.Qperformance.Qanalysis import barren_plateau_scan
    from Qsun.Qperformance.Qverify import fidelity_test
    network, bell = grid_network(3, 3), np.array([1, 0, 0, 1])/np.sqrt(2)
    calls = {'kind': (lambda v: repetition_code(3, v), 'bit', 'phase', 'Bit'),
             'mode': (lambda v: qubit_pauli_noise(network, 0, [1, 2], v), 'teleport', 'direct', 'Teleport'),
             'fill': (lambda v: route_sampling(network, 5, [0, 1], fill=v, seed=0), 'snowball', 'random', 'Snowball'),
             'candidates': (lambda v: functional_sampling(network, 2, spectral_objective(), candidates=v, seed=0), 'neighbors', 'all', 'neighbours'),
             'pairs': (lambda v: XYMixer(3, 1, v), 'ring', 'complete', 'Ring'),
             'method': (lambda v: QSVC(method=v), 'svm', 'lssvm', 'LSSVM'),
             'cost': (lambda v: barren_plateau_scan([2, 3], cost=v, n_samples=3, seed=0), 'local', 'global', 'Local'),
             'bound': (lambda v: fidelity_test(bell, bell, method='shadow', n_snapshots=200, bound=v, seed=0), 'empirical', 'rigorous', 'Rigorous')}
    for name, (call, *right, wrong) in calls.items():
        for v in right:
            call(v)
        with pytest.raises(ValueError, match=name):
            call(wrong)

def test_purification_names_and_short_links():
    from Qsun.Qnetwork import RepeaterChain, purification_rounds
    for name in ('DEJMPS', 'xyz'):
        with pytest.raises(ValueError, match='protocol'):
            purification_rounds(0.8, 2, name)
    chain = RepeaterChain(0.99, [0.5, 0.5], [1e-9, 9e-9])
    assert np.isclose(chain.expected_time(), chain.simulate(200000, seed=1)['mean_time'], rtol=0.03)

def test_sampling_objectives():
    from Qsun.Qnetwork import waxman_network
    from Qsun.Qnetwork.Qsampling import functional_sampling, route_objective
    network = waxman_network(8, seed=1)
    objective = lambda net, sub: 20000 + 0.01*max(sub.node_list())
    assert all(set(functional_sampling(network, 2, objective, start=[0], candidates='all', seed=s)) == {0, 7} for s in range(4))
    assert route_objective([(1, 1)])(network, network.subnetwork([1, 2])) == 0

"""
data encoding
"""
def test_gradient_of_the_state_preparation_with_zeros():
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    from Qsun.Qencodes import Mottonen_encode
    before = get_backend()['name']
    set_backend('jax')
    try:
        for v in ([1.0, 2, 3, 4, 5], [1.0, 2, 0, 0], [1.0, 2, 3, 4]):
            a = np.array(v)
            value = jax.grad(lambda x: jnp.abs(Mottonen_encode(x).amplitude[0])**2)(jnp.array(v))
            exact = 2*a[0]*np.eye(len(a))[0]/(a @ a) - 2*a[0]**2*a/(a @ a)**2
            assert np.allclose(value, exact, atol=1e-5)
    finally:
        set_backend(before)

def test_fidelity_of_a_truncated_loader():
    from Qsun.Qencodes import MPSLoader
    x = np.random.default_rng(0).normal(size=2**8)
    loader = MPSLoader(x, max_bond=4, sweeps=3)
    exact = abs(np.vdot(x/np.linalg.norm(x), loader.circuit().amplitude))**2
    assert abs(loader.fidelity() - exact) < 1e-2 and loader.history_[-1] > exact + 0.05

def test_encoder_inputs():
    from Qsun.Qencodes import Mottonen_encode, dense_encode
    with pytest.raises(ValueError, match='even'):
        dense_encode([0.3, 0.5, 1.0])
    for size in (1e200, 1e-200):
        assert np.allclose(np.abs(Mottonen_encode([size, size]).amplitude), 2**-0.5)

"""
compiler
"""
def test_mapping_with_spare_qubits():
    from Qsun.Qcompiler import compile_circuit, coupling_edges
    bell = Circuit(2).H(0).CNOT(0, 1)
    for options in (dict(coupling_map=coupling_edges('line', 5), initial_layout=[0, 4]),
                    dict(coupling_map=[(0, 2), (2, 3), (3, 4), (4, 1)], trials=1)):
        r = compile_circuit(bell, **options)
        assert r.verification.accepted
        psi = r.circuit.to_wavefunction().amplitude.reshape((2,)*5)
        for bits in itertools.product((0, 1), repeat=2):
            index = [0]*5
            for q, b in zip(r.final_layout, bits):
                index[q] = b
            assert np.isclose(abs(psi[tuple(index)])**2, 0.5*(bits[0] == bits[1]))
    rng = np.random.default_rng(3)
    for seed in range(6):
        c = Circuit(3)
        for _ in range(8):
            a, b = (int(q) for q in rng.choice(3, 2, replace=False))
            c.CNOT(a, b).RY(a, float(rng.uniform(0, 6)))
        assert compile_circuit(c, coupling_map=coupling_edges('line', 5), initial_layout=[0, 4, 2]).verification.accepted
        assert compile_circuit(c, coupling_map=coupling_edges('line', 5), initial_layout=[4, 0, 2], absorb_swaps=True).verification.accepted

def test_clifford_t_basis_with_matrices():
    from Qsun.Qcompiler import compile_circuit
    c8, s8 = np.cos(np.pi/8), np.sin(np.pi/8)
    h, t = np.array([[1, 1], [1, -1]])/np.sqrt(2), np.diag([1, np.exp(1j*np.pi/4)])
    for M in (h, np.array([[c8, -s8], [s8, c8]]), t @ h @ t):
        c = Circuit(2)
        Unitary(c, [0], M)
        c.CNOT(0, 1)
        r = compile_circuit(c, basis='clifford+t', epsilon=0.1)
        names = {next(v for v in e if isinstance(v, str)) for e in r.circuit.visual}
        assert names <= {'CX', 'H', 'X', 'Y', 'Z', 'S', 'T', 'P'} and r.verification.accepted

def test_compiler_details():
    from Qsun.Qcompiler import compile_circuit
    from Qsun.Qcompiler.Qgate_tools import circuit_metrics
    from Qsun.Qcompiler.Qgridsynth import approximate_rz
    gate = {'H': np.array([[1, 1], [1, -1]])/np.sqrt(2), 'S': np.diag([1, 1j]), 'T': np.diag([1, np.exp(1j*np.pi/4)]),
            'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}
    gate['XS'], gate['P'] = gate['H'] @ gate['S'] @ gate['H'], np.diag([1, -1j])
    gate['RX'] = gate['H'] @ gate['P'] @ gate['H']                                          # the angles of P and RX are -pi/2
    for theta in (1.0, 3e5, -1e6):
        U = np.eye(2)
        for g in approximate_rz(theta, 1e-3):
            U = gate[g[0]] @ U
        V = np.diag([np.exp(-0.5j*theta), np.exp(0.5j*theta)])
        assert np.sqrt(max(0, 2 - abs(np.trace(U @ V.conj().T)))) < 1.01e-3
    r = compile_circuit(Circuit(2).ISWAP(0, 1), objective='gates', absorb_swaps=True)
    assert r.after['gates'] <= r.before['gates'] and r.verification.accepted
    controlled = lambda M: [[0, 1, 2, 'U', {'controls': 2, 'matrix': np.asarray(M, dtype=complex)}]]
    assert circuit_metrics(controlled(np.eye(2)))['cx'] == 0 and circuit_metrics(controlled(-np.eye(2)))['cx'] > 0

"""
verification
"""
@pytest.mark.parametrize('method, n, k, angle', [('stabilizer', 2, 3000, 9e-10), ('path_sum', 2, 5000, 6e-9), ('path_sum', 17, 5000, 6e-9),
                                                 ('decision_diagram', 2, 3000, 1e-10), ('auto', 2, 3000, 9e-10), ('auto', 17, 3000, 6e-9)])
def test_many_small_rotations_are_not_ignored(method, n, k, angle):
    from Qsun.Qperformance.Qverify import circuit_equivalence
    a, b = Circuit(n).H(0), Circuit(n).H(0)
    for _ in range(k):
        b.RZ(0, angle)
    try:
        assert not circuit_equivalence(a, b, method=method).accepted
    except ValueError:                                       # undecided is allowed, a wrong proof is not
        pass
    assert circuit_equivalence(a, a.copy(), method=method).accepted

def test_circuits_with_different_sizes():
    from Qsun.Qperformance.Qverify import circuit_equivalence
    for options in (dict(method='random'), dict(zero_input=True), dict(method='unitary')):
        with pytest.raises(ValueError, match='different numbers of qubits'):
            circuit_equivalence(Circuit(1).H(0), Circuit(3).H(0), **options)

def test_cross_check_sees_the_export_and_all_the_gates(monkeypatch):
    pytest.importorskip('qiskit')
    from Qsun import Qqasm
    from Qsun.Qperformance.Qverify import cross_check
    c, d = Qubit(1), Qubit(3)
    H(c, 0); T(c, 0); H(c, 0)
    for q in range(3):
        H(d, q)
        RY(d, q, 0.3 + q)
    OR(d, 0, 1, 2)
    CRY(d, 2, 0, 0.4)
    assert cross_check(c)['agree'] and cross_check(d)['agree']
    with monkeypatch.context() as m:
        m.setitem(Qqasm._SIMPLE, 'T', 's')
        assert not cross_check(c)['agree']
    correct = Qgates.OR
    def wrong(wavefunction, *qubits):
        correct(wavefunction, *qubits)
        wavefunction.amplitude[...] *= np.exp(1j*np.arange(len(wavefunction.amplitude)))
    monkeypatch.setattr(Qgates, 'OR', wrong)
    assert not cross_check(d)['agree']

def test_samples_to_distinguish_with_the_midpoint():
    from math import comb
    from Qsun.Qperformance.Qverify import samples_to_distinguish
    for p, q in ((1.0, 0.7), (0.8, 0.2), (0.35, 0.05)):
        N = samples_to_distinguish(p - q, 0.05)
        above = lambda x: sum(comb(N, k)*x**k*(1 - x)**(N - k) for k in range(N + 1) if k > N*(p + q)/2)
        assert 1 - above(p) <= 0.05 and above(q) <= 0.05

"""
analysis and data complexity
"""
def test_expressibility_of_a_circuit_without_parameters():
    from Qsun.Qperformance.Qanalysis import expressibility
    def fixed(theta):
        c = Qubit(2)
        H(c, 0)
        H(c, 1)
        return c
    assert np.isclose(expressibility(fixed, 1, 20, seed=0), 3*np.log(75))

def test_magic_and_lie_algebra_of_small_operators():
    from Qsun.Qperformance.Qanalysis import DynamicalLieAlgebra, stabilizer_renyi_entropy
    for alpha in (0, 0.5, 1, 2):
        assert abs(stabilizer_renyi_entropy(Qubit(2), alpha=alpha)) < 1e-9
    c = Qubit(1)
    H(c, 0); T(c, 0)
    assert np.isclose(stabilizer_renyi_entropy(c, alpha=0), np.log2(3) - 1)               # I, X and Y are not zero
    g = DynamicalLieAlgebra(['XI', 'ZI'])
    for size in (1, 1e-5, 1e-9):
        assert g.contains([(size, 'YI')]) and not g.contains([(size, 'ZZ')])
    assert g.contains(np.eye(4)/4)

def test_data_complexity_details():
    from Qsun.Qperformance.Qdata import Classical
    from Qsun.Qperformance.Qdata.Quantum import encode_dataset
    from Qsun.Qperformance.Qdata.Quantum.Qresources import mps_bond_dimension
    X_ = np.random.default_rng(0).normal(size=(150, 3))
    for f in (Classical.intrinsic_dim_twonn, Classical.differential_entropy):
        assert np.isclose(f(X_), f(X_ + 1e9), rtol=1e-3)
    assert 2 < Classical.intrinsic_dim_twonn(X_, fraction=1.0) < 4
    assert encode_dataset(np.random.default_rng(1).normal(size=(4, 12)), n_qubits=6).shape == (4, 64)
    ghz = np.zeros(8)
    ghz[[0, 7]] = 2**-0.5
    assert mps_bond_dimension(ghz, epsilon=0) == 2

"""
algorithms, optimization, learning
"""
@pytest.mark.parametrize('scale', [1, 1e-9, 1e9])
def test_linear_systems_do_not_depend_on_the_scale(scale):
    from Qsun.Qapplication.Qalgorithm import hhl, qsvt_linear_solver
    A, b = np.array([[2.0, 1], [0, 1]])*scale, np.array([1.0, 1])
    exact = np.linalg.solve(A, b)
    for x in (hhl(A, b, n_clock=8)['x'], qsvt_linear_solver(A, b)['x']):
        assert np.linalg.norm(x - exact) < 0.01*np.linalg.norm(exact)

@pytest.mark.parametrize('scale, offset', [(1, 0), (1, 1e6), (1e-9, 0), (1e9, -1e9)])
def test_optimal_solutions_of_any_scale(scale, offset):
    from Qsun.Qapplication.Qoptimization import QAOA
    from Qsun.Qapplication.Qoptimization.Qqubo import brute_force, qubo_diagonal, quantum_annealing
    Q = np.diag([-1.0, -2.0])*scale
    assert list(brute_force(Q, offset)[0]) == ['11']
    q = QAOA(qubo_diagonal(Q, offset), iterations=2, n_restarts=1, seed=0).run()
    assert np.isclose(q.success_probability_, q.probabilities_[3])
    circuit, _, success = quantum_annealing(Q, offset, total_time=1, steps=10)
    assert np.isclose(success, circuit.probabilities()[3])
    assert set(brute_force([[-(0.1 + 0.2), 1], [0, -0.3]])[0]) == {'01', '10'}                   # equal up to rounding

def test_adapt_vqe_without_room_for_a_pair():
    from Qsun.Qapplication.Qoptimization.Qadapt import AdaptVQE
    short, long = (AdaptVQE([(1, 'ZI'), (1, 'IZ')], 'local', max_operators=m).run() for m in (1, 4))
    assert not short.converged_ and long.converged_ and np.isclose(long.energy_, -2)

def test_matrix_of_three_nodes_with_an_error():
    from Qsun.Qapplication.Qoptimization.Qpauli_encoding import PauliCorrelationMaxCut
    with pytest.raises(ValueError, match='symmetric'):
        PauliCorrelationMaxCut([[0, 5, 1], [0, 0, 2], [0, 0, 0]])

def test_svm_warning_and_scale():
    from Qsun.Qapplication.Qml.Qsvm import smo
    rng = np.random.default_rng(0)
    X_, y = rng.normal(size=(60, 2)), rng.choice([-1.0, 1.0], 60)
    K = np.exp(-((X_[:, None] - X_[None])**2).sum(-1))
    with pytest.warns(RuntimeWarning, match='converge'):
        smo(K, y, 1e6, max_iterations=200)
    y = np.repeat([1.0, -1.0], [45, 15])
    signs = [np.sign(K @ (a*y) + b) for a, b in (smo(K, y, C) for C in (1e-7, 1e-10))]
    assert np.array_equal(*signs) and np.all(signs[0] == 1)                               # both predict the majority

"""
physics
"""
def test_krylov_with_few_shots():
    from Qsun.Qapplication.Qoptimization import heisenberg
    from Qsun.Qapplication.Qphysics.Qmany_body import basis_state, krylov_diagonalization
    for shots, dimension in ((4, 1), (100, 12)):
        r = krylov_diagonalization(heisenberg(4), basis_state('0101'), dimension, shots=shots, seed=0)
        assert r['rank'] >= 1 and np.isfinite(r['energy'])

def test_equations_with_complex_data():
    """linear equations: the solution for u + i v is the solution for u plus i times the one for v"""
    from Qsun.Qapplication.Qphysics.Qpde import HeatEquation, MaxwellEquation, WaveEquation
    x = np.arange(8)/8
    u, v = np.cos(2*np.pi*x), np.sin(2*np.pi*x) + 0.3
    heat, wave = HeatEquation(3, 0.1), WaveEquation(3)
    for solve in (lambda f: heat.solve(f, 0.05)['u'], lambda f: heat.classical(f, 0.05), lambda f: wave.solve(f, 0*x, 0.2)['u'],
                  lambda f: wave.solve(0*x, f, 0.2)['v']):
        assert np.allclose(solve(u + 1j*v), solve(u) + 1j*solve(v), atol=1e-9) and not np.iscomplexobj(solve(u))
    maxwell, E = MaxwellEquation((2, 2)), np.random.default_rng(0).normal(size=(2, 4, 4))
    r, a, b = (maxwell.solve(f, t=0.1) for f in (E[0] + 1j*E[1], E[0], E[1]))
    assert np.allclose(r['Hx'], a['Hx'] + 1j*b['Hx']) and np.isclose(r['energy'], a['energy'] + b['energy'])

def test_shift_and_empty_trajectory():
    from Qsun.Qapplication.Qoptimization import heisenberg
    from Qsun.Qapplication.Qphysics.Qmany_body import basis_state
    from Qsun.Qapplication.Qphysics.Qopen_systems import ThermalPreparation
    from Qsun.Qapplication.Qphysics.Qpde.Qlchs import LCHS
    plain, shifted = LCHS(np.diag([2.0, 3.0])), LCHS(np.diag([2.0, 3.0]), shift=-1.5)
    a, b = (s.solve(np.ones(2), 0.5) for s in (plain, shifted))
    assert shifted.shift == -1.5 and np.allclose(b['u'], np.exp([-1.0, -1.5]), atol=2e-3)
    assert b['success_probability'] > a['success_probability']
    r = ThermalPreparation(heisenberg(2), beta=1.0).trajectory(basis_state('01'), cycles=0)
    assert len(r['energies']) == 0 and np.isclose(np.linalg.norm(r['state']), 1)

def test_structure_factor_of_any_state():
    """real part of the double sum over the eigenstates, for a ground state and for a random state"""
    from Qsun.Qapplication.Qphysics.Qmany_body import structure_factor
    P = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Z': np.diag([1, -1])}
    word = lambda s: np.kron(np.kron(P[s[0]], P[s[1]]), P[s[2]])
    terms = [(1.0, 'XXI'), (1.0, 'IXX'), (0.7, 'ZII'), (0.4, 'IZI'), (0.9, 'IIZ')]
    E, V = np.linalg.eigh(sum(c*word(p) for c, p in terms))
    q, w, eta = 0.8, np.linspace(-6, 6, 25), 0.2
    O = V.conj().T @ sum(np.exp(1j*q*j)*word('I'*j + 'Z' + 'I'*(2 - j)) for j in range(3)) @ V
    rng = np.random.default_rng(0)
    psi = rng.normal(size=8) + 1j*rng.normal(size=8)
    for state in (V[:, 0], psi/np.linalg.norm(psi)):
        a = V.conj().T @ state
        peak = lambda x: np.exp(-x**2/2/eta**2)/np.sqrt(2*np.pi)/eta
        exact = sum(np.conj(a[m]*O[k, m])*(O @ a)[k]*peak(w - E[k] + E[m]) for m in range(8) for k in range(8)).real/3
        assert np.allclose(structure_factor(terms, state, [q], w, 'Z', eta)[0], exact, atol=1e-6)

"""
finance
"""
@pytest.mark.parametrize('sigma, T_', [(0.2, 1), (0.8, 3), (1.5, 2)])
def test_quantum_price_with_a_large_volatility(sigma, T_):
    from Qsun.Qapplication.Qfinance.Qoption_pricing import SchrodingerisedOption
    option = SchrodingerisedOption(100, 100, 0.05, sigma, T_, n_qubits=5)
    assert np.isclose(option.quantum_price()['price'], option.exact_price(), rtol=3e-3)

def test_quantum_price_warns_when_it_is_wrong():
    from Qsun.Qapplication.Qfinance.Qoption_pricing import SchrodingerisedOption
    option = SchrodingerisedOption(100, 100, 0.05, lambda S: min(20/S, 1.0), 1.0)
    with pytest.warns(RuntimeWarning, match='not accurate'):
        option.quantum_price()

def test_heston_digital_option_and_small_parameters():
    from Qsun.Qapplication.Qfinance.Qoption_pricing import HestonOption, black_scholes
    from Qsun.Qapplication.Qfinance.Qoption_pricing.Qheston import heston_price
    market = dict(S0=100, r=0.05, v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7, T=1)
    for K in (80, 100, 120):
        slope = (heston_price(K=K - 0.01, **market) - heston_price(K=K + 0.01, **market))/0.02
        assert np.isclose(heston_price(K=K, kind='digital', **market), slope, atol=1e-5)
    option = HestonOption(K=100, kind='digital', price_qubits=8, **market)
    assert abs(option.exact_price() - option.reference_price()) < 0.02
    with pytest.raises(ValueError):
        heston_price(K=100, kind='xyz', **market)
    for xi in (0.1, 1e-3, 1e-5):                            # deterministic variance in the limit
        option = HestonOption(100, 100, 0.02, 0.09, 2, 0.04, xi, -0.7, 1, n_steps=4, price_qubits=9)
        assert abs(option.exact_price() - option.reference_price()) < 0.1
    assert np.isclose(heston_price(100, 100, 0.02, 1e-4, 1, 1e-4, 1e-4, 0, 0.003), black_scholes(100, 100, 0.02, 0.01, 0.003, 'call'),
                      atol=1e-4)

@pytest.mark.parametrize('n_qubits', [2, 3, 4])
def test_greeks_with_few_qubits(n_qubits):
    from Qsun.Qapplication.Qfinance.Qoption_pricing import quantum_greeks
    g = quantum_greeks(100, 10, 0.05, 0.2, 1, n_qubits=n_qubits, seed=1)
    assert abs(g['delta'] - 1) < g['resolution']['delta']

def test_finance_data_and_risk(tmp_path):
    from Qsun.Qapplication.Qfinance.Qfraud_detection import QuantumOneClassSVM
    from Qsun.Qapplication.Qfinance.Qgenerative import rank_transform
    from Qsun.Qapplication.Qfinance.Qmarket_data import load_prices
    from Qsun.Qapplication.Qfinance.Qoption_pricing import MultiAssetOption
    from Qsun.Qapplication.Qfinance.Qportfolio.Qetf import ETFOptimizer, random_etf
    from Qsun.Qapplication.Qfinance.Qrisk.Qderivative_risk import DerivativePortfolioRisk
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(40, 2)), rng.normal(size=(40, 6))
    again, fresh = QuantumOneClassSVM(0.1, 'rbf').fit(a).fit(b), QuantumOneClassSVM(0.1, 'rbf').fit(b)
    assert np.allclose(again.score_samples(b), fresh.score_samples(b))
    ties = (rng.random((3000, 2)) < 0.1).astype(float)
    assert np.isclose(np.corrcoef(rank_transform(ties).T)[0, 1], np.corrcoef(ties.T)[0, 1])
    assert np.allclose(rank_transform(np.array([[1.0], [2], [2], [3]]))[:, 0], [0.125, 0.5, 0.5, 0.875])
    file = tmp_path/'prices.csv'
    file.write_text('Date,Close\n2024-10-1,3\n2024-1-5,1\n2024-2-1,2\n')
    assert list(load_prices(file, 'Close')[1]) == [1, 2, 3]
    for seed in range(4):
        W, targets, A, c = random_etf(8, seed=seed)
        assert ETFOptimizer(W, targets, A*1e-4, c*1e-4).solve_exact()['selection'] == ETFOptimizer(W, targets, A*1e4, c*1e4).solve_exact()['selection']
    assert np.all(ETFOptimizer(W, 0*targets, A, c).penalty > 0)
    risk = DerivativePortfolioRisk([(1, 'stock', None, None)], 100, 0.05, 0.2, 0.25, n_qubits=3)
    nested = risk.nested_monte_carlo(0.95, 200000, 2, seed=0)
    assert np.isclose(nested['var'], risk.var()) and np.isclose(nested['cvar'], risk.cvar(), rtol=0.02)
    same = MultiAssetOption([100, 100], 100, 0.05, [0.2, 0.2], 1, correlation=1.0, kind='exchange')
    assert same.closed_form() == 0
