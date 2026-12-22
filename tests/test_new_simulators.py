# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tests of the simulators added on Dec 22, 2026 (tensor network, decision diagram, Feynman, Schrodinger-Feynman, Pauli
propagation, matchgate, reversible, density matrix, low rank, Pauli frame, trajectories) against the dense state vector
or the dense density matrix
"""
import numpy as np
import pytest
from Qsun import Qgates as G
from Qsun.Qcircuit import Qubit
from Qsun.Qmeas import pauli_string_expectation
from Qsun.Qperformance.Qanalysis import simulation_cost
from Qsun.Qnoise import NoiseModel, amplitude_damping, density_matrix, depolarizing
from Qsun.Qsimulator import (METHODS, NOISY_METHODS, Circuit, DecisionDiagramSimulator, FeynmanSimulator, LowRankSimulator,
                             MatchgateSimulator, PauliFrameSimulator, PauliPropagationSimulator, ReversibleSimulator,
                             SchrodingerFeynmanSimulator, TensorNetworkSimulator, TrajectorySimulator,
                             choose_noisy_method, simulate)
from test_simulators import CLIFFORD, GENERAL, _random_pair

def _bits(n):
    return [format(i, f'0{n}b') for i in range(2**n)]

def _total_variation(states, counts, p):
    q = np.zeros(len(p))
    q[[int(s, 2) for s in states]] = np.asarray(counts)/np.sum(counts)
    return 0.5*np.abs(p - q).sum()

PURE = [('tensor_network', 20), ('decision_diagram', 30), ('feynman', 14), ('schrodinger_feynman', 10)]

@pytest.mark.parametrize('method, gates', PURE)
def test_pure_simulators_match_the_state_vector(method, gates):
    rng = np.random.default_rng(1)
    for n in (3, 4, 5):
        wf, lazy = _random_pair(n, gates, rng, GENERAL)
        psi = np.asarray(wf.amplitude)
        sim = simulate(lazy, method)
        assert sim.chosen_method == method and method in METHODS
        assert np.allclose(sim.amplitude(_bits(n)), psi, atol=1e-9)              # with the global phase
        assert np.allclose(sim.statevector(), psi, atol=1e-9)
        for _ in range(3):
            P = ''.join(rng.choice(list('IXYZ'), n))
            assert abs(sim.expectation(P) - pauli_string_expectation(wf, P).real) < 1e-9
        states, counts = sim.sample(4000, seed=2)
        assert _total_variation(states, counts, np.abs(psi)**2) < 0.08

def test_tensor_network_slicing_batches_and_gate_by_gate_sampling():
    rng = np.random.default_rng(2)
    wf, lazy = _random_pair(5, 25, rng, GENERAL)
    psi = np.asarray(wf.amplitude)
    sliced = TensorNetworkSimulator(5, max_size=8).run(lazy.visual)
    assert abs(sliced.amplitude('01101') - psi[0b01101]) < 1e-10 and sliced.last_plan['slices'] > 1
    sim = TensorNetworkSimulator(5).run(lazy.visual)
    assert np.allclose(sim.batch_amplitudes('?1?0?'), psi.reshape([2]*5)[:, 1, :, 0, :].reshape(-1), atol=1e-10)
    sim.dense_limit = 0                                     # no dense fallback
    states, counts = sim.sample(3000, seed=0)
    assert _total_variation(states, counts, np.abs(psi)**2) < 0.08

def test_tensor_network_large_shallow_circuit_against_mps():
    n = 40
    c = Circuit(n)
    rng = np.random.default_rng(3)
    for layer in range(4):
        for q in range(n):
            c.RY(q, float(rng.uniform(0, 3)))
        for q in range(layer % 2, n - 1, 2):
            c.CNOT(q, q + 1)
    tn, mps = simulate(c, 'tensor_network'), simulate(c, 'mps')
    bits = ''.join(rng.choice(list('01'), n))
    assert abs(tn.amplitude(bits) - mps.amplitude(bits)) < 1e-12
    P = 'I'*18 + 'ZXZ' + 'I'*19
    assert abs(tn.expectation(P) - mps.expectation(P)) < 1e-10
    assert abs(simulate(c, 'pauli_propagation').expectation(P) - mps.expectation(P)) < 1e-10

def test_decision_diagram_sizes_and_compaction():
    n = 60
    ghz = Circuit(n)
    ghz.H(0)
    for q in range(n - 1):
        ghz.CNOT(q, q + 1)
    sim = simulate(ghz, 'decision_diagram')
    assert sim.size == 2*n - 1 and abs(sim.expectation('X'*n) - 1) < 1e-10
    assert set(sim.sample(200, seed=0)[0]) == {'0'*n, '1'*n}
    wf, lazy = _random_pair(5, 60, np.random.default_rng(4), GENERAL)
    small = DecisionDiagramSimulator(5, table_limit=60).run(lazy.visual)
    assert np.allclose(small.statevector(), np.asarray(wf.amplitude), atol=1e-8)

def test_feynman_deep_circuit_with_few_branching_gates_and_cut():
    n = 24                                                  # two halves joined by two gates
    c = Circuit(n)
    rng = np.random.default_rng(5)
    for q in range(n):
        c.RY(q, float(rng.uniform(0, 3)))
    for q in range(n - 1):
        c.CNOT(q, q + 1)
    c.CPhase(11, 12, 0.7)
    ref = simulate(c, 'mps')
    sim = SchrodingerFeynmanSimulator(n, cut=12).run(c.visual)
    bits = ['01'*12, '0'*n]
    assert np.allclose(sim.amplitude(bits), [ref.amplitude(b) for b in bits], atol=1e-12)
    f = Circuit(100)                                        # 2 Hadamard gates on 100 qubits
    f.H(0).CNOT(0, 99).T(99).H(0)
    amplitude = FeynmanSimulator(100).run(f.visual).amplitude('0'*100)
    assert abs(amplitude - 0.5) < 1e-12

def test_pauli_propagation_truncation_bound():
    rng = np.random.default_rng(6)
    wf, lazy = _random_pair(5, 30, rng, GENERAL)
    for P in ('ZIIII', 'XZIIY'):
        exact = pauli_string_expectation(wf, P).real
        sim = PauliPropagationSimulator(5, threshold=0.05).run(lazy.visual)
        assert abs(sim.expectation(P) - exact) <= sim.truncation_error + 1e-12
        assert abs(PauliPropagationSimulator(5).run(lazy.visual).expectation(P) - exact) < 1e-10
    with pytest.raises(NotImplementedError):
        PauliPropagationSimulator(40).run([[0, 'H']]).amplitude('0'*40)

def test_matchgate_simulator():
    rng = np.random.default_rng(7)
    XY = np.kron([[0, 1], [1, 0]], [[0, -1j], [1j, 0]])
    for n in (2, 4, 5):
        c = Qubit(n)
        for _ in range(30):
            q, a, k = int(rng.integers(n - 1)), float(rng.uniform(0, 6)), int(rng.integers(6))
            [lambda: G.RZ(c, q, a), lambda: G.X(c, q), lambda: G.ISWAP(c, q + 1, q), lambda: G.SISWAP(c, q, q + 1),
             lambda: G.T(c, q + 1), lambda: G.Unitary(c, [q, q + 1], np.cos(a)*np.eye(4) + 1j*np.sin(a)*XY)][k]()
        sim = MatchgateSimulator(n).run(c.visual)
        p = np.abs(np.asarray(c.amplitude))**2
        assert np.allclose(sim.probability(_bits(n)), p, atol=1e-10)
        for _ in range(20):
            P = ''.join(rng.choice(list('IXYZ'), n))
            assert abs(sim.expectation(P) - pauli_string_expectation(c, P).real) < 1e-10
        assert _total_variation(*sim.sample(4000, seed=0), p) < 0.08
    with pytest.raises(ValueError):
        MatchgateSimulator(3).run([[0, 'H']])

def test_reversible_simulator_and_truth_table():
    wf, lazy = _random_pair(5, 40, np.random.default_rng(8), ['X', 'CX', 'CCX', 'SWAP', 'CZ', 'T', 'CSWAP', 'OR', 'Y'])
    assert np.allclose(ReversibleSimulator(5).run(lazy.visual).statevector(), np.asarray(wf.amplitude), atol=1e-12)
    half_adder = Circuit(3)
    half_adder.CCNOT(0, 1, 2).CNOT(0, 1)
    table = ReversibleSimulator.truth_table(half_adder, ['000', '010', '100', '110'])
    assert [''.join(str(int(b)) for b in row) for row in np.asarray(table[0] if isinstance(table, tuple) else table)] == \
        ['000', '010', '110', '101']
    big = Circuit(20000)
    big.X(0)
    for q in range(19999):
        big.CNOT(q, q + 1)
    assert simulate(big).chosen_method in ('reversible', 'stabilizer', 'sparse')
    assert simulate(big, 'reversible').bits == '1'*20000

def test_noisy_simulators_match_the_density_matrix():
    rng = np.random.default_rng(9)
    model = NoiseModel().add_all_qubit_error(amplitude_damping(0.05), ['all'])
    model.add_all_qubit_error(depolarizing(0.04, 2), ['two']).add_readout_error(0.02, 0.05)
    wf, lazy = _random_pair(4, 20, rng, GENERAL)
    ref = density_matrix(wf, model)
    paulis = [''.join(rng.choice(list('IXYZ'), 4)) for _ in range(12)]
    for method in ('density_matrix', 'low_rank', 'pauli_propagation'):
        sim = simulate(lazy, method, noise=model)
        assert max(abs(sim.expectation(P) - ref.expectation(P)) for P in paulis) < 1e-9, method
    low = LowRankSimulator(4, model, max_rank=6).run(lazy.visual)
    assert max(abs(low.expectation(P) - ref.expectation(P)) for P in paulis) <= low.truncation_error + 1e-9
    sim = TrajectorySimulator(4, model, 1500, 0).run(lazy.visual)
    for P in paulis[:4]:
        assert abs(sim.expectation(P) - ref.expectation(P)) < 5*sim.stderr + 1e-9
    assert simulate(lazy, noise=model).chosen_method == 'density_matrix'
    with pytest.raises(ValueError):
        simulate(lazy, 'mps', noise=model)
    with pytest.raises(ValueError):
        simulate(lazy, noise=model, optimize=True)

def test_pauli_frames_on_stabilizer_circuits():
    model = NoiseModel().add_all_qubit_error(depolarizing(0.05), ['all']).add_all_qubit_error(depolarizing(0.04, 2), ['two'])
    ghz = Circuit(4)
    ghz.H(0).CNOT(0, 1).CNOT(1, 2).CNOT(2, 3).S(3).S(3)
    ref = density_matrix(ghz.to_wavefunction(), model)
    sim = PauliFrameSimulator(4, model, shots=40000, seed=1).run(ghz.visual)
    values = {P: ref.expectation(P) for P in ('ZZII', 'IIZZ', 'XXXX', 'YYXX', 'ZIIZ')}
    assert min(abs(v) for v in values.values()) > 0.5       # stabilizers of the ideal state: a non-trivial check
    for P, v in values.items():
        assert abs(sim.expectation(P) - v) < 0.025
    p = np.real(np.diag(ref.rho))
    assert _total_variation(*sim.sample(40000, seed=0), p) < 0.03
    big = Circuit(200)
    big.H(0)
    for q in range(199):
        big.CNOT(q, q + 1)
    assert choose_noisy_method(big, model) == 'pauli_frame' and 'pauli_frame' in NOISY_METHODS
    big.T(0)                                                # not Clifford, too large for trajectories
    assert choose_noisy_method(big, model) == 'pauli_propagation'

def test_task_optimize_inverse_and_wavefunction():
    rng = np.random.default_rng(10)
    wf, lazy = _random_pair(4, 25, rng, GENERAL)
    psi = np.asarray(wf.amplitude)
    for method in ('auto', 'state_vector', 'tensor_network'):
        state = simulate(lazy, method, optimize=True).statevector()
        assert abs(abs(np.vdot(state, psi)) - 1) < 1e-9
    real = lazy.to_wavefunction()
    assert np.allclose(np.asarray(real.amplitude), psi, atol=1e-10) and len(real.visual) == len(lazy.visual)
    both = Circuit.from_log(4, list(lazy.visual) + list(lazy.inverse().visual))
    assert abs(abs(simulate(both, 'state_vector').amplitude('0000')) - 1) < 1e-9
    with pytest.raises(ValueError):
        simulate(lazy, task='phase')
    grid = Circuit(36)                                      # a 6 x 6 grid of depth 4: too entangled for exact MPS of low cost
    for q in range(36):
        grid.H(q)
    for i in range(6):
        for j in range(5):
            grid.CPhase(6*i + j, 6*i + j + 1, np.pi)
            grid.CPhase(6*j + i, 6*j + i + 6, np.pi)
    for q in range(36):
        grid.RX(q, 0.3 + 0.1*q)
    sim = simulate(grid, task='amplitude')
    assert sim.chosen_method in METHODS
    assert abs(sim.amplitude('0'*36) - simulate(grid, 'tensor_network').amplitude('0'*36)) < 1e-12

def test_to_wavefunction_applies_noise_once(backend):
    c = Circuit(2)
    c.H(0).CNOT(0, 1).RY(1, 0.3)
    w = c.to_wavefunction()
    ref = Qubit(2)
    G.H(ref, 0), G.CNOT(ref, 0, 1), G.RY(ref, 1, 0.3)
    assert np.allclose(np.asarray(w.amplitude), np.asarray(ref.amplitude), atol=1e-6)

"""
regression tests of the bugs found on Dec 22, 2026
"""
def test_zero_shots_and_lists_of_bitstrings():
    c = Circuit(2)
    c.X(0)
    for method in ('decision_diagram', 'reversible', 'tensor_network', 'feynman', 'schrodinger_feynman', 'matchgate',
                   'pauli_propagation'):
        sim = simulate(c, method)
        states, counts = sim.sample(0, seed=0)
        assert len(states) == len(counts) == 0 and counts.dtype.kind == 'i'
        assert np.allclose(np.abs(sim.amplitude(['10', '00'])), [1, 0]) and sim.expectation('zi') == -1

def test_cost_of_a_large_dense_circuit():
    rng = np.random.default_rng(11)
    c = Circuit(200)
    for _ in range(1000):
        a, b = (int(q) for q in rng.choice(200, 2, replace=False))
        c.H(a).T(b).CNOT(a, b)
    for task in ('amplitude', 'expectation'):               # OverflowError, or minutes of contraction planning
        assert simulation_cost(c, task=task)['methods']['tensor_network']['operations'] == np.inf
    with pytest.raises(MemoryError):
        simulate(c, 'tensor_network').amplitude('0'*200)

def test_schrodinger_feynman_with_more_paths_than_amplitudes():
    c = Circuit(4)
    for layer in range(11):                                 # 2^11 paths on 4 qubits
        c.RY(1, 0.3 + layer).RX(2, 0.7*layer).CNOT(1, 2)
    c.H(0).CNOT(0, 1).CNOT(2, 3)
    ref = simulate(c, 'state_vector')
    sim = SchrodingerFeynmanSimulator(4, cut=2).run(c.visual)
    A, B = sim._factors()
    assert sim.paths == 2**11 and A.shape[1] == B.shape[1] == 4               # was 2048 x 2048 Gram matrices
    for P in ('ZZII', 'IXXI', 'YIZX'):
        assert abs(sim.expectation(P) - ref.expectation(P)) < 1e-10
    assert _total_variation(*sim.sample(4000, seed=0), np.abs(ref.statevector())**2) < 0.08
