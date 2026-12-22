# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tests of the ansaetze, adaptive algorithms, mixers and encodings of Qsun.Qapplication.Qoptimization (exact references)
"""
import numpy as np
import pytest
from Qsun.Qwave import basis_bits
from Qsun.Qapplication.Qoptimization import (ANSATZE, MIXERS, AdaptQAOA, AdaptVQE, PauliCircuit, PauliCorrelationMaxCut,
                                             PauliOperator, QAOA, QWOA, VQE, bfgs, brickwork, build_ansatz, build_mixer,
                                             dicke_state_circuit, expectation, fermi_hubbard, finite_difference_gradient,
                                             ground_state, hamiltonian_matrix, hamiltonian_variational,
                                             hardware_efficient, hardware_efficient_ansatz, heisenberg, hydrogen_molecule,
                                             mixer_pool, natural_gradient, number_operator, operator_pool, qubo_diagonal,
                                             recursive_qaoa, rotosolve, symmetry_preserving, transverse_field_ising, uccsd)
from Qsun.Qapplication.Qoptimization.Qpauli_encoding import correlation_strings, cut_local_search, cut_weight, required_qubits

TFIM = transverse_field_ising(4, 1.0, 0.8)

def _qubo(n, seed):
    Q = np.random.default_rng(seed).normal(size=(n, n))
    return Q + Q.T

CASES = {'hardware_efficient': (hardware_efficient(3, 2, 'RYRZ', 'circular'), transverse_field_ising(3)),
         'brickwork': (brickwork(4, 1), TFIM), 'hva': (hamiltonian_variational(TFIM, 2), TFIM),
         'hva singlet': (hamiltonian_variational(heisenberg(4), 1), heisenberg(4)),
         'symmetry': (symmetry_preserving(4, 2, 1), heisenberg(4)),
         'symmetry real': (symmetry_preserving(5, 2, 1, real=True), heisenberg(5)),
         'uccsd': (uccsd(4, 2), hydrogen_molecule())}

@pytest.mark.parametrize('name', CASES)
def test_ansatz_circuit_gradient_and_metric(name):
    ansatz, hamiltonian = CASES[name]
    theta = np.random.default_rng(0).uniform(-2, 2, ansatz.n_params)
    psi, circuit = ansatz.state(theta), ansatz.circuit(theta)
    assert abs(abs(np.vdot(psi, np.asarray(circuit.amplitude))) - 1) < 1e-12           # Qsun gates give the same state
    value, gradient = ansatz.value_and_gradient(theta, hamiltonian)
    assert abs(value - expectation(circuit, hamiltonian)) < 1e-10
    cost = lambda t: ansatz.value_and_gradient(t, hamiltonian)[0]
    assert np.allclose(gradient, finite_difference_gradient(cost, theta, 1e-5), atol=1e-7)
    g = ansatz.metric(theta)                                       # 1 - |<psi(t)|psi(t + d)>|^2 = d^T g d
    d = 1e-4*np.random.default_rng(1).normal(size=len(theta))
    assert abs((1 - abs(np.vdot(psi, ansatz.state(theta + d)))**2)/(d @ g @ d) - 1) < 1e-2

def test_ansatz_symmetries_and_compatibility():
    theta = np.arange(24.0)
    old = np.asarray(hardware_efficient_ansatz(theta, 4, 2, 'RYRZ', 'circular').amplitude)
    assert np.allclose(hardware_efficient(4, 2, 'RYRZ', 'circular').state(theta), old)
    rng = np.random.default_rng(0)
    for n, k in ((4, 1), (5, 3), (4, 4)):
        for real in (False, True):
            a = symmetry_preserving(n, k, 2, real)
            psi = a.state(rng.uniform(-3, 3, a.n_params))
            assert np.abs(psi[basis_bits(n).sum(axis=1) != k]).max() < 1e-12
            assert not real or np.abs(psi.imag).max() < 1e-12
    a = uccsd(6, 2)
    psi = a.state(rng.uniform(-3, 3, a.n_params))
    bits = basis_bits(6)
    assert np.abs(psi[(bits[:, ::2].sum(axis=1) != 1) | (bits[:, 1::2].sum(axis=1) != 1)]).max() < 1e-12  # spin conserved
    for name in ANSATZE:
        assert build_ansatz(name, TFIM, **({'n_electrons': 2} if name == 'uccsd' else {})).n_params > 0
    for bad in (lambda: build_ansatz('ladder', TFIM), lambda: PauliCircuit(2, '012'), lambda: uccsd(4, 4),
                lambda: PauliCircuit(2).rotation('XYZ'), lambda: brickwork(3, 1).state([0.0])):
        with pytest.raises(ValueError):
            bad()

def test_fermionic_models():
    h2 = hydrogen_molecule()
    M = hamiltonian_matrix(h2)
    assert abs(np.linalg.eigvalsh(M)[0] + 1.1373) < 1e-4                # full configuration interaction, STO-3G
    assert abs(M[0b1100, 0b1100].real + 1.1167) < 1e-4                   # Hartree-Fock
    hubbard = hamiltonian_matrix(fermi_hubbard(2, t=1.0, U=4.0))
    count = np.real(np.diag(hamiltonian_matrix(number_operator(4))))
    assert np.allclose(count, basis_bits(4).sum(axis=1))
    two = np.flatnonzero(np.isclose(count, 2))
    assert np.abs(hubbard @ np.diag(count) - np.diag(count) @ hubbard).max() < 1e-12
    assert abs(np.linalg.eigvalsh(hubbard[np.ix_(two, two)])[0] - (2 - np.sqrt(8))) < 1e-10     # U/2 - sqrt(U^2/4 + 4t^2)

def test_vqe_with_every_optimizer_and_ansatz():
    exact = ground_state(TFIM)[0]
    for optimizer, iterations in (('bfgs', 100), ('natural', 100), ('rotosolve', 60)):
        v = VQE(TFIM, n_layers=2, optimizer=optimizer, iterations=iterations, lr=0.1, seed=0).run()
        assert exact - 1e-9 <= v.energy_ < exact + 0.02, optimizer
        assert abs(expectation(v.state_, TFIM) - v.energy_) < 1e-9 and v.history_[-1] <= v.history_[0]
    model = heisenberg(4)
    v = VQE(model, ansatz='hamiltonian_variational', n_layers=3, optimizer='bfgs', seed=0).run()
    assert v.energy_ - ground_state(model)[0] < 1e-5
    h2 = hydrogen_molecule()
    v = VQE(h2, ansatz='uccsd', n_layers=1, n_electrons=2, optimizer='bfgs', seed=0).run()
    assert abs(v.energy_ - ground_state(h2)[0]) < 1e-8
    v = VQE(TFIM, ansatz=brickwork(4, 1), iterations=30, seed=0).run()            # Adam with exact gradients
    assert v.n_params == brickwork(4, 1).n_params and v.history_[-1] < v.history_[0]
    for bad in (dict(optimizer='newton'), dict(ansatz=brickwork(3, 1))):
        with pytest.raises(ValueError):
            VQE(TFIM, **bad)
    with pytest.raises(ValueError):                                     # several rotations per parameter
        VQE(TFIM, ansatz='hamiltonian_variational', optimizer='rotosolve').run()
    with pytest.raises(TypeError):
        VQE(TFIM, n_electrons=2)

def test_optimizers_on_known_functions():
    A = np.diag([1.0, 10.0, 100.0])
    theta, history = bfgs(lambda x: (0.5*x @ A @ x, A @ x), np.ones(3))
    assert np.abs(theta).max() < 1e-6 and all(b <= a for a, b in zip(history, history[1:]))
    cost = lambda t: np.cos(t[0] + 0.3) + 2*np.sin(t[1])
    assert abs(rotosolve(cost, np.array([0.1, 0.2]))[1][-1] + 3) < 1e-12
    plain, fast = (natural_gradient(lambda x: 0.5*x @ A @ x, np.ones(3), lambda f, x: A @ x, lambda x: A, lr=0.1, iterations=20,
                                    momentum=m)[1][-1] for m in (0.0, 0.5))
    assert fast < plain < 5

@pytest.mark.parametrize('pool, tetris', [('fermionic', False), ('qubit_excitation', False), ('qubit', False)])
def test_adapt_vqe_hydrogen(pool, tetris):
    h2 = hydrogen_molecule()
    a = AdaptVQE(h2, pool, n_electrons=2, tetris=tetris).run()
    assert a.converged_ and abs(a.energy_ - ground_state(h2)[0]) < 1e-8 and len(a.operators_) == 1
    assert abs(expectation(a.state_, h2) - a.energy_) < 1e-10

def test_adapt_vqe_ising_and_tetris():
    exact = ground_state(TFIM)[0]
    runs = [AdaptVQE(TFIM, 'local', tetris=t).run() for t in (False, True)]
    for a in runs:
        assert abs(a.energy_ - exact) < 1e-6 and all(y <= x + 1e-9 for x, y in zip(a.history_, a.history_[1:]))
    assert len(runs[1].history_) < len(runs[0].history_)                # several operators per step
    assert len(operator_pool('hamiltonian', 4, TFIM)) == 7
    H, a = PauliOperator(TFIM), AdaptVQE(TFIM, 'local', max_operators=2).run()
    psi, G = a.ansatz_.state(a.theta_), PauliOperator(a.pool[5])        # derivative formula 2 Im <H psi|G psi>
    extended = a.ansatz_.extended()
    extended.rotation(a.pool[5][0][1], coefficient=2.0)
    energy = lambda t: extended.value_and_gradient(np.append(a.theta_, t), H)[0]
    assert abs((energy(1e-5) - energy(-1e-5))/2e-5 - 2*np.imag(np.vdot(H.apply(psi), G.apply(psi)))) < 1e-7

EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3)]
OPTIONS = {'x': {}, 'multi_angle_x': {}, 'warm_start': dict(relaxed='01011'), 'xy_ring': dict(ones=2),
           'xy_complete': dict(ones=3), 'xy_blocks': dict(blocks=[[0, 2], [1, 3, 4]]), 'grover': dict(feasible=['00001', 5, 9]),
           'independent_set': dict(edges=EDGES)}

@pytest.mark.parametrize('name', MIXERS)
def test_mixers_keep_the_feasible_set(name):
    mixer = build_mixer(name, 5, **OPTIONS[name])
    circuit, rng = mixer.initial(), np.random.default_rng(0)
    start = np.asarray(circuit.amplitude).copy()
    for _ in range(3):
        circuit.amplitude = np.asarray(circuit.amplitude)*np.exp(1j*rng.uniform(0, 6, 32))
        mixer.apply(circuit, rng.uniform(0.2, 1.2, mixer.n_params))
    p = np.asarray(circuit.probabilities())
    assert abs(p.sum() - 1) < 1e-12
    if mixer.feasible is not None:
        assert p[~mixer.feasible].max() < 1e-25 and np.all(p[mixer.feasible] > 1e-12)      # all of it is reached
        assert np.abs(start[~mixer.feasible]).max() < 1e-12
    if name in ('x', 'warm_start', 'grover'):                           # the start is an eigenstate of the mixer
        circuit = mixer.initial()
        mixer.apply(circuit, np.full(mixer.n_params, 0.4))
        assert abs(abs(np.vdot(start, np.asarray(circuit.amplitude))) - 1) < 1e-12

def test_dicke_states_and_mixer_arguments():
    for n in range(1, 7):
        for k in range(n + 1):
            weight = basis_bits(n).sum(axis=1) == k
            assert np.allclose(np.asarray(dicke_state_circuit(n, k).amplitude), weight/np.sqrt(weight.sum()))
    warm = build_mixer('warm_start', 2, relaxed=[1, 0], epsilon=0.1).initial().probabilities()
    assert abs(warm[0b10] - 0.81) < 1e-12
    for bad in (lambda: build_mixer('swap', 3), lambda: build_mixer('xy_ring', 3, ones=4), lambda: dicke_state_circuit(3, 4),
                lambda: build_mixer('xy_blocks', 4, blocks=[[0, 1], [1, 2, 3]]), lambda: QAOA(np.arange(4.0), cvar=0),
                lambda: build_mixer('grover', 2, feasible=[False]*4)):
        with pytest.raises(ValueError):
            bad()

def test_qaoa_start_anneals_to_the_minimum():
    """the linear ramp had the sign of the mixer angle that leads to the maximum of the cost"""
    for seed in range(4):
        cost = qubo_diagonal(_qubo(6, seed))
        for model in (QAOA(cost, p=8), QWOA(cost, p=8)):
            value = model.expectation(model._initial_params(0))
            assert value < cost.mean() - 0.2*(cost.max() - cost.min())
        ratios = [QAOA(cost, p=p).linear_ramp().approximation_ratio_ for p in (2, 10, 40)]
        assert ratios[0] < ratios[1] < ratios[2] and ratios[2] > 0.93

def test_qaoa_with_constraints_cvar_and_counterdiabatic_terms():
    cost = qubo_diagonal(_qubo(5, 0))
    feasible = basis_bits(5).sum(axis=1) == 2
    for options in (dict(mixer='xy_ring', ones=2), dict(mixer='xy_ring', ones=2, counterdiabatic=True)):
        q = QAOA(cost, p=2, iterations=40, n_restarts=1, **options).run()
        assert abs(q.probabilities_[feasible].sum() - 1) < 1e-10 and q.best_bitstring_.count('1') == 2
        assert q.expectation_ < cost[feasible].mean() and len(q.params_) == q.n_params
    plain, extended = (QAOA(cost, p=1, iterations=60, n_restarts=1, counterdiabatic=c).run() for c in (False, True))
    assert extended.expectation_ <= plain.expectation_ + 1e-6 and extended.n_params == 3
    q = QAOA(cost, p=1, cvar=0.25)
    params = np.array([0.4, -0.3])
    probs = q.circuit(params).probabilities()
    total, left = 0.0, 0.25
    for k in np.argsort(cost):                                          # definition of the CVaR
        w = min(left, probs[k])
        total, left = total + w*cost[k], left - w
    assert abs(q.objective(params) - total/0.25) < 1e-10 and q.objective(params) < q.expectation(params)
    ma = QAOA(cost, p=1, mixer='multi_angle_x', iterations=60, n_restarts=1).run()
    assert ma.n_params == 6 and ma.expectation_ <= plain.expectation_ + 1e-6

def test_adaptive_and_recursive_qaoa():
    for seed in range(3):
        Q = _qubo(6, seed)
        cost = qubo_diagonal(Q, 1.5)
        a = AdaptQAOA(cost, max_layers=8).run()
        assert a.success_probability_ > 0.99 and all(y <= x + 1e-9 for x, y in zip(a.history_, a.history_[1:]))
        r = recursive_qaoa(Q, 1.5, iterations=40, n_restarts=1)
        assert abs(r['cost'] - cost[int(r['bitstring'], 2)]) < 1e-10 and len(r['eliminations']) == 3
        assert r['cost'] <= np.sort(cost)[3]
    a = AdaptQAOA(cost, max_layers=2).run()
    x = np.random.default_rng(0).uniform(-1, 1, 6)
    layers = [a.pool[0], a.pool[5], a.pool[20]]
    value = lambda y: a._value_and_gradient(y, layers)[0]
    assert np.allclose(a._value_and_gradient(x, layers)[1], finite_difference_gradient(value, x, 1e-5), atol=1e-7)
    assert len(mixer_pool(4, two_qubit=False)) == 10
    exact = recursive_qaoa(np.diag([1.0, -2.0, 3.0]), cutoff=3)          # enumeration only
    assert exact['bitstring'] == '010' and exact['cost'] == -2 and exact['eliminations'] == []

def test_pauli_correlation_encoding():
    assert len(set(correlation_strings(18, 4))) == 18 and required_qubits(18) == 4 and required_qubits(19) == 5
    rng = np.random.default_rng(0)
    W = np.triu(rng.random((12, 12)) < 0.4, 1).astype(float)
    W = W + W.T
    best = max(cut_weight(W, 1 - 2*x) for x in basis_bits(12)[:2048])
    p = PauliCorrelationMaxCut(W, iterations=60)
    theta = rng.uniform(-1, 1, p.ansatz.n_params)
    numeric = finite_difference_gradient(lambda t: p.loss_and_gradient(t)[0], theta, 1e-5)
    assert p.n_qubits == 4 and np.allclose(p.loss_and_gradient(theta)[1], numeric, atol=1e-5)
    p.run()
    assert p.raw_cut_ <= p.cut_ <= best and p.cut_ >= 0.95*best and abs(cut_weight(W, p.signs_) - p.cut_) < 1e-12
    z = cut_local_search(W, rng.choice([-1, 1], 12))
    for i in range(12):                                                 # no single flip improves it
        flipped = z.copy()
        flipped[i] *= -1
        assert cut_weight(W, flipped) <= cut_weight(W, z) + 1e-12
    with pytest.raises(ValueError):
        correlation_strings(19, 4)
