# -*- coding: utf-8 -*-
"""
Created on Wednesday Dec 23, 2026

Regression tests for the second review of December 23, 2026, with random inputs and independent references: the first fixes of the
same day were tested on too few cases
"""
import itertools
from fractions import Fraction
import numpy as np
import pytest
from Qsun import Qgates
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, H, RY, X, Z
from Qsun.Qsimulator import Circuit, simulate

"""
optimization and data encoding
"""
def test_optimal_solutions_with_penalties():
    """against exact fractions: scales from 1e-9 to 1e3, penalties up to 1e10 times the scale, offsets"""
    from Qsun.Qapplication.Qoptimization.Qqubo import brute_force
    for seed in range(100):
        rng = np.random.default_rng(seed)
        n, scale = int(rng.integers(2, 6)), 10.0**rng.integers(-9, 4)
        penalty = 10.0**rng.integers(-2, 11) if seed % 2 else 0
        Q = np.round(rng.integers(-9, 9, (n, n))/8, 3)*scale + penalty*scale*(2*np.triu(np.ones((n, n)), 1) - np.eye(n))
        cost = [sum(Fraction(float(Q[i, j]))*b[i]*b[j] for i in range(n) for j in range(n)) for b in itertools.product((0, 1), repeat=n)]
        best = {format(i, f'0{n}b') for i, c in enumerate(cost) if c - min(cost) <= Fraction(scale)/10**6}
        assert set(brute_force(Q, float(rng.choice([0, 1e6]))*scale)[0]) == best

def test_etf_selections_respect_the_constraints():
    from Qsun.Qapplication.Qfinance.Qportfolio.Qetf import ETFOptimizer
    for seed in range(60):
        rng = np.random.default_rng(seed)
        W, A = rng.uniform(0.2, 1, (3, 6)), (-1)**seed*rng.uniform(0.5, 1.5, (1, 6))*10.0**rng.integers(-4, 3)
        b, targets = np.array([0.5*A.sum()]), W @ (rng.random(6) < 0.15)
        allowed = [np.sum((targets - W @ np.array(x))**2) for x in itertools.product((0, 1), repeat=6) if A[0] @ x <= b[0] + 1e-12]
        optimizer = ETFOptimizer(W, targets, A, b)
        exact, local = optimizer.solve_exact(), optimizer.solve_local_search(seed=0)
        assert exact['feasible'] and np.isclose(exact['tracking_error'], min(allowed)) and local['feasible']
    r = ETFOptimizer([[1, 1, 1]], [0.1], [[-1, -1, -1]], [-2]).solve_vqa(iterations=5, shots=32)
    assert r['feasible'] and r['selection'].count('1') == 2

def test_gradients_of_the_state_preparation():
    """jax.grad of <a|H|a> against finite differences: zeros, padding, complex data, qubits of a larger circuit"""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    from Qsun.Qbackend import get_backend, set_backend
    from Qsun.Qencodes.Qstate_loading import Mottonen_encode, load_vector
    before = get_backend()['name']
    set_backend('jax')
    try:
        for seed in range(16):
            rng = np.random.default_rng(seed)
            n = int(rng.integers(1, 6))
            v = rng.normal(size=(2, n))*(rng.random((2, n)) < 0.6)
            v[0, rng.integers(n)] = 1.3
            M = rng.normal(size=(2, 16, 16))
            M = M[0] + M[0].T + 1j*(M[1] - M[1].T)
            def value(p):
                x = p[0] + 1j*p[1] if seed % 2 else p[0]
                if seed % 4 < 2:
                    a = Mottonen_encode(x).amplitude
                else:
                    m = max(int(np.ceil(np.log2(n))), 1)
                    c = Qubit(4)
                    RY(c, 0, p[0, 0])
                    load_vector(c, [3, 1, 2][:m], x)
                    a = c.amplitude
                return jnp.real(jnp.vdot(a, M[:len(a), :len(a)] @ a))
            grad = np.asarray(jax.jit(jax.grad(value))(jnp.array(v)))
            for index in np.ndindex(v.shape):
                e = np.zeros_like(v)
                e[index] = 1e-5
                assert abs(grad[index] - (value(v + e) - value(v - e))/2e-5) < 1e-5
    finally:
        set_backend(before)

def test_data_of_extreme_size():
    from Qsun.Qapplication.Qfinance.Qgenerative import rank_transform
    from Qsun.Qencodes import MPSLoader, Sparse_encode
    from Qsun.Qnetwork import waxman_network
    from Qsun.Qnetwork.Qsampling import functional_sampling
    x = np.arange(1.0, 9)
    for size in (1, 1e-200, 1e200):
        assert np.isclose(MPSLoader(x*size, max_bond=2).fidelity(), MPSLoader(x, max_bond=2).fidelity())
        assert np.allclose(np.abs(Sparse_encode({'00': size, '11': -size}).amplitude), [2**-0.5, 0, 0, 2**-0.5])
    assert np.allclose(rank_transform([3.0, 1, 2, 2]), [0.875, 0.125, 0.5, 0.5])
    assert len(functional_sampling(waxman_network(8, seed=1), 4, lambda a, b: np.inf, seed=0)) == 4

"""
finance
"""
def test_heston_prices_of_random_options():
    """mean error against the semi-analytical price: 0.050 with the trapezoid rule and its first correction, 0.022 now"""
    from Qsun.Qapplication.Qfinance.Qoption_pricing import HestonOption
    errors = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        v0, theta = np.exp(rng.uniform(np.log(0.01), np.log(0.3), 2))
        option = HestonOption(100, rng.uniform(80, 120), rng.uniform(0, 0.08), v0, rng.uniform(0.5, 5), theta,
                              np.exp(rng.uniform(np.log(0.01), np.log(0.8))), rng.uniform(-0.9, 0.3), rng.uniform(0.25, 3), price_qubits=7)
        errors.append(abs(option.exact_price() - option.reference_price()))
    assert np.mean(errors) < 0.035 and np.max(errors) < 0.4
    option = HestonOption(100, 100, 0.03, 0.25, 3, 0.04, 0.3, -0.9, 2, price_qubits=7)
    assert abs(option.exact_price() - option.reference_price()) < 0.15

def _finite_difference_price(sigma, K, r, T, kind):
    """implicit Euler, then Crank-Nicolson, for V(ln S, t) on 1201 points"""
    x = np.linspace(np.log(100) - 7, np.log(100) + 4, 1201)
    h, S, steps = x[1] - x[0], np.exp(x), 200
    v = np.minimum(sigma(S), 30)**2/2
    a, b, c = v/h**2 - (r - v)/2/h, -2*v/h**2 - r, v/h**2 + (r - v)/2/h
    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    A[[0, -1]] = 0
    V, dt, eye = np.maximum(S - K, 0) if kind == 'call' else np.maximum(K - S, 0), T/steps, np.eye(len(x))
    first, later = np.linalg.inv(eye - dt*A), np.linalg.solve(eye - dt/2*A, eye + dt/2*A)
    for i in range(steps):
        V = (first if i < 4 else later) @ V
        t = (i + 1)*dt
        V[0], V[-1] = (0, S[-1] - K*np.exp(-r*t)) if kind == 'call' else (K*np.exp(-r*t), 0)
    return np.interp(np.log(100), x, V)

@pytest.mark.parametrize('sigma', [lambda s: 0.3*np.sqrt(100/s), lambda s: 0.1 + 0.3*np.clip((s - 100)/20, 0, 1),
                                   lambda s: 0.2*np.clip(100/s, 0.3, 3)], ids=['cev', 'ramp', 'skew'])
def test_local_volatility_against_finite_differences(sigma):
    from Qsun.Qapplication.Qfinance.Qoption_pricing import SchrodingerisedOption
    for T, kind in ((3, 'call'), (1, 'put')):
        price = SchrodingerisedOption(100, 100, 0.03, sigma, T, kind, n_qubits=8).exact_price()
        assert abs(price - _finite_difference_price(sigma, 100, 0.03, T, kind)) < 0.1

def test_quantum_price_with_a_volatility_that_explodes():
    """31 million instead of 10.4 before"""
    from Qsun.Qapplication.Qfinance.Qoption_pricing import SchrodingerisedOption
    option = SchrodingerisedOption(100, 100, 0.05, lambda s: min(20/s, 1.0), 1.0, n_qubits=5)
    assert np.isclose(option.quantum_price()['price'], option.exact_price(), rtol=3e-3) and abs(option.exact_price() - 10.45) < 0.3

def test_vega_of_small_volatilities_and_tree():
    from Qsun.Qapplication.Qfinance.Qoption_pricing import BermudanOption, black_scholes, quantum_greeks
    for sigma in (0.02, 0.05, 0.1, 0.3):
        g = quantum_greeks(100, 100, 0.0, sigma, 1.0, shots=100, seed=0)
        for name in ('delta', 'vega', 'rho'):
            assert abs(g[name] - g['exact'][name]) <= 1.01*g['resolution'][name]
    assert np.isclose(BermudanOption(100, 100, 0.1, 0.004, 1, 'call').binomial_price(), black_scholes(100, 100, 0.1, 0.004, 1, 'call'), atol=1e-3)
    with pytest.raises(ValueError, match='tree'):
        BermudanOption(100, 100, 0.1, 1e-4, 1, 'call').binomial_price()

"""
networks
"""
def _detour():
    """source 0; the relay 1 leads to 2 and 3, the detour 4 to 3"""
    from Qsun.Qnetwork import QuantumNetwork
    network = QuantumNetwork()
    for a, b, length in ((0, 1, 1), (1, 2, 1), (1, 3, 1), (0, 4, 40), (4, 3, 40)):
        network.add_edge(a, b, fidelity=0.999 if length == 1 else 0.98, length=length)
    return network

def test_direct_mode_uses_one_set_of_routes():
    from Qsun.Qnetwork import Qqec
    network, placement = _detour(), [2, 3, 3]
    routes = Qqec.placement_exposure(network, 0, placement, 'direct')[1]
    assert routes == [[0, 1, 2], [0, 4, 3], [0, 4, 3]]
    noise = Qqec.delivery_noise(network, 0, placement, mode='direct', n_runs=2)
    eta = [10**(-0.02*sum(network.edge(a, b)['length'] for a, b in zip(r, r[1:]))) for r in routes]
    w = [np.prod([network.werner(a, b) for a, b in zip(r, r[1:])]) for r in routes]
    assert np.allclose(noise['loss'], 1 - np.array(eta)) and np.allclose(noise['p'][0], 1 - np.array(w))
    rate = Qqec.block_error_rate('bit', network, 0, placement, mode='direct', n_shots=40000, seed=0)['logical_error_rate']
    expected = Qqec.correlated_logical_error_rate('bit', {}, 0.0, noise['p'][0], 40000, loss=noise['loss'], seed=1)['logical_error_rate']
    assert abs(rate - expected) < 0.015 and rate > 0.4
    best = Qqec.optimize_placement(network, 'bit', 0, q=0.01, mode='direct', n_restarts=2, n_steps=40, seed=0)
    loss = [Qqec.path_pauli_channel(network, r)['loss'] for r in best['routes']]
    assert np.isclose(best['estimate'], Qqec.estimated_logical_error_rate('bit', best['exposed'], 0.01, best['pauli'], loss))

def test_updates_keep_the_other_attributes():
    from Qsun.Qnetwork import QuantumNetwork
    network = QuantumNetwork().add_node(0, n_qubits=7, coherence_time=1.0, colour='red').add_node(0, pos=(1, 1), gate_fidelity=0.9)
    assert network.nodes[0] == {'n_qubits': 7, 'coherence_time': 1.0, 'gate_fidelity': 0.9, 'measurement_fidelity': 1.0, 'pos': (1, 1),
                                'colour': 'red'}
    network.add_edge(0, 1, fidelity=0.9, length=20).add_edge(1, 0, capacity=3)
    link = network.edge(0, 1)
    assert (link['fidelity'], link['length'], link['capacity']) == (0.9, 20, 3) and np.isclose(link['attempt_time'], 2e-4)
    assert np.isclose(network.add_edge(0, 1, length=40).edge(0, 1)['attempt_time'], 4e-4)              # follows the length
    assert network.add_edge(0, 1, attempt_time=1.0).add_edge(0, 1, length=5).edge(0, 1)['attempt_time'] == 1.0
    assert network.add_edge(1, 2).edge(1, 2)['fidelity'] == 1 and network.nodes[2]['n_qubits'] == 2
    with pytest.raises(ValueError):
        network.add_edge(0, 1, length=-1)

@pytest.mark.parametrize('code, scheme', [('five', 'bare'), ('bit', 'ghz'), ('steane', 'ghz')])
def test_extraction_estimate_below_the_calibration(code, scheme):
    from Qsun.Qnetwork import grid_network
    from Qsun.Qnetwork import Qqec
    constants = Qqec.calibrate_extraction(code, scheme, n_shots=20000)
    assert (constants['D'] > 0) == (code != 'steane')
    eps = 1e-4 if constants['D'] else 5e-4
    network = grid_network(4, 4, length=2, fidelity=1 - 0.75*eps, gate_fidelity=1 - eps, measurement_fidelity=1 - eps)
    placement = [1, 4, 6, 9, 1, 4, 6][:Qqec.get_code(code).n]
    plan = Qqec.extraction_plan(code, network, placement, scheme=scheme)
    estimate = Qqec.estimated_logical_error_rate(code, {}, 0.0, 0.0, 0.0, dict(constants, fault_rate=plan['fault_rate']))
    r = Qqec.circuit_logical_error_rate(code, network, placement, 0.0, None, 200000, 6, scheme, seed=2)
    assert abs(estimate - r['logical_error_rate']) < 0.4*r['logical_error_rate'] + 4*r['stderr']

def test_placement_inputs():
    from Qsun.Qnetwork import grid_network
    from Qsun.Qnetwork import Qqec
    network = grid_network(3, 3, fidelity=0.99, length=2)
    network.nodes[4]['n_qubits'] = 0
    r = Qqec.optimize_placement(network, 'five', 0, waiting=True, n_restarts=1, n_steps=20, n_samples=50, seed=0)
    assert 4 not in r['placement']
    for initial in ([8]*5, [1, 2], [0, 1, 2, 3, 5]):
        with pytest.raises(ValueError, match='initial'):
            Qqec.optimize_placement(network, 'five', 0, capacity=1, initial=initial)
    with pytest.raises(ValueError, match='ancilla_nodes'):
        Qqec.circuit_logical_error_rate('bit', network, [1, 2, 3], ancilla_nodes=[1], n_shots=10)
    network.add_node('alone')
    assert 'alone' not in Qqec.nearest_placement(network, 'bit', 0)

"""
circuits
"""
def test_warning_when_the_log_misses_a_collapse():
    from Qsun.Qcompiler import compile_circuit
    from Qsun.Qmeas import collapse_one
    from Qsun.Qnoise import density_matrix
    from Qsun.Qqasm import from_qasm
    head = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; creg c[2]; '
    c = from_qasm(head + 'h q[0]; reset q[0];', seed=1)
    for f in (simulate, density_matrix, compile_circuit, Circuit.from_wavefunction, lambda x: x.to_qasm(), lambda x: simulate(x.copy())):
        with pytest.warns(RuntimeWarning, match='gate log'):
            f(c)
    w = Qubit(2)
    H(w, 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        simulate(w)
        w.to_qasm()
    collapse_one(w, 0)
    assert w.collapses == 1
    outcomes = from_qasm(head + 'x q[0]; measure q[0]->c[0]; measure q[0]->c[1]; x q[0];').qasm['mid_circuit_outcomes']
    assert outcomes == {('c', 0): 1, ('c', 1): 1}

def test_named_arguments_on_lazy_circuits():
    import inspect
    values = {'n': 0, 'phi': 0.3, 'control': 0, 'control_1': 0, 'control_2': 1, 'target_1': 1, 'target_2': 2, 'matrix': np.diag([1, 1j]),
              'permutation': [1, 0], 'targets': [2], 'controls': [0]}
    for name in Qgates._LAZY_ENTRIES:
        gate = getattr(Qgates, name)
        names = list(inspect.signature(gate).parameters)[1:]
        arguments = {k: (values[k] if k != 'target' else 2) for k in names}
        lazy, real = Circuit(3), Qubit(3)
        gate(lazy, **arguments)
        gate(real, **arguments)
        assert str(lazy.visual) == str(real.visual)

def test_circuit_of_one_backend_used_after_a_switch():
    pytest.importorskip('jax')
    from Qsun import Qbackend
    from Qsun.Qbackend import get_backend, set_backend
    before, fusion = get_backend()['name'], Qbackend._STATE['fusion']
    try:
        set_backend('jax')
        c = Qubit(12)
        H(c, 0)
        set_backend('numpy')
        Qbackend._STATE['fusion'] = True
        H(c, 0)
        Z(c, 0)
        X(c, 1)
        CNOT(c, 1, 2)
        assert np.isclose(abs(np.asarray(c.amplitude)[2**10 + 2**9])**2, 1)
    finally:
        set_backend(before)
        Qbackend._STATE['fusion'] = fusion

"""
learning, verification, algorithms
"""
def test_targets_given_as_a_column():
    from Qsun.Qapplication.Qml import QCNN, QNN, QSVC, QuantumGraphClassifier, QuantumKernelRidge, QuantumReservoir, kernel_target_alignment
    rng = np.random.default_rng(0)
    X_, states = rng.uniform(-1, 1, (12, 2)), rng.normal(size=(8, 4)).astype(complex)
    states /= np.linalg.norm(states, axis=1)[:, None]
    y, label = np.sin(2*X_[:, 0]), (X_[:, 0] > 0).astype(int)
    graphs = [np.ones((k, k)) - np.eye(k) for k in (3, 4, 3, 4)]
    cases = [(lambda: QuantumKernelRidge(), X_, y), (lambda: QuantumReservoir(3, seed=0), X_, y), (lambda: QSVC(), X_, label),
             (lambda: QNN(task='regression', epochs=3, seed=0), X_, y), (lambda: QNN(epochs=3, seed=0), X_, label),
             (lambda: QCNN(2, iterations=3, seed=0), states, np.array([0, 1]*4)), (lambda: QuantumGraphClassifier(iterations=3), graphs, np.array([0, 1, 0, 1]))]
    for make, data, target in cases:
        flat, column = make().fit(data, target), make().fit(data, target[:, None])
        assert np.allclose(np.asarray(flat.predict(data), dtype=float), np.asarray(column.predict(data), dtype=float).reshape(len(target)))
        assert np.isclose(flat.score(data, target), flat.score(data, target[:, None]))
        with pytest.raises(ValueError, match='targets'):
            flat.score(data, target[:-1])
    two = QuantumKernelRidge().fit(X_, np.stack([y, 2*y], axis=1)).predict(X_)                       # several outputs are kept
    assert np.allclose(two[:, 1], 2*two[:, 0])
    assert np.isclose(kernel_target_alignment(np.eye(12), 2*label - 1), kernel_target_alignment(np.eye(12), (2*label - 1)[:, None]))

def test_stabilizers_must_describe_the_target():
    from Qsun.Qperformance.Qverify import fidelity_test
    zero, one = np.eye(8)[0], np.eye(8)[7]
    for wrong in (['ZZI', 'IZZ'], ['ZZI', 'IZZ', 'ZIZ'], ['ZZI', 'IZZ', 'ZII']):
        with pytest.raises(ValueError, match='generators|stabilize'):
            fidelity_test(zero, one, stabilizers=wrong)
    right = ['ZZI', 'IZZ', '-ZII']
    assert fidelity_test(one, one, stabilizers=right, seed=0).accepted and not fidelity_test(zero, one, stabilizers=right, seed=0).accepted

def test_order_and_shadow_inputs():
    from Qsun.Qapplication.Qalgorithm import order_finding
    from Qsun.Qperformance.Qverify import classical_shadow, shadow_expectation
    np.random.seed(0)
    assert {order_finding(2, 21, n_count=6) for _ in range(40)} <= {6, None}
    shadow = classical_shadow(np.array([1, 0, 0, 1])/np.sqrt(2), 200, seed=0)
    for wrong in ('zz', 'Z', 'ZZZ', 'AB'):
        with pytest.raises(ValueError, match='letters'):
            shadow_expectation(shadow, wrong)
    assert shadow_expectation(shadow, 'II') == 1
