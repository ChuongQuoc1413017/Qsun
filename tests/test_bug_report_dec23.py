# -*- coding: utf-8 -*-
"""
Created on Wednesday Dec 23, 2026

Regression tests for the bug report of December 22, 2026 (11 bugs) and for the related problems found while checking it
"""
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, H, T
from Qsun.Qsimulator import Circuit
from Qsun.Qwave import Wavefunction
from Qsun.Qapplication.Qoptimization import QAOA, QWOA, VQE
from Qsun.Qapplication.Qoptimization.Qqaoa_variants import AdaptQAOA

INF = np.inf

"""
infinite costs
"""
def _cost(seed, n=16):
    rng = np.random.default_rng(seed)
    cost = rng.uniform(1, 3, n)
    cost[rng.permutation(n)[:n//3]] = INF
    return cost

def _conditional_cvar(probs, cost, cvar):
    """mean of the best fraction cvar of the valid outcomes, by a loop"""
    valid = [i for i in np.argsort(cost) if np.isfinite(cost[i])]
    total, left, out = sum(probs[i] for i in valid), cvar, 0.0
    for i in valid:
        p = min(probs[i]/total, left)
        out, left = out + p*cost[i], left - p
    return out/cvar

@pytest.mark.parametrize('cvar', [1.0, 0.9, 0.3])
def test_objective_with_infinite_costs(cvar):
    from Qsun.Qapplication.Qoptimization.Qoptimizers import finite_difference_gradient
    for seed in range(5):
        cost = _cost(seed)
        q = QAOA(cost, p=2, cvar=cvar)
        x = np.random.default_rng(seed).uniform(-1, 1, 4)
        value, gradient = q.value_and_gradient(x)
        reference = _conditional_cvar(q.circuit(x).probabilities(), cost, cvar)
        assert np.isclose(q.objective(x), reference) and np.isclose(value, reference)
        assert np.allclose(gradient, finite_difference_gradient(q.objective, x), atol=1e-6)

def test_qaoa_does_not_prefer_invalid_solutions():
    q = QAOA([INF, 1, 2, INF], p=2, iterations=80, lr=0.1, n_restarts=3, seed=0).run()
    assert q.valid_probability_ > 0.99 and abs(q.expectation_ - 1) < 1e-2
    assert QAOA([3.0, 1, 2, 4], p=1, iterations=5, seed=0).run().valid_probability_ == pytest.approx(1)

@pytest.mark.parametrize('graph', ['complete', 'hypercube', 'cycle'])
def test_expectation_is_between_the_valid_costs(graph):
    cost = [INF, 1, 2, INF, 3, INF, 1.5, 2]
    for q in (QWOA(cost, p=2, graph=graph, iterations=40, seed=0).run(), QAOA(cost, p=2).linear_ramp()):
        assert 1 <= q.expectation_ <= 3 and 0 <= q.approximation_ratio_ <= 1

def test_invalid_costs_are_rejected():
    for bad in (np.nan, -INF):
        with pytest.raises(ValueError, match='finite'):
            QAOA([1, 2, bad, 3])
    with pytest.raises(ValueError, match='penalty'):
        AdaptQAOA([1, 2, 3, INF])

@pytest.mark.parametrize('options', [dict(mixer='xy_blocks', blocks=[[0, 1], [2, 3]]), dict(mixer='grover', feasible=[3, 5, 6]),
                                     dict(mixer='independent_set', edges=[(0, 1), (1, 2)])], ids=lambda o: o['mixer'])
def test_counterdiabatic_term_keeps_the_constraints(options):
    cost = np.random.default_rng(0).normal(size=16)
    with pytest.raises(ValueError, match='constraints'):
        QAOA(cost, counterdiabatic=True, **options)
    for mixer in ('xy_ring', 'xy_complete'):
        q = QAOA(cost, p=1, mixer=mixer, ones=2, counterdiabatic=True)
        assert np.isclose(q.circuit([0.5, -0.5, 0.8]).probabilities()[q.mixer.feasible].sum(), 1)

"""
finance
"""
@pytest.mark.parametrize('r, sigma, T, tol', [(0.1, 0.02, 2, 0.05), (0.05, 0.01, 1, 0.05), (-0.05, 0.05, 3, 0.05),
                                              (0.05, 0.2, 1, 0.05)])
def test_schrodingerised_option_with_drift(r, sigma, T, tol):
    from Qsun.Qapplication.Qfinance.Qoption_pricing import SchrodingerisedOption
    for kind in ('call', 'put'):
        option = SchrodingerisedOption(100, 100, r, sigma, T, kind)
        assert abs(option.exact_price() - option.black_scholes_price()) < tol
        assert abs(option.quantum_price()['price'] - option.black_scholes_price()) < tol

def test_local_volatility_that_grows_away_from_the_start():
    """against a Monte Carlo simulation of dS = r S dt + sigma(S) S dW (Euler steps for ln S)"""
    from Qsun.Qapplication.Qfinance.Qoption_pricing import SchrodingerisedOption
    sigma = lambda S: 0.1 + 0.3*np.clip((S - 100)/20, 0, 1)
    rng, steps = np.random.default_rng(1), 200
    x = np.full(100000, np.log(100.0))
    for _ in range(steps):
        v = sigma(np.exp(x))
        x += (0.05 - v**2/2)/steps + v*rng.normal(size=len(x))/np.sqrt(steps)
    payoff = np.exp(-0.05)*np.maximum(np.exp(x) - 100, 0)
    price = SchrodingerisedOption(100, 100, 0.05, sigma, 1, n_qubits=8).exact_price()
    assert abs(price - payoff.mean()) < 4*payoff.std()/np.sqrt(len(x)) + 0.08

def test_rho_with_a_negative_rate():
    from Qsun.Qapplication.Qfinance.Qoption_pricing import quantum_greeks
    for S0 in (20, 100):
        g = quantum_greeks(S0, 100, -0.05, 0.2, 10, 'put', seed=0)
        for name in ('delta', 'vega', 'rho'):
            assert abs(g[name] - g['exact'][name]) < 1.5*g['resolution'][name]

@pytest.mark.parametrize('nu', [0.05, 0.1, 0.2])
def test_one_class_svm_flags_at_most_nu(nu):
    from Qsun.Qapplication.Qfinance.Qfraud_detection import QuantumOneClassSVM, synthetic_transactions
    for seed in (0, 2):
        X, _ = synthetic_transactions(200, 0, seed=seed)
        assert QuantumOneClassSVM(nu).fit(X).predict(X).mean() <= nu

"""
one qubit, matrices as lists, compiler, cross-check, quantum walks
"""
def test_complex_states_of_one_qubit():
    from Qsun.Qencodes import Variational_encode
    for v in ([1, 1j], [0.6, 0.8j], [0.6, 0.8]):
        x = np.array(v)/np.linalg.norm(v)
        assert abs(np.vdot(x, Variational_encode(v).amplitude))**2 > 1 - 1e-8
    assert abs(VQE([(1.0, 'Y')], ansatz='brickwork', seed=0).run().energy_ + 1) < 1e-3

def test_max_cut_with_a_matrix_given_as_lists():
    from Qsun.Qapplication.Qoptimization.Qpauli_encoding import PauliCorrelationMaxCut
    triangle = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    for W in (triangle, np.array(triangle), [(0, 1), (1, 2), (0, 2)], [[0, 1], [1, 2], [0, 2]], [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)]):
        problem = PauliCorrelationMaxCut(W, iterations=30)
        assert np.array_equal(problem.W, triangle) and problem.run().cut_ == 2
    assert PauliCorrelationMaxCut([[0, 1], [1, 2]]).m == 3                                 # edges
    with pytest.raises(ValueError, match='symmetric'):
        PauliCorrelationMaxCut([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])

def test_clifford_t_basis_has_no_rotation():
    from Qsun.Qcompiler import compile_circuit
    from Qsun.Qperformance.Qverify import circuit_unitary
    for seed in range(15):
        rng, c = np.random.default_rng(seed), Circuit(3)
        for _ in range(8):
            a, b = (int(q) for q in rng.choice(3, 2, replace=False))
            kind, angle = rng.integers(5), rng.integers(1, 8)*np.pi/4
            if kind == 4:
                c.CNOT(a, b)
            else:
                getattr(c, ('RX', 'RY', 'RZ', 'RX')[kind])(a, float(angle if kind < 3 else rng.uniform(0, 6)))
        out = compile_circuit(c, basis='clifford+t', epsilon=1e-2).circuit
        for entry in out.visual:
            name = next(v for v in entry if isinstance(v, str))
            assert name in ('CX', 'H', 'X', 'Y', 'Z', 'S', 'T', 'P')
            assert name != 'P' or abs(entry[-1]/(np.pi/4) - round(entry[-1]/(np.pi/4))) < 1e-9
        U, V = circuit_unitary(c), circuit_unitary(out)
        assert np.linalg.norm(U*np.exp(1j*np.angle(np.vdot(U, V))) - V, 2) < 1.1e-2

def test_cross_check_runs_the_gates_of_qsun(monkeypatch):
    pytest.importorskip('qiskit')
    import Qsun.Qqasm as Qqasm
    from Qsun import Qgates
    from Qsun.Qperformance.Qverify import cross_check
    c = Qubit(2)
    H(c, 0); T(c, 0); CNOT(c, 0, 1)
    assert cross_check(c)['agree'] and cross_check(Circuit(2).H(0).T(0).CNOT(0, 1))['agree']
    correct = Qgates.T
    def wrong(wavefunction, n):
        correct(wavefunction, n)
        amplitude = wavefunction.amplitude
        amplitude.reshape(2**n, 2, -1)[:, 1] *= np.exp(0.5j)
    monkeypatch.setattr(Qgates, 'T', wrong)
    if hasattr(Qqasm, 'T'):
        monkeypatch.setattr(Qqasm, 'T', wrong)
    assert not cross_check(c)['agree']

@pytest.mark.parametrize('backend', ['numpy', 'jax'])
def test_walk_with_repeated_and_invalid_states(backend):
    from Qsun.Qapplication.Qoptimization.Qwalks import ctqw_complete
    xp = np if backend == 'numpy' else pytest.importorskip('jax.numpy')
    start = np.arange(1, 9)/np.linalg.norm(np.arange(1, 9))
    s = np.zeros(8)
    s[[1, 2, 7]] = 3**-0.5
    exact = start + (np.exp(-0.7j) - 1)*(s @ start)*s
    for feasible in ([1, 2, 7], [1, 2, 2, 7], [-1, 1, 7, 2]):
        w = Wavefunction(None, xp.asarray(start, dtype=complex))
        ctqw_complete(w, 0.7, feasible)
        assert np.allclose(np.asarray(w.amplitude), exact, atol=1e-6)
    with pytest.raises(IndexError):
        ctqw_complete(Wavefunction(None, xp.asarray(start, dtype=complex)), 0.7, [1, 9])
