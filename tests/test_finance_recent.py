# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tests of the finance methods added on Dec 22, 2026, against closed forms, enumeration or classical solutions of the same
discretized problem
"""
import numpy as np
import pytest
from Qsun.Qapplication.Qfinance.Qforecasting import (HARModel, VolatilityReservoir, mse, qlike, realized_volatility,
                                                     simulate_volatility)
from Qsun.Qapplication.Qfinance.Qfraud_detection import (QuantumOneClassSVM, average_precision, one_class_smo, rbf_kernel,
                                                         reuploading_encode, synthetic_transactions)
from Qsun.Qapplication.Qfinance.Qgenerative import QuantumCopula, copula_histogram, gaussian_copula, rank_transform
from Qsun.Qapplication.Qfinance.Qoption_pricing import (BermudanOption, PathOption, QSPOption, SchrodingerisedOption,
                                                        black_scholes, black_scholes_greeks, gauss_hermite,
                                                        quantum_gradient, quantum_greeks)
from Qsun.Qapplication.Qfinance.Qportfolio import ETFOptimizer, random_etf
from Qsun.Qapplication.Qfinance.Qrisk import CVaROptimizer, discrete_cvar, project_simplex

MARKET = dict(S0=100, K=105, r=0.05, sigma=0.25, T=0.5)

def test_qsp_payoff_circuit_and_price():
    errors = []
    for degree in (4, 12, 24):
        option = QSPOption(**MARKET, n_qubits=5, degree=degree)
        errors.append(option.polynomial_error)
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-3
    option = QSPOption(**MARKET, n_qubits=4, degree=12)
    r = option.quantum_price(epsilon=0.002, seed=0)
    encoded = option.discount*float(option.probabilities @ option.encoded_payoffs)
    assert abs(r['circuit_value'] - encoded) < 1e-10                    # the gates give the polynomial payoff
    assert abs(r['circuit_value'] - r['exact_discrete']) < 0.01 and abs(r['price'] - r['circuit_value']) < r['error_bound']*2
    assert abs(option.exact_price() - option.black_scholes_price()) < 0.05 and r['qubits'] == 8
    for bad in (dict(degree=7), dict(K=1e6)):
        with pytest.raises(ValueError):
            QSPOption(**{**MARKET, **bad})

@pytest.mark.parametrize('kind', ['call', 'put', 'digital'])
def test_schrodingerisation_constant_volatility(kind):
    option = SchrodingerisedOption(**MARKET, kind=kind, n_qubits=5)
    r = option.evolve()
    assert np.abs(r['density'] - option.density_classical()).max() < 1e-5
    assert abs(r['density'].sum() - 1) < 1e-4 and 0 < r['success_probability'] < 1
    assert abs(option.quantum_price()['price'] - option.exact_price()) < 1e-3
    assert abs(option.exact_price() - option.black_scholes_price()) < 0.08

def test_schrodingerisation_local_volatility_and_swap_test():
    option = SchrodingerisedOption(100, 105, 0.05, lambda S: 0.25*(100/S)**0.5, 0.5, n_qubits=5)
    assert np.abs(option.evolve()['density'] - option.density_classical()).max() < 1e-5
    with pytest.raises(ValueError):
        option.black_scholes_price()
    r = option.quantum_price(shots=10**6, seed=0)
    assert abs(r['price'] - option.exact_price()) < 5*r['stderr']

def test_gauss_hermite_moments_and_path_options():
    z, w = gauss_hermite(2)
    assert np.allclose([w @ z**k for k in range(8)], [1, 0, 1, 0, 3, 0, 15, 0])
    geometric = PathOption(100, 100, 0.05, 0.2, 1, 'geometric_asian', n_steps=4, n_qubits=3)
    assert abs(geometric.exact_price() - geometric.closed_form()) < 0.02
    for kind, option in (('asian', 'call'), ('lookback', 'put'), ('up_and_out', 'call')):
        path = PathOption(100, 100, 0.05, 0.2, 1, kind, option, barrier=130, n_steps=3, n_qubits=2)
        r = path.quantum_price(epsilon=0.005, seed=0)
        assert abs(r['price'] - path.exact_price()) < 2*r['error_bound'] and r['qubits'] == 7
        mc = path.classical_price(40000, seed=0, continuous=False)
        assert abs(mc['price'] - path.exact_price()) < 5*mc['stderr']
    european = PathOption(100, 105, 0.05, 0.25, 0.5, 'up_and_out', barrier=1e9, n_steps=1, n_qubits=6)
    # one date: the payoff has a kink, so 64 nodes (spacing about 0.28 standard deviations) give an error of about 0.06
    assert abs(european.exact_price() - black_scholes(**MARKET)) < 0.1
    arithmetic = PathOption(100, 100, 0.05, 0.2, 1, 'asian', n_steps=4, n_qubits=3)
    assert arithmetic.exact_price() > geometric.exact_price()              # arithmetic mean >= geometric mean
    for bad in (dict(kind='cliquet'), dict(kind='up_and_out'), dict(n_steps=9)):
        with pytest.raises(ValueError):
            PathOption(100, 100, 0.05, 0.2, 1, **bad)

def test_bermudan_option():
    option = BermudanOption(100, 100, 0.05, 0.2, 1, 'put', n_steps=4, n_qubits=3)
    assert abs(option.exact_price() - option.binomial_price()) < 0.05
    european = black_scholes(100, 100, 0.05, 0.2, 1, 'put')
    assert option.exact_price() > european + 0.2                           # value of early exercise
    assert option.classical_price() <= option.exact_price() + 1e-9         # a regression policy is never better than optimal
    call = BermudanOption(100, 100, 0.05, 0.2, 1, 'call', n_steps=3, n_qubits=3)
    assert abs(call.exact_price() - black_scholes(100, 100, 0.05, 0.2, 1)) < 0.1      # no dividend: never exercised early
    small = BermudanOption(100, 100, 0.05, 0.2, 1, 'put', n_steps=3, n_qubits=2)
    r = small.quantum_price(epsilon=0.002, seed=0)
    assert abs(r['price'] - r['lsm']) < 0.2 and r['estimations'] == 7 and 0 < r['early_exercise_probability'] < 1

def test_quantum_gradient_and_greeks():
    f = lambda x: 0.3*np.sin(x[:, 0]) + 0.1*x[:, 1]**2
    r = quantum_gradient(f, [0.5, 1.0], n_qubits=7, seed=0)
    assert np.allclose(r['gradient'], [0.3*np.cos(0.5), 0.2], atol=1.5/2**7) and r['qubits'] == 14
    linear = quantum_gradient(lambda x: x @ np.array([0.25, -0.125]), [0.0, 0.0], n_qubits=4, order=1, seed=0)
    assert np.allclose(linear['gradient'], [0.25, -0.125]) and max(linear['distribution'][0]) > 1 - 1e-9     # exact, certain
    for kind in ('call', 'put'):
        g = quantum_greeks(100, 105, 0.05, 0.25, 0.5, kind, n_qubits=5, seed=0)
        for name in ('delta', 'vega', 'rho'):
            assert abs(g[name] - g['exact'][name]) <= 1.01*g['resolution'][name]
    h = 1e-4
    exact = black_scholes_greeks(**MARKET)
    assert abs((black_scholes(100 + h, 105, 0.05, 0.25, 0.5) - black_scholes(100 - h, 105, 0.05, 0.25, 0.5))/(2*h) - exact['delta']) < 1e-6
    assert abs((black_scholes(100, 105, 0.05, 0.25 + h, 0.5) - black_scholes(100, 105, 0.05, 0.25 - h, 0.5))/(2*h) - exact['vega']) < 1e-4

def test_cvar_optimization():
    rng = np.random.default_rng(0)
    R = rng.multivariate_normal([0.05, 0.07], [[0.04, 0.01], [0.01, 0.09]], 16)
    problem = CVaROptimizer(R, alpha=0.8)
    grid = min(problem.cvar([a, 1 - a]) for a in np.linspace(0, 1, 2001))
    exact = problem.minimize('exact', iterations=500)
    assert grid - 1e-9 <= exact['cvar'] + 1e-4 and exact['cvar'] < grid + 1e-3
    w = np.array([0.5, 0.5])
    errors = [np.abs(problem.subgradient(w, 'quantum', n)[0] - problem.subgradient(w)[0]).max() for n in (4, 8)]
    assert errors[1] < errors[0] and errors[1] < 0.02
    quantum = problem.minimize('quantum', iterations=12, n_count=5)
    assert quantum['cvar'] < grid + 0.02 and quantum['oracle_calls'] > 0
    assert abs(quantum['weights'].sum() - 1) < 1e-12 and np.all(quantum['weights'] >= 0)
    losses, p = np.arange(10.0), np.full(10, 0.1)
    assert abs(discrete_cvar(losses, p, 0.8) - 8.5) < 1e-12 and abs(discrete_cvar(losses, p, 0.75) - (9 + 8 + 3.5)/2.5) < 1e-12
    assert np.allclose(project_simplex(np.array([0.5, 0.9, -1.0])), [0.3, 0.7, 0.0])
    with pytest.raises(ValueError):
        CVaROptimizer(R[:10])

def test_etf_construction():
    problem = ETFOptimizer(*random_etf(10, seed=1))
    exact = problem.solve_exact()
    r = problem.solve_vqa(iterations=30, shots=128, seed=0)
    assert exact['feasible'] and r['feasible'] and r['cost'] >= exact['cost'] - 1e-12
    assert r['cost'] <= r['sampled_cost'] and r['cost'] < exact['cost'] + 0.1
    assert min(r['history']) < r['history'][0]
    x = np.array([int(b) for b in exact['selection']])
    assert problem.local_search(x)[1] == pytest.approx(exact['cost'])      # the optimum is a fixed point
    free = ETFOptimizer(np.eye(3), [1, 0, 1])
    assert free.solve_exact()['selection'] == '101' and free.solve_local_search(2)['cost'] == 0
    assert problem.cost(np.ones(10))[0] > problem.tracking_error(np.ones(10))[0]      # over budget: penalty
    with pytest.raises(ValueError):
        ETFOptimizer(np.eye(3), [1, 0])

def test_quantum_copula():
    rng = np.random.default_rng(0)
    for d, m in ((2, 2), (3, 2)):                                          # uniform marginals for any parameters
        model = QuantumCopula(d, m, 1)
        p = model.probabilities(rng.uniform(0, 6, model.n_params))
        for i in range(d):
            assert np.allclose(p.sum(axis=tuple(j for j in range(d) if j != i)), 1/2**m)
    u = gaussian_copula([[1, 0.8], [0.8, 1]], 4000, seed=0)
    data = np.stack([np.exp(3*u[:, 0]), -1/(u[:, 1] + 0.1)], axis=1)          # other marginals, same copula
    assert np.allclose(rank_transform(data), rank_transform(u))
    model = QuantumCopula(2, 2, 2, iterations=60).fit(data)
    independent = model.divergence(model.target_, np.full(16, 1/16))
    assert model.history_[-1] < 0.1*independent
    sample = model.sample(4000, seed=0)
    assert sample.shape == (4000, 2) and data.min() <= sample.min() and sample.max() <= data.max()
    assert np.corrcoef(rank_transform(sample).T)[0, 1] > 0.6
    assert abs(copula_histogram(u, 2).sum() - 1) < 1e-12
    with pytest.raises(ValueError):
        QuantumCopula(4, 4)

def test_one_class_svm_and_average_precision():
    X, labels = synthetic_transactions(60, 6, 3, seed=0)
    K = rbf_kernel(X, X)
    nu, T = 0.2, len(X)
    a, rho = one_class_smo(K, nu, tol=1e-9)
    assert abs(a.sum() - 1) < 1e-12 and a.min() >= 0 and a.max() <= 1/(nu*T) + 1e-15
    G = K @ a                                                              # KKT conditions of the dual
    assert np.all(G[a < 1e-12] >= rho - 1e-6) and np.all(G[a > 1/(nu*T) - 1e-12] <= rho + 1e-6)
    assert np.mean(G < rho - 1e-6) <= nu                                   # nu bounds the fraction of outliers
    model = QuantumOneClassSVM(nu=0.2, n_layers=1).fit(X[labels == 0])
    psi = np.array([np.asarray(reuploading_encode(x, 1).amplitude) for x in (X[:4] - model.mean_)/model.std_])
    score = model.rho_ - np.abs(psi.conj() @ model.support_.T)**2 @ model.weights_
    assert np.allclose(model.score_samples(X[:4]), score)
    far = QuantumOneClassSVM(nu=0.1, kernel='rbf').fit(X[labels == 0])
    assert far.predict([[50.0, 50.0, 50.0]])[0] == 1 and far.score(X, labels) > labels.mean()
    assert average_precision([1, 1, 0, 0], [4, 3, 2, 1]) == 1
    assert abs(average_precision([0, 1, 0, 1], [4, 3, 2, 1]) - 0.5) < 1e-12
    assert abs(average_precision([1, 0, 0, 0], [1, 1, 1, 1]) - 0.25) < 1e-12           # ties
    with pytest.raises(ValueError):
        average_precision([0, 0], [1, 2])

def test_volatility_forecasting():
    returns = simulate_volatility(200, seed=0)
    rv = realized_volatility(returns)
    assert len(rv) == 200 and abs(rv[3] - np.sqrt(np.sum(returns[63:84]**2))) < 1e-15
    constant = mse(rv[150:], rv[:150].mean())
    for model in (HARModel(), VolatilityReservoir(n_hidden=2, seed=0)):
        r = model.fit(rv[:150]).evaluate(rv, 150)
        assert len(r['forecasts']) == 50 and r['mse'] < constant
        short, first = model.forecast(rv[:170])                             # forecasts never use the future
        full, _ = model.forecast(rv)
        assert np.allclose(short, full[:len(short)]) and len(short) == 170 - first + 1
    U = model.unitaries_[0]
    assert np.allclose(U @ U.conj().T, np.eye(len(U)))
    angles = np.random.default_rng(0).uniform(0, 3, (2, 2, 3))
    rho = np.zeros((4, 4), complex)
    rho[0, 0] = 1
    for step in angles[0]:                                                  # explicit simulation of one sequence
        psi = np.ones(1)
        for x in step:
            psi = np.kron(psi, [np.cos(x/2), np.sin(x/2)])
        joint = U @ np.kron(np.outer(psi, psi), rho) @ U.conj().T
        rho = joint.reshape(8, 4, 8, 4).trace(axis1=0, axis2=2)
    assert np.allclose(model.reservoir_features(angles)[0], np.real(np.diag(joint)) @ model.signs_)
    assert qlike([1.0], [0.5]) > qlike([1.0], [1.5])                        # under-forecasts cost more
    with pytest.raises(ValueError):
        HARModel().fit(rv[:10])
