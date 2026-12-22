# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Regression tests for the second test campaign of December 22, 2026 (decoding of the repetition codes, noise model of a circuit,
probabilities), and closed forms for functions whose mistakes the other tests did not notice (found by mutation testing)
"""
import itertools
import numpy as np
import pytest
from math import comb
from Qsun import Qnoise
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, H, RX, RY, X
from Qsun.Qsimulator import Circuit, simulate
from Qsun.Qnetwork import (QuantumNetwork, StabilizerCode, chain_network, five_qubit_code, repetition_code, ring_network,
                           shor_code, star_network, steane_code)

"""
error correction
"""
CODES = [(repetition_code(3, 'bit'), 'X'), (repetition_code(3, 'phase'), 'Z'), (repetition_code(5, 'bit'), 'X'),
         (repetition_code(5, 'phase'), 'Z'), (shor_code(), 'XYZ'), (steane_code(), 'XYZ'), (five_qubit_code(), 'XYZ')]

@pytest.mark.parametrize('code, errors', CODES, ids=lambda v: getattr(v, 'name', v))
def test_every_code_corrects_its_errors(code, errors):
    """one error of each kind for all the codes, up to two for the repetition codes of 5 qubits; the state is restored
    (two wrong corrections can cancel, so every number of errors is tested)"""
    from Qsun.Qnetwork.Qqec import pauli_matrix
    weight = 2 if code.n == 5 and len(errors) == 1 else 1
    psi = code.encode(0.6, 0.8j).amplitude
    cases = [(qubits, letters) for w in range(1, weight + 1) for qubits in itertools.combinations(range(code.n), w)
             for letters in itertools.product(errors, repeat=w)]
    for qubits, letters in cases:
        error = ['I']*code.n
        for q, c in zip(qubits, letters):
            error[q] = c
        error = ''.join(error)
        correction = code.decode(code.syndrome(error))
        out = pauli_matrix(correction) @ (pauli_matrix(error) @ psi)
        assert abs(np.vdot(out, psi)) == pytest.approx(1), (error, correction)

@pytest.mark.parametrize('n', [3, 5])
@pytest.mark.parametrize('kind', ['bit', 'phase'])
def test_repetition_code_rate(n, kind):
    """logical error rate = probability that more than half of the qubits are flipped"""
    p = 0.08
    rate = repetition_code(n, kind).logical_error_rate(*((p, 0, 0) if kind == 'bit' else (0, 0, p)), n_shots=200000, seed=0)
    exact = sum(comb(n, k)*p**k*(1 - p)**(n - k) for k in range((n + 1)//2, n + 1))
    assert abs(rate['logical_error_rate'] - exact) < 5*rate['stderr']

@pytest.mark.parametrize('kind, letter', [('bit', 'X'), ('phase', 'Z')])
def test_repetition_code_with_an_erasure(kind, letter):
    """5 qubits, one of them erased: one more error of the right kind is corrected"""
    code = repetition_code(5, kind)
    for lost, q in itertools.permutations(range(5), 2):
        tx, tz = code._erasure_table((lost,))
        error = ''.join(letter if i == q else 'I' for i in range(5))
        index = int(''.join(map(str, code.syndrome(error))), 2)
        # on the qubits that are left the correction is exactly the error
        keep = [i for i in range(5) if i != lost]
        x, z = np.array([c == 'X' for c in error]), np.array([c == 'Z' for c in error])
        assert np.array_equal(tx[index][keep], x[keep]) and np.array_equal(tz[index][keep], z[keep])

def test_invalid_codes_and_probabilities():
    with pytest.raises(ValueError, match='independent'):
        StabilizerCode('repeated', ['ZZI', 'ZZI'], 'XXX', 'ZII')
    with pytest.raises(ValueError, match='independent'):
        StabilizerCode('too few', ['ZZI'], 'XXX', 'ZII')
    code = five_qubit_code()
    for options in (dict(p_x=-0.1), dict(p_x=0.5, p_y=0.5, p_z=0.5), dict(p_x=np.nan), dict(p_x=0, erasure=1.5),
                    dict(p_x=0, measurement_error=-0.1)):
        with pytest.raises(ValueError):
            code.logical_error_rate(n_shots=10, **options)
    assert code.logical_error_rate(1/3, 1/3, 1/3, n_shots=10, seed=0)['physical_error_rate'] == 1

"""
noise model of a circuit
"""
def _model():
    return Qnoise.NoiseModel(seed=0).add_all_qubit_error(Qnoise.bit_flip(0.5))

def test_density_matrix_uses_the_noise_of_the_circuit():
    from Qsun.Qperformance.Qverify import channel_process_fidelity, circuit_choi
    w = Qubit(1, noise=_model())
    X(w, 0)
    assert abs(Qnoise.density_matrix(w).expectation('Z')) < 1e-12
    assert Qnoise.density_matrix(w, Qnoise.NoiseModel()).expectation('Z') == pytest.approx(-1)      # the argument wins
    assert channel_process_fidelity(circuit_choi(w), np.array([[0, 1], [1, 0]])) == pytest.approx(0.5)

def test_lazy_circuits_keep_the_noise():
    from Qsun.Qqasm import from_qasm
    model = _model()
    c = Circuit(1)
    c.X(0)
    c.noise = model
    assert c.to_wavefunction().noise is model
    z = [np.diff(c.to_wavefunction().probabilities())[0] for _ in range(60)]
    assert min(z) == -1 and max(z) == 1                                                     # different trajectories
    imported = from_qasm(c.to_qasm(), lazy=True, noise=model)
    assert imported.noise is model and abs(simulate(imported).expectation('Z')) < 1e-12

"""
probabilities and readout
"""
def test_risk_accepts_rounding_errors():
    from Qsun.Qapplication.Qfinance.Qrisk import RiskAnalysis
    risk = RiskAnalysis([0, 1, 2], [3, 1, -1e-15])                                          # not normalized
    assert risk.probabilities.min() == 0 and risk.expected_loss() == pytest.approx(0.25)
    assert risk.cdf(0) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        RiskAnalysis([0, 1], [1, -1e-3])

def test_counts_and_readout_mitigation():
    model = Qnoise.NoiseModel().add_readout_error(0.1, 0.3)
    p = np.array([0.5, 0, 0.2, 0.3])
    A = np.array([[0.9, 0.3], [0.1, 0.7]])
    measured = Qnoise.apply_readout_error(p, model)
    assert np.allclose(measured, np.kron(A, A) @ p) and np.allclose(Qnoise.mitigate_readout(measured, model), p)
    # closest point of the simplex, against a grid search
    noisy = np.array([0.98, 0.02])
    raw, fixed = (Qnoise.mitigate_readout(noisy, model, project=k) for k in (False, True))
    grid = np.linspace(0, 1, 10001)
    best = grid[np.argmin((grid - raw[0])**2 + (1 - grid - raw[1])**2)]
    assert raw.min() < 0 and np.allclose(fixed, [best, 1 - best], atol=1e-4)
    assert np.allclose(Qnoise.counts_to_probabilities(['00', '10', '11'], [2, 1, 1], 2), [0.5, 0, 0.25, 0.25])
    bits, counts = Qnoise.measure_noisy(np.array([1.0, 0]), 20000, model, seed=0)
    assert set(map(str, bits)) == {'0', '1'} and abs(counts[1]/20000 - 0.1) < 0.02

"""
encoding and analysis
"""
def test_dense_encode_is_two_rotations_per_qubit():
    x = np.array([0.3, -1.1, 0.7, 2.0])
    circuit = Qubit(2)
    for q in range(2):
        RX(circuit, q, x[q])
        RY(circuit, q, -x[q + 2])
    from Qsun.Qencodes import dense_encode
    assert np.allclose(dense_encode(x).amplitude, circuit.amplitude)

def test_renyi_entropies():
    from Qsun.Qperformance.Qanalysis import entanglement_entropy
    p = np.cos(0.4)**2
    circuit = Qubit(2)
    RY(circuit, 0, 0.8)
    CNOT(circuit, 0, 1)
    for alpha in (0.5, 2, 3):
        assert entanglement_entropy(circuit, [0], alpha) == pytest.approx(np.log2(p**alpha + (1 - p)**alpha)/(1 - alpha))
    assert entanglement_entropy(circuit, [0]) == pytest.approx(-p*np.log2(p) - (1 - p)*np.log2(1 - p))
    assert entanglement_entropy(circuit, [0], 'inf') == pytest.approx(-np.log2(p))

def test_expressibility_and_gradients():
    from Qsun.Qmeas import pauli_expectation
    from Qsun.Qperformance.Qanalysis import entangling_capability, expressibility, gradient_variance
    def rotation(theta):
        circuit = Qubit(1)
        RX(circuit, 0, theta[0])
        return circuit
    def bell(theta):
        circuit = Qubit(2)
        H(circuit, 0)
        CNOT(circuit, 0, 1)
        return circuit
    assert expressibility(lambda theta: Qubit(1), 1, 20, bins=75, seed=0) == pytest.approx(np.log(75))      # one state only
    assert entangling_capability(bell, 1, 3, seed=0) == pytest.approx(1)
    # C = cos(theta): dC/dtheta = -sin(theta) at the random angles
    angles = np.random.default_rng(3)
    exact = [-np.sin(angles.uniform(0, 2*np.pi, 1)[0]) for _ in range(50)]
    out = gradient_variance(rotation, lambda c: pauli_expectation(c, 0, 'Z'), 1, 0, 50, seed=3)
    assert out['mean'] == pytest.approx(np.mean(exact)) and out['variance'] == pytest.approx(np.var(exact))

"""
networks
"""
def test_network_metrics_of_known_graphs():
    from Qsun.Qnetwork import (algebraic_connectivity, average_path_length, clustering_coefficient, degree_distance,
                               spectral_distance)
    chain, ring, star = chain_network(4), ring_network(6), star_network(4)
    assert average_path_length(chain) == pytest.approx(10/6) and average_path_length(star) == pytest.approx(1.6)
    assert average_path_length(ring) == pytest.approx(1.8)
    assert algebraic_connectivity(ring) == pytest.approx(2 - 2*np.cos(2*np.pi/6))
    assert algebraic_connectivity(star) == pytest.approx(1)
    kite = QuantumNetwork()                                      # a triangle 0 1 2 and the node 3 linked to 2
    for u, v in [(0, 1), (1, 2), (0, 2), (2, 3)]:
        kite.add_edge(u, v)
    assert clustering_coefficient(kite) == pytest.approx((1 + 1 + 1/3 + 0)/4) and clustering_coefficient(star) == 0
    assert spectral_distance(ring, ring) == 0 and degree_distance(ring, ring) == 0
    assert degree_distance(chain, ring) == pytest.approx(0.5)    # half of the nodes of the chain have degree 1
    # normalized Laplacian: 0, 1, 1, 1, 2 (star) and 0, 1/2, 1/2, 3/2, 3/2, 2 (ring)
    grid = np.linspace(0, 1, 5)
    ring_values = np.interp(grid, np.linspace(0, 1, 6), [0, 0.5, 0.5, 1.5, 1.5, 2])
    assert spectral_distance(star, ring) == pytest.approx(np.mean(np.abs(ring_values - [0, 1, 1, 1, 2])))

"""
portfolio
"""
def test_annualized_returns():
    from Qsun.Qapplication.Qfinance.Qportfolio import returns_from_prices
    mu, sigma = returns_from_prices([[100, 50], [110, 50], [99, 55]], periods_per_year=10)
    r = np.array([[0.1, 0], [-0.1, 0.1]])
    assert np.allclose(mu, 10*r.mean(axis=0)) and np.allclose(sigma, 10*np.cov(r.T))

def test_cvar_of_the_variational_portfolio():
    from Qsun.Qapplication.Qfinance.Qportfolio import PortfolioOptimizer, random_market
    from Qsun.Qapplication.Qoptimization import hardware_efficient_ansatz, qubo_diagonal
    model = PortfolioOptimizer(*random_market(3, seed=0), budget=1)
    for alpha in (0.2, 1.0):
        out = model.solve_vqe(n_layers=1, alpha=alpha, iterations=5, n_restarts=2, seed=0)
        p = hardware_efficient_ansatz(out['theta'], 3, 1).probabilities()
        costs, order = qubo_diagonal(model.Q, model.offset), np.argsort(qubo_diagonal(model.Q, model.offset))
        left, total = alpha, 0.0
        for i in order:                                          # mean of the best fraction alpha
            total += min(p[i], left)*costs[i]
            left -= min(p[i], left)
        assert out['cvar'] == pytest.approx(total/alpha)

def test_portfolio_objective():
    """q x^T Sigma x - mu^T x: enumeration, and the QUBO on the portfolios that respect the budget"""
    from Qsun.Qapplication.Qfinance.Qportfolio import PortfolioOptimizer, random_market
    from Qsun.Qapplication.Qoptimization import qubo_diagonal
    mu, sigma = random_market(4, seed=2)
    model = PortfolioOptimizer(mu, sigma, risk_factor=0.7, budget=2)
    cost = {x: 0.7*np.array(x) @ sigma @ np.array(x) - mu @ np.array(x) for x in itertools.product([0, 1], repeat=4)}
    assert np.allclose(model.objective, list(cost.values()))
    best = min((x for x in cost if sum(x) == 2), key=cost.get)
    assert model.solve_exact()['selection'] == ''.join(map(str, best))
    qubo = qubo_diagonal(model.Q, model.offset)
    assert np.allclose(qubo[model.feasible], model.objective[model.feasible]) and np.argmin(qubo) == model.optimum
