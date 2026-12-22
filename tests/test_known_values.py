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
from Qsun.Qgates import CNOT, H, RX, RY, Unitary, X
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

"""
Third test campaign: the gate log owns its data, fidelity test, invalid data
"""
def test_gate_log_does_not_share_the_arrays_of_the_caller():
    """one matrix reused for several gates: every gate keeps the values it was given"""
    matrix = np.empty((2, 2), dtype=complex)
    real, lazy = Qubit(1), Circuit(1)
    for k in range(1, 6):
        c, s = np.cos(0.05*k), np.sin(0.05*k)
        matrix[:] = [[c, -1j*s], [-1j*s, c]]                     # RX(k/10)
        for circuit in (real, lazy):
            Unitary(circuit, [0], matrix)
    matrix[:] = 0
    for value in (simulate(real).expectation('Z'), simulate(lazy).expectation('Z'),
                  Qnoise.density_matrix(real).expectation('Z')):
        assert value == pytest.approx(np.cos(1.5))

def test_diagonal_and_permutation_are_copied():
    from Qsun.Qgates import Diagonal, Permutation
    for circuit in (Qubit(1), Circuit(1)):
        phases, permutation = np.array([1.0, -1.0]), np.array([1, 0])
        H(circuit, 0)
        Diagonal(circuit, phases)
        H(circuit, 0)                                            # |1>
        Permutation(circuit, [0], permutation)                   # |0>
        phases[:], permutation[:] = 1, [0, 1]
        assert simulate(circuit).expectation('Z') == pytest.approx(1)

def test_copies_of_lazy_circuits_are_independent():
    c = Circuit(1)
    c.X(0)
    c.Unitary([0], [[0, 1], [1, 0]])
    for d in (c.copy(), Circuit.from_wavefunction(c)):
        d.visual[0][1] = 'Z'
        d.visual[1][2]['matrix'] = np.eye(2)
        assert c.visual[0] == [0, 'X'] and np.array_equal(c.visual[1][2]['matrix'], [[0, 1], [1, 0]])

def test_fidelity_test_accepts_a_perfect_state():
    """interval of half-width epsilon: F = 1 is accepted at the default threshold, F = 0.8 is not"""
    from Qsun.Qperformance.Qverify import depolarized_state, fidelity_test
    from Qsun.Qgates import T
    psi = Qubit(2)
    H(psi, 0)
    CNOT(psi, 0, 1)
    T(psi, 1)
    for seed in range(3):
        good = fidelity_test(psi, psi, seed=seed)
        assert good.accepted and np.diff(good.interval)[0] == pytest.approx(0.1)
    assert not fidelity_test(depolarized_state(psi, 0.8/3), psi, seed=0).accepted

@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_data_complexity_rejects_invalid_data(bad):
    from Qsun.Qperformance.Qdata import Classical
    X_ = np.random.default_rng(0).normal(size=(30, 2))
    X_[3, 1] = bad
    with pytest.raises(ValueError, match='finite'):
        Classical.mutual_information(X_[:, 0], X_[:, 1])
    for name in ('total_correlation', 'differential_entropy', 'intrinsic_dim_twonn', 'kernel_effective_rank', 'betti_numbers'):
        with pytest.raises(ValueError, match='finite'):
            getattr(Classical, name)(X_)

"""
closed forms for the gaps found by mutation testing
"""
def test_cap_values():
    """smallest value of the list with E[(v - cap)^+] <= tolerance E[v]"""
    from Qsun.Qapplication.Qfinance.Qestimation import cap_values
    rng = np.random.default_rng(0)
    for tolerance in (1e-3, 0.05, 0.3)*5:
        p, v = rng.dirichlet(np.ones(8)), rng.lognormal(0, 2, 8)
        capped, error = cap_values(p, v, tolerance)
        excess = {c: p @ np.maximum(v - c, 0) for c in v}
        cap = min(c for c in v if excess[c] <= tolerance*(p @ v))
        assert np.allclose(capped, np.minimum(v, cap)) and error == pytest.approx(excess[cap], abs=1e-12)

def test_partial_transpose_of_each_qubit():
    from Qsun.Qnetwork import partial_transpose
    rng = np.random.default_rng(1)
    A, B = (rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)) for _ in range(2))
    assert np.allclose(partial_transpose(np.kron(A, B), 0), np.kron(A.T, B))
    assert np.allclose(partial_transpose(np.kron(A, B), 1), np.kron(A, B.T))

def test_bermudan_regression():
    """4 prices per date and a cubic regression at the first date: between the European price and the exact Bermudan price"""
    from Qsun.Qapplication.Qfinance.Qoption_pricing import BermudanOption
    option = BermudanOption(100, 110, 0.06, 0.25, 1.0, n_steps=2, n_qubits=2, basis_degree=3)
    p = np.array(option.probabilities)
    european = np.exp(-0.06)*(p @ np.maximum(110 - option.paths[:, -1], 0))
    assert option.exact_price() > european + 0.1 and option.exact_price() >= 10                 # 10: exercise now
    assert european <= option.classical_price() <= option.exact_price() + 1e-9
    assert option.classical_price() == pytest.approx(option.exact_price(), rel=0.01)

@pytest.mark.parametrize('beta', [0.6, 0.7, 0.8])
def test_lchs_quadrature(beta):
    """sum_j c_j exp(-i k_j x) = exp(-x) on [0, norm], also between the points used to choose the register"""
    from Qsun.Qapplication.Qphysics.Qpde import lchs_nodes
    for norm, epsilon in ((0.0, 1e-2), (3.0, 1e-2), (12.0, 1e-3)):
        k0, h, c = lchs_nodes(norm, epsilon, beta)
        nodes = k0 + h*np.arange(len(c))
        x = np.linspace(0, norm, 1717)
        assert np.log2(len(c)) % 1 == 0 and nodes[-1] == pytest.approx(-k0)
        assert np.abs(np.exp(-1j*np.outer(x, nodes)) @ c - np.exp(-x)).max() < 1.05*epsilon

def test_placement_against_enumeration():
    """the local search finds the best placement of the five-qubit code on a small network"""
    from Qsun.Qnetwork import (estimated_logical_error_rate, grid_network, optimize_placement, placement_exposure,
                               qubit_pauli_noise)
    network, code = grid_network(2, 2, fidelity=0.97), five_qubit_code()
    def score(placement):
        exposed = placement_exposure(network, 0, list(placement))[0]
        return estimated_logical_error_rate(code, exposed, 0.02, qubit_pauli_noise(network, 0, list(placement)))
    best = min(score(x) for x in itertools.product([1, 2, 3], repeat=5) if max(x.count(v) for v in x) <= 2)
    out = optimize_placement(network, 'five', 0, q=0.02, n_restarts=5, n_steps=100, seed=0)
    assert out['estimate'] == pytest.approx(score(out['placement'])) and out['estimate'] == pytest.approx(best)

def test_samplers_and_network_copies():
    from Qsun.Qnetwork import random_network, sample_network
    from Qsun.Qnetwork.Qsampling import SAMPLERS
    network = random_network(12, 0.3, seed=3)
    for name in SAMPLERS:
        sample = sample_network(network, name, 5, seed=0)
        assert sample.number_of_nodes() == 5 and set(sample.node_list()) <= set(network.node_list())
        assert all(network.has_edge(u, v) for u, v in sample.edge_list())
    links, other = network.number_of_edges(), network.copy()
    other.edges[other.edge_list()[0]]['fidelity'] = 0.1
    other.remove_node(other.node_list()[0])
    assert network.number_of_nodes() == 12 and network.number_of_edges() == links
    assert min(data['fidelity'] for data in network.edges.values()) > 0.5

def test_diagonal_gates_with_every_simulator_choice():
    """strings of Z (one Pauli operator), CZ-like and generic phases: simulate() agrees with the state vector"""
    from Qsun.Qgates import Diagonal
    rng = np.random.default_rng(0)
    z = np.array([[1, 1], [1, -1]])
    diagonals = [np.ones(8), 1j*np.kron(np.kron(z[1], z[0]), z[1]), np.array([1]*7 + [-1]), np.exp(1j*rng.uniform(0, 6, 8))]
    for d in diagonals:
        circuit = Circuit(3)
        for q in range(3):
            H(circuit, q)
        Diagonal(circuit, d)
        for q in range(3):
            H(circuit, q)
        CNOT(circuit, 0, 2)
        exact = circuit.to_wavefunction().probabilities()
        bits = [format(i, '03b') for i in range(8)]
        methods = ['auto', 'clifford_t', 'state_vector'] + (['stabilizer'] if any(d is k for k in diagonals[:2]) else [])
        for method in methods:
            assert np.allclose(simulate(circuit, method=method).probability(bits), exact)
    with pytest.raises(ValueError, match='Clifford'):
        simulate(circuit, method='stabilizer')

"""
Fourth test campaign: Grover circuits in the simulators, time of the Clifford+T compilation, ASCII drawings
"""
@pytest.mark.parametrize('method', ['auto', 'state_vector', 'mps', 'sparse', 'decision_diagram', 'clifford_t', 'tensor_network',
                                    'feynman', 'schrodinger_feynman'])
def test_grover_circuit_with_the_simulators(method):
    from Qsun.Qapplication.Qalgorithm import grover
    circuit = grover(3, [5])
    s = simulate(circuit, method=method)
    bits = [format(i, '03b') for i in range(8)]
    assert np.allclose(s.probability(bits), circuit.probabilities())
    assert s.expectation('ZIZ') == pytest.approx(circuit.probabilities() @ [1, -1, 1, -1, -1, 1, -1, 1])

def test_noisy_grover_circuit():
    """the noise acts once after the diffusion, on every qubit, as in density_matrix"""
    from Qsun.Qapplication.Qalgorithm import grover
    circuit = grover(3, [5])
    model = Qnoise.NoiseModel().add_all_qubit_error(Qnoise.amplitude_damping(0.02))
    exact = Qnoise.density_matrix(circuit, model)
    for method in ('auto', 'low_rank', 'pauli_propagation'):
        assert simulate(circuit, method=method, noise=model).expectation('ZIZ') == pytest.approx(exact.expectation('ZIZ'))
    s = simulate(circuit, method='trajectories', noise=model, trajectories=400, seed=0)
    assert abs(s.expectation('ZIZ') - exact.expectation('ZIZ')) < 5*s.stderr + 1e-9

def test_grover_on_more_qubits():
    """10 qubits: the cost estimates and the simulation do not build 2^10 x 2^10 matrices"""
    from Qsun.Qapplication.Qalgorithm import grover
    from Qsun.Qperformance.Qanalysis import simulation_cost
    circuit = grover(10, [77, 500], iterations=3)
    assert 'state_vector' in simulation_cost(circuit)['methods']
    assert simulate(circuit).probability(format(77, '010b')) == pytest.approx(circuit.probabilities()[77])

@pytest.mark.parametrize('n', [1, 2, 3])
def test_diffusion_in_the_compiler_and_the_verifier(n):
    from Qsun.Qapplication.Qalgorithm import diffusion
    from Qsun.Qperformance.Qverify import circuit_equivalence
    circuit = Qubit(n)
    H(circuit, 0)
    X(circuit, n - 1)
    diffusion(circuit)
    RX(circuit, 0, 0.3)
    from Qsun.Qcompiler import compile_circuit
    for options in (dict(level=1), dict(), dict(basis='cx'), dict(basis='clifford+t', epsilon=0.3)):
        assert compile_circuit(circuit, **options).verification.accepted
    for method in ('unitary', 'decision_diagram'):
        assert circuit_equivalence(circuit, circuit, method=method).accepted

def test_clifford_t_of_rotations_is_fast():
    """rotations about X, Y or Z: a word within epsilon in much less than a second, close to 3 log2(1/epsilon) T gates"""
    import time
    from Qsun.Qcompiler import approximate_one_qubit
    from Qsun.Qnoise.Qdensity import _rotation
    from Qsun.Qcompiler.Qapproximate import _product, _word_distance
    rng = np.random.default_rng(0)
    start = time.perf_counter()
    for axis in ('RX', 'RY', 'RZ', 'P')*5:
        U = _rotation(axis, rng.uniform(-3, 3))
        word, error = approximate_one_qubit(U, 0.001)
        assert error <= 0.001 and _word_distance(U, _product([g[1:] for g in word])) == pytest.approx(error)
        assert sum(g[1] == 'T' for g in word) <= 40
    assert time.perf_counter() - start < 10                      # about 0.2 s (before: several seconds for each gate)

def test_ascii_drawing():
    circuit = Qubit(2)
    for _ in range(20):
        H(circuit, 0)
        CNOT(circuit, 0, 1)
    text = circuit.circuit_text(style='ascii', max_width=40)
    assert text.isascii() and text.count('\n\n') > 1             # wrapped into several blocks
    assert '»' in circuit.circuit_text(max_width=40)

"""
Fifth test campaign: cost estimate of large gates, labels and lengths of the links, formulas without a test
"""
@pytest.mark.parametrize('kind', ['Permutation', 'Unitary'])
def test_cost_of_a_large_gate_is_fast(kind):
    """the method for a circuit with one 9-qubit gate is chosen at once (before: about 10 s, minutes for 10 qubits)"""
    import time
    circuit, rng = Circuit(9), np.random.default_rng(0)
    for q in range(9):
        circuit.RY(q, 0.1*q)
    if kind == 'Permutation':
        circuit.Permutation(range(9), rng.permutation(512))
    else:
        circuit.Unitary(range(9), np.linalg.qr(rng.normal(size=(512, 512)))[0])
    start = time.perf_counter()
    s = simulate(circuit)
    assert time.perf_counter() - start < 3
    assert np.allclose(s.statevector(), circuit.to_wavefunction().amplitude)

def test_links_between_labels_with_the_same_text():
    network = QuantumNetwork()
    network.add_edge(1, '1', fidelity=0.9).add_edge('1', 'x', fidelity=0.8)
    assert network.has_edge(1, '1') and network.has_edge('1', 1)
    network.add_edge('1', 1, fidelity=0.7)
    assert network.number_of_edges() == 2 and network.edge(1, '1')['fidelity'] == 0.7
    assert network.shortest_path(1, 'x', 'fidelity') == [1, '1', 'x']
    network.remove_edge('1', 1)
    assert not network.has_edge(1, '1') and network.neighbors(1) == []

@pytest.mark.parametrize('options', [dict(length=-1), dict(length=np.nan), dict(attenuation=-0.2), dict(p_detect=1.5),
                                     dict(p_detect=-0.1), dict(attempt_time=0.0), dict(attempt_time=-1.0)])
def test_invalid_links(options):
    network = QuantumNetwork()
    with pytest.raises(ValueError):
        network.add_edge(0, 1, **options)
    assert network.number_of_nodes() == 0 and network.number_of_edges() == 0

def _pauli(word):
    from Qsun.Qnetwork.Qqec import pauli_matrix
    return pauli_matrix(word)

def _exp(H, t):
    w, V = np.linalg.eigh(H)
    return (V*np.exp(-1j*t*w)) @ V.conj().T

def test_reservoir_unitary():
    """exp(-i tau (h sum Z_i + sum J_ij X_i X_j)) for tau different from 1"""
    from Qsun.Qapplication.Qml import QuantumReservoir
    rng = np.random.default_rng(4)
    H_ = 0.3*(_pauli('ZII') + _pauli('IZI') + _pauli('IIZ')).astype(complex)
    for word in ('XXI', 'XIX', 'IXX'):
        H_ = H_ + rng.uniform(-1, 1)*_pauli(word)
    assert np.allclose(QuantumReservoir(3, tau=0.7, h=0.3, seed=4).unitary, _exp(H_, 0.7))

@pytest.mark.parametrize('order', [1, 2])
def test_product_formula_step_by_step(order):
    """Pauli strings with Y (complex phases), against the product of the dense exponentials"""
    from Qsun.Qapplication.Qphysics.Qmany_body import time_evolution
    H_ = [(0.3, 'XYI'), (0.5, 'ZIX'), (1.0, 'IYY')]
    rng = np.random.default_rng(1)
    psi = rng.normal(size=8) + 1j*rng.normal(size=8)
    psi = psi/np.linalg.norm(psi)
    terms = [_exp(c*_pauli(p), 0.2/order) for c, p in H_]
    step = np.eye(8)
    for factor in terms if order == 1 else terms + terms[::-1]:
        step = factor @ step
    assert np.allclose(time_evolution(H_, psi, 0.4, n_steps=2, order=order), step @ step @ psi)

def test_rank_transform():
    from Qsun.Qapplication.Qfinance.Qgenerative import rank_transform
    assert np.allclose(rank_transform(np.array([[3.0, 1], [1, 5], [2, 9]])), np.array([[2.5, 0.5], [0.5, 1.5], [1.5, 2.5]])/3)

def test_amplitude_estimation_grover_operator():
    """Q = (2|psi><psi| - 1)(1 - 2 P_good), with eigenphases +-2 theta, a = sin^2(theta)"""
    from Qsun.Qapplication.Qalgorithm.Qmonte_carlo import grover_operator, state_preparation_matrix
    psi = np.sqrt([0.3, 0.2, 0.1, 0.4])
    Q = grover_operator(state_preparation_matrix(psi), [1, 3])
    assert np.allclose(Q, (2*np.outer(psi, psi) - np.eye(4)) @ np.diag([1, -1, 1, -1]))
    phases = np.abs(np.angle(np.linalg.eigvals(Q)))
    assert np.min(np.abs(phases - 2*np.arcsin(np.sqrt(0.6)))) < 1e-9
