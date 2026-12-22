# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Regression tests for the bugs found by the test campaign of December 22, 2026 (kernels with parameterized encodings, gate set
of compiled circuits, confidence level of VaR, noise model of a circuit) and for the checks of invalid inputs
"""
import numpy as np
import pytest
from Qsun import Qencodes, Qnoise
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, H, Phase, Permutation, RX, RZ, CRY, Unitary, X
from Qsun.Qsimulator import Circuit, simulate
from Qsun.Qcompiler import compile_circuit

PARAMETERIZED = ['YZ_CX_encode', 'HZY_CZ_encode', 'Chebyshev_encode', 'ParamZFeatureMap_encode']

"""
quantum kernels
"""
@pytest.mark.parametrize('name', PARAMETERIZED)
def test_kernel_of_parameterized_encodings(name):
    """the default parameters are the same for every sample: K(x, x) = 1, K symmetric and positive"""
    from Qsun.Qapplication.Qml import QSVC, projected_quantum_kernel, quantum_kernel_matrix
    encode = getattr(Qencodes, name)
    X_ = np.random.default_rng(0).uniform(-1, 1, (12, 3))
    K = quantum_kernel_matrix(X_, X_, encode)
    assert np.allclose(np.diag(K), 1) and np.allclose(K, K.T) and np.linalg.eigvalsh(K)[0] > -1e-9
    assert np.allclose(np.diag(projected_quantum_kernel(X_, X_, encode)), 1)
    model = QSVC(feature_map=encode).fit(X_, np.where(X_[:, 0] > 0, 1, -1))
    assert np.array_equal(model.decision_function(X_), model.decision_function(X_))

def test_encodings_leave_the_global_random_state():
    np.random.seed(5)
    expected = np.random.random()
    np.random.seed(5)
    for name in PARAMETERIZED:
        getattr(Qencodes, name)([0.1, 0.2, 0.3])
    assert np.random.random() == expected

"""
gate set of compiled circuits
"""
def _names(circuit):
    return {next(v for v in entry if isinstance(v, str)) for entry in circuit.visual}

@pytest.mark.parametrize('objective', ['two_qubit', 't_count', 'depth', 'gates'])
@pytest.mark.parametrize('basis', ['cx', 'cz', 'zyz', 'clifford+t'])
def test_compiled_circuit_uses_only_the_basis(basis, objective):
    allowed = {'cz': {'CP'}}.get(basis, {'CX'})
    rng = np.random.default_rng(1)
    for level in (1, 2, 3):
        for n in (2, 3):
            c = Circuit(n)
            c.SWAP(0, 1).T(0).ISWAP(1, 0).H(n - 1).SWAP(n - 1, 0)
            for q in rng.integers(0, n, 3):
                c.S(int(q))
            result = compile_circuit(c, level=level, objective=objective, basis=basis,
                                     epsilon=0.01 if basis == 'clifford+t' else 0.0)
            two_qubit = {next(v for v in e if isinstance(v, str)) for e in result.circuit.visual
                         if sum(not isinstance(v, (str, dict)) for v in e[:2]) == 2}
            assert two_qubit <= allowed and result.verification.accepted

def test_single_swap_in_cnot_basis():
    c = Circuit(2)
    c.SWAP(0, 1)
    assert _names(compile_circuit(c, basis='cx').circuit) == {'CX'}
    assert _names(compile_circuit(c).circuit) == {'SWAP'}              # no basis: the native gates are kept

"""
confidence level of the risk measures
"""
@pytest.mark.parametrize('alpha', [95, 1.2, 0, -1, np.nan])
def test_confidence_level_of_var(alpha):
    from Qsun.Qapplication.Qfinance.Qrisk import DerivativePortfolioRisk, RiskAnalysis, discrete_cvar
    risk = RiskAnalysis([0, 1, 2, 100], [0.25]*4)
    derivative = DerivativePortfolioRisk([(1, 'call', 100, 1.0)], 100, 0.02, 0.2, 0.1, n_qubits=2, degree=4)
    for f in (risk.var, risk.cvar, risk.var_quantum, risk.cvar_quantum, derivative.var, derivative.cvar,
              derivative.var_quantum, derivative.cvar_quantum, derivative.nested_monte_carlo,
              lambda a: discrete_cvar([0, 1], [0.5, 0.5], a)):
        with pytest.raises(ValueError, match='alpha'):
            f(alpha)
    assert risk.var(0.95) == 100 and risk.var(1.0) == 100

def test_risk_probabilities():
    from Qsun.Qapplication.Qfinance.Qrisk import RiskAnalysis
    for p in ([1.5, -0.5], [np.nan, 1], [0, 0], [0.5, 0.3, 0.2]):
        with pytest.raises(ValueError):
            RiskAnalysis([0, 1], p)

"""
noise model of a circuit
"""
def test_simulate_uses_the_noise_of_the_circuit():
    model = Qnoise.NoiseModel(seed=0).add_all_qubit_error(Qnoise.bit_flip(0.5))
    w = Qubit(1, noise=model)
    X(w, 0)
    assert abs(simulate(w).expectation('Z')) < 1e-12 and simulate(w).chosen_method == 'density_matrix'
    ideal = Qnoise.NoiseModel()
    assert np.isclose(simulate(w, noise=ideal).expectation('Z'), -1)                    # the argument wins
    assert np.isclose(simulate(Circuit.from_wavefunction(w)).expectation('Z'), -1)      # only the gates
    with pytest.raises(ValueError, match='noisy'):
        simulate(w, method='mps')
    with pytest.raises(ValueError):
        simulate(w, optimize=True)

def test_copy_of_a_lazy_circuit_keeps_the_noise():
    c = Circuit(2)
    c.H(0)
    c.noise = Qnoise.NoiseModel()
    d = c.copy()
    d.X(1)
    assert d.noise is c.noise and len(c) == 1 and len(d) == 2

"""
invalid inputs
"""
@pytest.mark.parametrize('sample', [[1, np.nan], [np.inf, 0], [1e200, 1e200], [0, 0]])
def test_amplitude_encode_rejects(sample):
    with pytest.raises(ValueError):
        Qencodes.amplitude_encode(sample)

def test_unit_encode_range():
    for sample in ([1.5], [-0.5], [0.2, np.nan]):
        with pytest.raises(ValueError):
            Qencodes.unit_encode(sample)
    a = Qencodes.unit_encode([1 + 1e-15, 0.0]).amplitude                # rounding of a rescaled feature
    assert np.allclose(np.abs(a), [0, 1, 0, 0])

def test_angles_must_be_finite():
    for circuit in (Qubit(2), Circuit(2)):
        for angle in (np.nan, np.inf):
            for gate in (RX, RZ, Phase):
                with pytest.raises(ValueError):
                    gate(circuit, 0, angle)
            with pytest.raises(ValueError):
                CRY(circuit, 0, 1, angle)
        assert circuit.visual == []

def test_unitary_checks_the_matrix():
    for circuit in (Qubit(2), Circuit(2)):
        for matrix in ([[1, 1], [1, 1]], [[np.nan, 0], [0, 1]], [[1, 0], [0, 2]], [[0, 1], [0, 0]]):
            with pytest.raises(ValueError):
                Unitary(circuit, [0], matrix)
        with pytest.raises(TypeError):
            Unitary(circuit, [0], np.eye(4))
        with pytest.raises(TypeError):
            Permutation(circuit, [0, 1], [0, 0, 1, 2])
        assert circuit.visual == []
        Unitary(circuit, [0], [[0.7071, 0.7071], [0.7071, -0.7071]])       # rounded entries are accepted
        Unitary(circuit, [1], np.array([[0, 1], [1, 0]], dtype=np.complex64), controls=[0])

def test_readout_error_is_a_probability():
    for p in ((1.5, None), (-0.1, None), (0.1, 2), (np.nan, None)):
        with pytest.raises(ValueError):
            Qnoise.NoiseModel().add_readout_error(*p)

@pytest.mark.parametrize('method', ['state_vector', 'stabilizer', 'mps', 'sparse', 'decision_diagram', 'tensor_network', 'feynman'])
def test_bitstrings_contain_bits(method):
    c = Circuit(2)
    H(c, 0)
    CNOT(c, 0, 1)
    s = simulate(c, method=method)
    for bits in ('0a', '02', ['00', '1x'], [0, 2]):
        with pytest.raises(ValueError):
            s.probability(bits)
    assert np.isclose(s.probability('11'), 0.5) and np.isclose(s.probability([1, 1]), 0.5)

def test_portfolio_with_one_asset():
    from Qsun.Qapplication.Qfinance.Qportfolio import PortfolioOptimizer, returns_from_prices
    prices = 100*np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 50)))
    for p in (prices, prices[:, None]):
        mu, sigma = returns_from_prices(p)
        assert mu.shape == (1,) and sigma.shape == (1, 1)
        assert PortfolioOptimizer(mu, sigma, budget=1).solve_exact()['selection'] == '1'

def test_option_parameters_are_positive():
    from Qsun.Qapplication.Qfinance import Qoption_pricing as P
    good = dict(S0=100.0, K=100.0, r=0.02, sigma=0.2, T=1.0)
    for name in ('S0', 'K', 'sigma', 'T'):
        for value in (0.0, -1.0, np.nan):
            with pytest.raises(ValueError):
                P.black_scholes(**{**good, name: value})
            if name != 'K':
                for option in (P.EuropeanOption, P.PathOption, P.BermudanOption, P.QSPOption, P.SchrodingerisedOption):
                    with pytest.raises(ValueError):
                        option(**{**good, name: value})
    with pytest.raises(ValueError):
        P.MultiAssetOption((100, -90), 100, 0.02, (0.2, 0.3), 1.0)

def test_query_complexity_of_grover():
    from Qsun.Qperformance.Qanalysis import query_complexity
    for marked in (0, -1, 17):
        with pytest.raises(ValueError):
            query_complexity('grover', n=4, marked=marked)
    assert query_complexity('grover', n=4, marked=16)['quantum'] == 0
