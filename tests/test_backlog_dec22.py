# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tests of the improvements of Dec 22, 2026: Ross-Selinger synthesis, SWAP absorption, multi-controlled gates, new simulators,
strict random equivalence check, exact QAOA gradients, ADAPT-VQE escape, tensor loading, Heston, several assets, derivative risk
"""
import numpy as np
import pytest
from Qsun import Qgates
from Qsun.Qnoise import NoiseModel, depolarizing
from Qsun.Qsimulator import Circuit, simulate
from Qsun.Qcompiler import (approximate_one_qubit, approximate_rz, compile_circuit, controlled_gate, coupling_edges,
                            exact_synthesis, multi_controlled_x)
from Qsun.Qcompiler.Qapproximate import _database_word, _product, _word_distance
from Qsun.Qcompiler.Qgate_tools import equal_up_to_phase
from Qsun.Qperformance.Qverify import circuit_equivalence, circuit_unitary
from Qsun.Qapplication.Qalgorithm import QFT
from Qsun.Qapplication.Qoptimization import (QAOA, QWOA, AdaptVQE, fermi_hubbard, finite_difference_gradient, qubo_diagonal)

RZ = lambda t: np.diag(np.exp([-0.5j*t, 0.5j*t]))
T_COUNT = lambda word: sum('T' in g for g in word)

def _unitary(seed):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)))[0]

@pytest.mark.parametrize('epsilon', [1e-1, 1e-3, 1e-5, 1e-8, 1e-10])
def test_ross_selinger(epsilon):
    for angle in np.random.default_rng(1).uniform(-7, 7, 6):
        word = approximate_rz(angle, epsilon)
        assert _word_distance(RZ(angle), _product(word)) <= epsilon
        assert T_COUNT(word) <= 3*np.log2(1/epsilon) + 12
        assert {g[0] for g in word} <= {'H', 'S', 'T', 'X', 'Y', 'Z', 'P', 'XS', 'RX'}

def test_ross_selinger_special_cases():
    for k in range(-4, 9):                                              # exact gates
        word = approximate_rz(k*np.pi/4, 1e-9)
        assert T_COUNT(word) == k % 2 and _word_distance(RZ(k*np.pi/4), _product(word)) < 1e-14
    for angle in (1e-5, np.pi/4 + 1e-6, np.pi - 1e-7, -np.pi/8):        # close to exact gates
        assert _word_distance(RZ(angle), _product(approximate_rz(angle, 1e-8))) <= 1e-8
    for angle in (0.3, 1.1):                                            # close to the optimum of the exhaustive search
        assert T_COUNT(approximate_rz(angle, 3e-3)) <= T_COUNT(_database_word(RZ(angle), 3e-3)[0]) + 8
    for epsilon in (1e-4, 1e-9):
        word, error = approximate_one_qubit(_unitary(0), epsilon)
        assert error <= epsilon and T_COUNT(word) <= 9*np.log2(1/epsilon) + 45
    u, t = (1, 0, 0, 0), (1, 0, 0, 0)                                   # [[1, -1], [1, 1]]/sqrt(2)
    word = [g[1:] if isinstance(g[0], int) else g for g in exact_synthesis(u, t, 1)]
    assert _word_distance(np.array([[1, -1], [1, 1]])/np.sqrt(2), _product(word)) < 1e-14
    for bad in (lambda: approximate_rz(1, 1e-15), lambda: approximate_one_qubit(np.eye(2), 0), lambda: exact_synthesis(u, u, 0)):
        with pytest.raises(ValueError):
            bad()

@pytest.mark.parametrize('k', [1, 2, 3, 5, 6])
def test_controlled_gates_without_ancilla(k):
    order = [int(q) for q in np.random.default_rng(k).permutation(k + 1)]
    A = _unitary(k)
    for M in (A, A/np.sqrt(np.linalg.det(A)), np.diag([1, 1j]), np.array([[0, 1], [1, 0]])):
        circuit = Circuit(k + 1)
        Qgates.Unitary(circuit, [order[k]], M, controls=order[:k])
        log = controlled_gate(M, order[:k], order[k])
        assert equal_up_to_phase(circuit_unitary(Circuit.from_log(k + 1, log)), circuit_unitary(circuit), 1e-9)
    count = lambda M, k: sum(g[-1] == 'CX' for g in controlled_gate(M, range(k), k))
    assert count(RZ(0.3), 10) - count(RZ(0.3), 8) == 48                 # linear for a rotation

def test_multi_controlled_x_with_dirty_qubits():
    circuit = Circuit(7)
    Qgates.Unitary(circuit, [4], np.array([[0, 1], [1, 0]]), controls=[0, 1, 2, 3])
    log = multi_controlled_x([0, 1, 2, 3], 4, [5, 6])
    assert equal_up_to_phase(circuit_unitary(Circuit.from_log(7, log)), circuit_unitary(circuit), 1e-9)
    assert sum(g[-1] == 'CX' for g in log) == 30
    with pytest.raises(ValueError):
        multi_controlled_x([0, 1, 2, 3], 4, [5])

def test_absorbed_swaps():
    for n in (3, 5):
        circuit = Circuit(n)
        QFT(circuit)
        r = compile_circuit(circuit, absorb_swaps=True)
        assert r.after['cx'] == n*(n - 1) and r.final_layout == list(range(n))[::-1] and r.verification.accepted
        assert compile_circuit(circuit, absorb_swaps=True, coupling_map=coupling_edges('line', n)).verification.accepted
        psi, phi = (np.asarray(simulate(c, 'state_vector').statevector()).reshape([2]*n) for c in (circuit, r.circuit))
        assert abs(abs(np.vdot(psi, phi.transpose(r.final_layout))) - 1) < 1e-9       # qubit q is read on wire final_layout[q]
    circuit = Circuit(3)
    Qgates.ISWAP(circuit, 0, 1)
    Qgates.H(circuit, 0)
    Qgates.SWAP(circuit, 1, 2)
    Qgates.CNOT(circuit, 0, 2)
    r = compile_circuit(circuit, absorb_swaps=True)
    assert r.verification.accepted and r.after['cx'] == 2

def _circuit(n, seed=0, t_gates=2):
    rng, c = np.random.default_rng(seed), Circuit(n)
    for q in range(n):
        Qgates.RY(c, q, float(rng.uniform(-2, 2)))
    for q in range(n - 1):
        Qgates.CNOT(c, q, q + 1)
    for q in range(t_gates):
        Qgates.T(c, q)
        Qgates.H(c, q)
    return c

def test_amplitudes_of_several_bitstrings():
    c, rows = _circuit(4), ['0000', '1011', '0110']
    exact = simulate(c, 'state_vector').statevector()[[0, 11, 6]]
    for method in ('state_vector', 'mps', 'sparse', 'clifford_t', 'tensor_network', 'decision_diagram', 'feynman'):
        s = simulate(c, method)
        assert np.allclose(s.amplitude(rows), exact) and np.isclose(s.amplitude('1011'), exact[1])
        with pytest.raises(ValueError):
            s.amplitude('01')

def test_quasi_probability_simulator():
    c = _circuit(5)
    exact, q = simulate(c, 'state_vector'), simulate(c, 'quasi_probability', samples=60000, seed=0)
    for P in ('ZZIII', 'XIZYI', 'IIIZZ'):
        value = q.expectation(P)
        assert abs(value - exact.expectation(P)) <= 5*q.stderr + 1e-12
    p = q.probability(['00000', '11111'])
    assert np.all(np.abs(p - exact.probability(['00000', '11111'])) <= 5*q.stderr)
    one = Circuit(1)
    Qgates.T(one, 0)
    s = simulate(one, 'quasi_probability')
    assert abs(s.negativity_bound - np.sqrt(2)) < 1e-12 and s.samples_needed(0.1) == int(np.ceil(2*np.log(40)*200))
    noise = NoiseModel().add_all_qubit_error(depolarizing(0.05))
    noisy = simulate(c, 'quasi_probability', noise=noise, samples=60000, seed=0)
    value = noisy.expectation('ZZIII')
    assert abs(value - simulate(c, 'density_matrix', noise=noise).expectation('ZZIII')) <= 5*noisy.stderr + 1e-12
    from Qsun.Qperformance.Qanalysis import simulation_cost
    cost = simulation_cost(c, task='expectation')
    assert abs(cost['methods']['quasi_probability']['negativity_bound'] - q.negativity_bound) < 1e-9
    assert not cost['methods']['neural_network']['applicable']           # never chosen by 'auto'
    big = Circuit(200)                                                  # Clifford: no statistical error
    Qgates.H(big, 0)
    for i in range(199):
        Qgates.CNOT(big, i, i + 1)
    assert abs(simulate(big, 'quasi_probability', samples=100).expectation('X'*200) - 1) < 1e-12

def test_neural_network_simulator():
    c = _circuit(5)
    exact = simulate(c, 'state_vector')
    s = simulate(c, 'neural_network')
    F = abs(np.vdot(exact.statevector(), s.statevector()))**2
    assert F > 0.999 and F >= s.fidelity_bound - 1e-9 and abs(np.linalg.norm(s.statevector()) - 1) < 1e-9
    assert abs(s.expectation([(1.0, 'ZZIII'), (0.5, 'XIYII')]) -
               exact.expectation('ZZIII') - 0.5*exact.expectation('XIYII')) < 0.1
    c = Circuit(30)                                                     # exact gates only: no training
    for q in range(30):
        Qgates.H(c, q)
    for q in range(29):
        Qgates.CPhase(c, q, q + 1, 0.3*q)
        Qgates.RZ(c, q, 0.2)
    s = simulate(c, 'neural_network')
    assert s.fidelity_estimate == 1 and s.b.size == 28
    small = Circuit(3)
    for q in range(3):
        Qgates.H(small, q)
    Qgates.CPhase(small, 0, 2, 1.3)
    Qgates.X(small, 0)
    Qgates.SWAP(small, 1, 2)
    a, b = simulate(small, 'neural_network').statevector(), simulate(small, 'state_vector').statevector()
    assert abs(abs(np.vdot(a, b)) - 1) < 1e-12

def test_random_equivalence_sees_small_differences():
    def pair(angle):
        a, b = _circuit(4), _circuit(4)
        Qgates.RZ(b, 2, angle)
        return a, b
    for angle, equal in ((0, True), (1e-6, False), (1e-4, False)):
        assert circuit_equivalence(*pair(angle), method='random', seed=0).accepted is equal
    phase = lambda w: Qgates.Unitary(w, [0], 1j*np.eye(2))
    assert circuit_equivalence(phase, lambda w: None, qubit_num=2, method='random').accepted

E4 = [(0, 1), (1, 2), (2, 3)]
@pytest.mark.parametrize('options', [
    {}, dict(mixer='multi_angle_x'), dict(mixer='warm_start', relaxed='0101'), dict(mixer='xy_ring', ones=2),
    dict(mixer='xy_complete', ones=2, counterdiabatic=True), dict(mixer='xy_blocks', blocks=[[0, 2], [1, 3]]),
    dict(mixer='grover', feasible=[1, 5, 9]), dict(mixer='independent_set', edges=E4), dict(counterdiabatic=True),
    dict(cvar=0.3), dict(graph='complete', feasible=[3, 5, 6]), dict(graph='hypercube'), dict(graph='cycle')])
def test_exact_qaoa_gradients(options):
    Q = np.random.default_rng(0).normal(size=(4, 4))
    model = (QWOA if 'graph' in options else QAOA)(qubo_diagonal(Q + Q.T), p=2, **options)
    x = np.random.default_rng(1).normal(size=2*(1 + (4 if options.get('mixer') == 'multi_angle_x' else 1) +
                                                bool(options.get('counterdiabatic'))))
    value, gradient = model.value_and_gradient(x)
    assert abs(value - model.objective(x)) < 1e-10                      # the arrays give the same state as the circuit
    assert np.allclose(gradient, finite_difference_gradient(model.objective, x, 1e-5), atol=1e-5)

def test_counterdiabatic_term_without_matrices():
    Q = np.random.default_rng(0).normal(size=(11, 11))
    q = QAOA(qubo_diagonal(Q + Q.T), p=1, counterdiabatic=True)
    psi = np.random.default_rng(0).normal(size=2**11) + 0j
    back = q._evolve_cd(q._evolve_cd(psi, 3.7), -3.7)
    assert np.allclose(back, psi) and abs(np.linalg.norm(q._evolve_cd(psi, 25.0)) - np.linalg.norm(psi)) < 1e-9
    assert q.run().approximation_ratio_ > 0.6
    q = QAOA(qubo_diagonal(Q[:3, :3] + Q[:3, :3].T), p=1, counterdiabatic=True)                 # against the dense matrix
    A = np.array([q._apply_cd(e) for e in np.eye(8, dtype=complex)]).T
    w, V = np.linalg.eigh(A)
    assert np.allclose(A, A.conj().T) and abs(np.abs(w).max() - 1) < 1e-10
    assert np.allclose(q._evolve_cd(psi[:8], 1.3), (V*np.exp(-1.3j*w)) @ V.conj().T @ psi[:8])

def test_adapt_vqe_leaves_a_stationary_point():
    model = fermi_hubbard(2)
    stuck, escaped = (AdaptVQE(model, 'local', n_electrons=2, escape=e).run() for e in (False, True))
    assert stuck.energy_ > -0.5 and abs(escaped.energy_ + 1) < 1e-6

def test_tensor_loading():
    from Qsun.Qencodes import MPS_encode, MPSLoader, encoding_fidelity, function_tensors, mps_overlap, vector_tensors
    f = lambda t: np.exp(-((t - 0.5)/0.15)**2/2)
    values = f(np.arange(256)/256)
    a, b = function_tensors(f, 8), vector_tensors(values)
    assert abs(abs(mps_overlap(a, b)) - 1) < 1e-12 and max(t.shape[0] for t in a) <= 10
    loader = MPSLoader(values, n_layers=2, sweeps=5)
    assert abs(loader.fidelity() - encoding_fidelity(loader.circuit(), values)) < 1e-10
    assert abs(loader.fidelity() - encoding_fidelity(MPS_encode(values, 2, 5), values)) < 1e-3
    large = MPSLoader(f, qubit_num=40, n_layers=4, sweeps=6)
    assert large.fidelity() > 0.9999 and large.circuit().qubit_num == 40
    s = simulate(large.circuit(), 'mps')                                # ratio of two amplitudes far apart
    x, y = '1' + '0'*39, '101' + '0'*37
    assert abs(abs(s.amplitude(y)/s.amplitude(x)) - f(0.625)/f(0.5)) < 0.03
    for bad in (lambda: MPSLoader(f), lambda: MPSLoader([np.ones((1, 2, 3)), np.ones((2, 2, 1))])):
        with pytest.raises(ValueError):
            bad()

def test_heston():
    from Qsun.Qapplication.Qfinance.Qoption_pricing import HestonOption, black_scholes, heston_price, implied_volatility
    from Qsun.Qapplication.Qfinance.Qoption_pricing.Qheston import cir_transition
    assert abs(heston_price(100, 100, 0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711, 1) - 5.785155450) < 1e-6      # published
    assert abs(heston_price(100, 105, 0.03, 0.04, 2, 0.04, 1e-3, 0, 1, 'put') - black_scholes(100, 105, 0.03, 0.2, 1, 'put')) < 1e-4
    v, p = cir_transition([0.04, 0.1], 2, 0.04, 0.3, 0.25, 2)
    e = np.exp(-0.5)
    mean = np.array([0.04, 0.1])*e + 0.04*(1 - e)
    variance = np.array([0.04, 0.1])*0.045*(e - e*e) + 0.04*0.0225*(1 - e)**2
    assert np.allclose((v*p).sum(axis=1), mean) and np.allclose((v**2*p).sum(axis=1) - mean**2, variance)
    model = dict(S0=100, r=0.02, v0=0.04, kappa=2, theta=0.05, xi=0.3, rho=-0.6, T=1)
    option = HestonOption(K=100, price_qubits=6, **model)
    assert abs(option.exact_price() - option.reference_price()) < 0.02 and abs(option.martingale_error) < 1e-2
    assert abs(option.discount*option.probabilities @ option.prices - 100) < 1e-9
    q = option.quantum_price(epsilon=0.002, seed=0)
    assert abs(q['price'] - q['exact_discrete']) <= 1.5*q['error_bound'] + q['cap_error'] and q['error_bound'] < 0.3
    assert abs(implied_volatility(black_scholes(100, 90, 0.02, 0.3, 1), 100, 90, 0.02, 1) - 0.3) < 1e-9
    with pytest.raises(ValueError):
        HestonOption(K=100, **{**model, 'xi': 0})

def test_multi_asset_options():
    from Qsun.Qapplication.Qfinance.Qoption_pricing import BasketOption, MultiAssetOption
    market = dict(S0=[100, 95], K=100, r=0.03, sigma=[0.2, 0.3], T=1, correlation=0.4)
    for kind in ('geometric_basket', 'exchange'):
        for option in ('call', 'put'):
            o = MultiAssetOption(kind=kind, option=option, n_qubits=5, **market)
            assert abs(o.exact_price() - o.closed_form()) < 0.12
    o = MultiAssetOption(kind='basket', weights=[1, 1], n_qubits=5, **{**market, 'K': 195})
    assert abs(o.exact_price() - BasketOption([100, 95], 195, 0.03, [0.2, 0.3], 1, 0.4, n_qubits=6, n_std=5).exact_price()) < 0.2
    best, worst = (MultiAssetOption(kind=k, **{**market, 'S0': [100, 95, 90], 'sigma': [0.2]*3}) for k in ('best_of', 'worst_of'))
    assert np.allclose(best.payoffs >= worst.payoffs, True)
    q = best.quantum_price(epsilon=0.005, seed=0)
    assert abs(q['price'] - q['exact_discrete']) <= 1.5*q['error_bound'] + q['cap_error']
    with pytest.raises(ValueError):
        MultiAssetOption(kind='basket', **{**market, 'correlation': [[1, 2], [2, 1]]})

def test_derivative_portfolio_risk():
    from Qsun.Qapplication.Qfinance.Qrisk import DerivativePortfolioRisk
    risk = DerivativePortfolioRisk([(-10, 'call', 100, 0.5), (-5, 'put', 95, 0.5)], 100, 0.02, 0.25, 10/252, n_qubits=4, degree=60)
    levels = np.unique(risk.losses)
    k = int(np.argmax(np.diff(levels)))                                  # a level far from every scenario
    level = float(levels[k:k + 2].mean())
    phases, scale = risk._tail_polynomial(level)
    value = risk._estimate(phases, scale, 0, False, {})['estimate']
    circuit = np.asarray(risk.circuit(phases).amplitude).reshape(-1, 2)
    assert abs(scale**2*np.sum(np.abs(circuit[:, 1])**2) - value) < 1e-9                 # gates = polynomial
    assert abs(value - risk.probabilities[risk.losses > level].sum()) < 0.05
    q = risk.cvar_quantum(0.9, quantum=False)
    step = np.max(np.diff(np.unique(risk.losses)))
    assert abs(q['var'] - risk.var(0.9)) <= step and abs(q['cvar'] - risk.cvar(0.9)) < 0.1*risk.cvar(0.9)
    with pytest.raises(ValueError):
        DerivativePortfolioRisk([(1, 'call', 100, 0.01)], 100, 0.02, 0.2, 0.04)

def test_market_data_files(tmp_path):
    from Qsun.Qapplication.Qfinance import load_prices, load_transactions, log_returns, split_transactions
    from Qsun.Qapplication.Qfinance.Qestimation import cap_values, quantum_expectation
    path = tmp_path/'p.csv'
    path.write_text('# comment\nDate,A,B\n2020-01-02,2,5\n2020-01-01,1,4\n2020-01-03,,6\n2020-01-04,4,7\n')
    dates, a = load_prices(path, 'A')
    assert list(dates) == ['2020-01-01', '2020-01-02', '2020-01-04'] and np.allclose(log_returns(a), np.log(2))
    assert load_prices(path, ['A', 'B'])[1].shape == (3, 2)
    path.write_text('x,name,y,Class\n' + '\n'.join(f'{i},n,{i % 3},{int(i % 10 == 0)}' for i in range(50)))
    X, y, names = load_transactions(path, max_rows=20)
    assert names == ['x', 'y'] and len(X) == 20 and y.sum() == 5
    arff = tmp_path/'p.arff'                                            # the format of OpenML, with quoted labels
    arff.write_text("% comment\n@relation r\n@attribute 'V 1' numeric\n@ATTRIBUTE Amount real\n@attribute Class {'0','1'}\n\n"
                    "@data\n0.5,10,'0'\n-1e-3,20,'1'\n?,30,'0'\n")
    A, l, columns = load_transactions(arff)
    assert columns == ['V 1', 'Amount'] and np.allclose(A, [[0.5, 10], [-1e-3, 20]]) and list(l) == [0, 1]
    train, test, labels = split_transactions(X, y)
    assert len(train) + len(test) == 20 and labels.sum() == 5
    with pytest.raises(ValueError):
        load_prices(path, 'missing')
    p, v = np.array([0.5, 0.4999, 0.0001]), np.array([0.0, 1.0, 50.0])
    capped, bias = cap_values(p, v, 0.01)
    assert capped.max() == 1 and abs(p @ (v - capped) - bias) < 1e-12
    p = np.full(2**14, 2.0**-14)                                        # 15 qubits: no dense matrix any more
    r = quantum_expectation(p, np.linspace(0, 1, 2**14), method='iae', epsilon=0.01, seed=0)
    assert abs(r['estimate'] - 0.5) < 0.02
