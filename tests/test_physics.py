# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Qsun.Qapplication.Qphysics against analytic solutions, dense matrices and classical solvers
"""
from itertools import product
import numpy as np
import pytest
from Qsun.Qwave import Wavefunction
from Qsun.Qapplication.Qoptimization import ground_state, hamiltonian_matrix, heisenberg, transverse_field_ising
from Qsun.Qapplication.Qphysics import evolve_exact, expm, multi_product_weights, product_formula
from Qsun.Qapplication.Qphysics.Qhigh_energy import NeutrinoSystem, SchwingerModel, Z2GaugeTheory
from Qsun.Qapplication.Qphysics.Qmany_body import (basis_state, correlation_circuit, expectation_values,
    krylov_diagonalization, multi_product_expectation, observables_in_time, otoc, otoc_circuit, sample_krylov, scrambling_map,
    structure_factor, subspace_ground_state, time_correlation, time_evolution, trotter_circuit)
from Qsun.Qapplication.Qphysics.Qopen_systems import LindbladEquation, ThermalPreparation, gibbs_state, reset, trace_distance
from Qsun.Qapplication.Qphysics.Qpde import (LCHS, AdvectionDiffusionEquation, AdvectionEquation, BurgersEquation, HeatEquation,
    LatticeBoltzmann, MaxwellEquation, PoissonEquation, SchrodingerEquation, TransitionHamiltonian, WaveEquation,
    barrier_transmission, lchs_nodes)

def _random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2**n) + 1j*rng.normal(size=2**n)
    return v/np.linalg.norm(v)

def _pauli(word):
    return hamiltonian_matrix([(1.0, word)])

bump = lambda x: np.exp(-((x - 0.4)/0.08)**2)
sine = lambda x: np.sin(2*np.pi*x)

# ---- product formulas and transitions
def test_product_formulas():
    H = TransitionHamiltonian(4).add_shift(1 + 0.3j, range(4))
    psi = _random_state(4)
    exact = expm(-1j*H.matrix()) @ psi
    assert np.allclose(H.evolve(psi, 1.0), exact, atol=1e-12)
    for order in (1, 2, 4):
        errors = []
        for steps in (8, 16):
            circuit = Wavefunction(None, psi.copy())
            H.evolution_circuit(circuit, 1.0, steps, order)
            errors.append(np.linalg.norm(circuit.amplitude - exact))
        assert abs(np.log2(errors[0]/errors[1]) - order) < 0.05
        assert np.isclose(sum(x for k, x in product_formula(3, 5, order) if k == 1), 1.0)
    a, k = multi_product_weights([1, 2, 3]), np.array([1.0, 2.0, 3.0])
    assert np.allclose([a.sum(), a @ k**-2, a @ k**-4], [1, 0, 0])
    for wrong in (lambda: product_formula(2, 0), lambda: product_formula(2, 1, 3), lambda: multi_product_weights([2, 2]),
                  lambda: evolve_exact(lambda v: 1e4*v, np.ones(2), 1.0, 1.0)):
        with pytest.raises(ValueError):
            wrong()

def test_every_transition_rotation():
    psi = _random_state(5)
    for a, b in product(map(''.join, product('01', repeat=3)), repeat=2):
        H = TransitionHamiltonian(5, [(0.8 if a == b else 0.8*np.exp(0.7j), [3, 1, 4], a, b)])
        circuit = Wavefunction(None, psi.copy())
        H.rotate(circuit, 0, 0.9)
        assert np.allclose(circuit.amplitude, expm(-0.9j*H.matrix()) @ psi, atol=1e-12)
        circuit = Wavefunction(None, psi.copy())             # controlled by qubit 0
        H.rotate(circuit, 0, 0.9, controls=[0])
        assert np.allclose(circuit.amplitude[:16], psi[:16]) and not np.allclose(circuit.amplitude, psi)
    for periodic in (True, False):
        S = np.roll(np.eye(8), -1, axis=0) if periodic else np.eye(8, k=1)
        assert np.allclose(TransitionHamiltonian(3).add_shift(2j, range(3), periodic).matrix(), 2j*(S - S.T))
    for term in ((1, [0], '0', '01'), (1, [0, 0], '00', '01'), (1, [9], '0', '1'), (1j, [0], '1', '1')):
        with pytest.raises(ValueError):
            TransitionHamiltonian(2, [term])

# ---- hyperbolic equations
def test_advection_and_wave_converge_to_the_analytic_solutions():
    def errors(solve):
        e = [solve(n) for n in (6, 7, 8)]
        return e[-1], np.log2(e[1]/e[2])
    def advection(n):
        A = AdvectionEquation(n, speed=0.7)
        return np.abs(A.solve(bump, 0.2)['u'] - bump(A.grid() - 0.14)).max()
    def wave(n):
        W = WaveEquation(n)
        return np.abs(W.solve(bump, 0.0, 0.2)['u'] - (bump(W.grid() - 0.2) + bump(W.grid() + 0.2))/2).max()
    def mixed(n):
        W, f = WaveEquation(n, boundary='mixed'), lambda x: np.cos(np.pi*x/2)
        return np.abs(W.solve(f, 0.0, 0.7)['u'] - f(W.grid())*np.cos(0.35*np.pi)).max()
    for solve in (advection, wave, mixed):
        error, order = errors(solve)
        assert error < 5e-3 and abs(order - 2) < 0.7

def test_wave_circuits():
    W = WaveEquation(5, speed=1.5, length=2.0)
    f = lambda x: np.sin(np.pi*x) + 0.4
    exact = W.solve(f, 0.3, 0.3)
    circuit = W.solve(f, 0.3, 0.3, n_steps=40, load=True)
    errors = [np.abs(W.solve(f, 0.3, 0.3, k)['u'] - exact['u']).max() for k in (20, 40)]
    assert 3.6 < errors[0]/errors[1] < 4.4 and np.isclose(np.abs(circuit['u'] - exact['u']).max(), errors[1])
    assert errors[1] < 0.02 and np.isclose(circuit['energy'], exact['energy'])
    assert circuit['qubits'] == 6 and len(circuit['circuit'].visual) > 100
    A = AdvectionEquation((3, 4), speed=(1.0, -0.5))
    u0 = lambda x, y: np.sin(2*np.pi*x)*np.cos(2*np.pi*y) + 1j*np.sin(2*np.pi*y)
    assert np.allclose(A.solve(u0, 0.1, 40)['u'], A.solve(u0, 0.1)['u'], atol=2e-3)
    cost = [WaveEquation(n).step_cost()['cnot'] for n in (5, 10, 20, 40)]     # polynomial, no state vector
    assert all(b < 6*a for a, b in zip(cost, cost[1:]))
    with pytest.raises(ValueError):
        WaveEquation(3, boundary='absorbing')
    with pytest.raises(ValueError):
        WaveEquation(3).solve(0.0, 0.0, 1.0, n_steps=2)

def test_waves_in_two_dimensions_and_maxwell():
    W = WaveEquation((5, 5))
    x, y = W.grid()
    u = np.cos(2*np.pi*x)*np.sin(4*np.pi*y)
    assert np.allclose(W.solve(u + 0.3, 0.5, 0.1)['u'], u*np.cos(2*np.pi*np.sqrt(5)*0.1) + 0.35, atol=1e-2)
    M = MaxwellEquation((4, 4))
    x, y = M.grid()
    Ez = np.exp(-((x - 0.5)**2 + (y - 0.5)**2)/0.02)
    exact, circuit = M.solve(Ez, t=0.2), M.solve(Ez, t=0.2, n_steps=30)
    assert np.isclose(exact['energy'], np.sum(Ez**2)/2/256) and np.isclose(circuit['energy'], exact['energy'])
    assert np.allclose(circuit['Ez'], exact['Ez'], atol=5e-3)
    assert np.abs(M.divergence(exact['Hx'], exact['Hy'])).max() < 1e-12
    dt, N = 1e-5, 16                                         # the equations themselves, by finite differences in time
    now, r = M.solve(Ez, t=0.1), M.solve(Ez, t=0.1 + dt)
    back = lambda f, k: (f - np.roll(f, 1, axis=k))*N
    ahead = lambda f, k: (np.roll(f, -1, axis=k) - f)*N
    assert np.allclose((r['Ez'] - now['Ez'])/dt, back(now['Hy'], 0) - back(now['Hx'], 1), atol=1e-2)
    assert np.allclose((r['Hx'] - now['Hx'])/dt, -ahead(now['Ez'], 1), atol=1e-2)
    assert np.allclose((r['Hy'] - now['Hy'])/dt, ahead(now['Ez'], 0), atol=1e-2)
    with pytest.raises(ValueError):
        MaxwellEquation(4)

def test_schrodinger_equation():
    S = SchrodingerEquation(lambda x: x**2/2, 7, 20.0)       # coherent state of the harmonic oscillator
    psi = S.wave_packet(1.5, 0.0, np.sqrt(0.5))
    out = S.solve(psi, 2.0, 100, load=True)
    p = np.abs(out['psi'])**2
    assert abs(p @ S.x[0] - 1.5*np.cos(2.0)) < 1e-3 and np.isclose(p.sum(), 1)
    assert abs(S.energy(psi) - 1.625) < 1e-9 and abs(S.energy(out['psi']) - 1.625) < 1e-3
    free = SchrodingerEquation(0.0, (5, 5), 12.0)            # exact kinetic gates: compare with the FFT
    psi = free.wave_packet((1.0, -1.0), (2.0, 0.0), 1.0)
    fft = np.fft.ifftn(np.exp(-0.7j*free.kinetic)*np.fft.fftn(psi))
    assert np.allclose(free.solve(psi, 0.7, 3)['psi'], fft, atol=1e-12)

def test_tunnelling():
    S = SchrodingerEquation(lambda x: 1.5*(np.abs(x + 0.05) < 0.5), 11, 200.0)
    width = np.sum(S.potential > 0)*S.dx[0]
    psi = S.wave_packet(-40.0, 1.5, 7.0)
    out = S.solve(psi, 50.0, 500)
    k = 2*np.pi*np.fft.fftfreq(2048, d=S.dx[0])
    weights = np.abs(np.fft.fft(psi))**2/2048
    expected = weights @ barrier_transmission(np.maximum(k**2/2, 1e-12), 1.5, width)
    assert abs(S.probability(out['psi'], lambda x: x > 1) - expected) < 0.01
    assert np.isclose(barrier_transmission(1.0, 1.0, 1.0), 1/(1 + 0.5)) and np.isclose(barrier_transmission(2.0, 0.0, 1.0), 1.0)

# ---- dissipative equations
def test_lchs():
    rng = np.random.default_rng(1)
    A, u = rng.normal(size=(6, 6)) + 1j*rng.normal(size=(6, 6)), rng.normal(size=6)
    exact = expm(A/2) @ u
    for epsilon in (1e-2, 1e-4):                             # A has growing solutions: shift
        r = LCHS.from_generator(A, epsilon=epsilon).solve(u, 0.5)
        assert np.linalg.norm(r['u'] - exact) < 10*epsilon*np.linalg.norm(exact)
    k0, h, c = lchs_nodes(5.0, 1e-3)
    x = np.linspace(0, 5, 77)
    assert np.max(np.abs(np.exp(-1j*np.outer(x, k0 + h*np.arange(len(c)))) @ c - np.exp(-x))) < 2e-3
    assert np.log2(len(c)) % 1 == 0
    for wrong in (lambda: LCHS(A), lambda: LCHS(-np.eye(2), shift=0.0), lambda: lchs_nodes(1.0, 2.0),
                  lambda: LCHS(np.eye(4)).solve(np.ones(4), 1.0, n_steps=3), lambda: LCHS(np.eye(4)).solve(np.ones(3), 1.0),
                  lambda: LCHS(np.eye(4)).solve(np.zeros(4), 1.0)):
        with pytest.raises(ValueError):
            wrong()

def test_heat_equation():
    f = lambda x: 1 + np.sin(2*np.pi*x) + 0.3*np.cos(6*np.pi*x)
    h = HeatEquation(4, 0.02)
    classical = expm(-h.L.matrix().real*0.5) @ f(h.grid())
    assert np.allclose(h.classical(f, 0.5), classical, atol=1e-12)
    exact = h.solve(f, 0.5)
    assert np.abs(exact['u'] - classical).max() < 2e-3
    errors = []
    for steps in (10, 20):
        r = h.solve(f, 0.5, steps, load=True)
        errors.append(np.abs(r['u'] - exact['u']).max())
    assert 3 < errors[0]/errors[1] < 5
    p = np.sum(np.abs(r['circuit'].amplitude[:16])**2)       # probability of |0> in the LCHS register
    assert np.isclose(p, r['success_probability']) and abs(p - exact['success_probability']) < 5e-3
    assert r['qubits'] == r['circuit'].qubit_num == 4 + int(np.log2(r['nodes']))

def test_advection_diffusion_reaction():
    f = lambda x, y: 1 + np.sin(2*np.pi*x)*np.cos(2*np.pi*y)
    e = AdvectionDiffusionEquation((3, 3), 0.02, (0.5, -0.3), 0.2)
    exact = e.classical(f, 0.5)
    assert np.allclose(exact.ravel(), expm(-(e.L.matrix() + 1j*e.H.matrix())*0.5) @ e._field(f).ravel(), atol=1e-12)
    assert np.allclose(e.solve(f, 0.5)['u'], exact, atol=2e-3) and np.allclose(e.solve(f, 0.5, 15)['u'], exact, atol=3e-3)
    growth = AdvectionDiffusionEquation(4, 0.02, 0.3, reaction=-1.0)
    assert np.isclose(growth.lchs.shift, 1.0)
    assert np.allclose(growth.solve(sine, 0.5, 30)['u'], growth.classical(sine, 0.5), atol=5e-3)

def test_poisson_equation():
    P = PoissonEquation(6)
    r = P.solve(lambda x: sine(x) + np.cos(6*np.pi*x))
    assert np.allclose(r['u'], sine(P.grid())/(4*np.pi**2) + np.cos(6*np.pi*P.grid())/(36*np.pi**2), atol=1e-4)
    P = PoissonEquation(5, scheme='spectral')
    assert np.allclose(P.solve(sine)['u'], sine(P.grid())/(4*np.pi**2), atol=1e-14)
    P = PoissonEquation((3, 4), (1.0, 2.0), 'dirichlet')
    f = lambda x, y: x*(1 - x)*np.exp(y)
    r, inner = P.solve(f), f(*P.grid())[1:, 1:].ravel()
    assert np.allclose(r['u'][1:, 1:].ravel(), np.linalg.solve(P.matrix(), inner), atol=1e-12)
    assert np.allclose(r['u'], P.classical(f), atol=1e-12) and np.allclose(r['u'][0], 0) and np.allclose(r['u'][:, 0], 0)
    P = PoissonEquation(2, boundary='dirichlet')
    q = P.solve(lambda x: 1 + x, method='qsvt')
    assert np.allclose(q['u'], P.classical(lambda x: 1 + x), atol=2e-3)
    for wrong in (lambda: PoissonEquation(3).solve(1.0), lambda: PoissonEquation(3).solve(sine, 'qsvt'),
                  lambda: PoissonEquation(3, boundary='open')):
        with pytest.raises(ValueError):
            wrong()

def test_burgers_equation():
    B = BurgersEquation(4, 0.05)
    f = lambda x: 0.3*sine(x)
    exact = B.classical(f, 0.5)
    fine = BurgersEquation(4, 0.05).classical(f, 0.5, tol=1e-9)
    assert np.allclose(exact, fine, atol=1e-5)
    errors = [np.linalg.norm(B.solve(f, 0.5, order=k, quantum=False)['u'] - fine) for k in (1, 2, 3)]
    assert errors[0] > 3*errors[1] > 9*errors[2]            # Carleman truncation
    B = BurgersEquation(2, 0.05)
    A, u = B.carleman_matrix(2), np.array([0.1, 0.3, -0.2, 0.4])
    y = np.concatenate([u, np.kron(u, u)])                   # d(u x u)/dt without the cubic terms
    linear = B.F1 @ u
    assert np.allclose(A @ y, np.concatenate([linear + B.D @ u**2, np.kron(linear, u) + np.kron(u, linear)]))
    quantum, classical = (B.solve(f, 0.5, order=3, quantum=q) for q in (True, False))
    assert np.allclose(quantum['u'], classical['u'], atol=1e-3) and 0 < quantum['success_probability'] < 1
    B = BurgersEquation(5, 0.05, boundary='periodic')
    assert np.allclose(B.solve(sine, 0.3, 'cole_hopf')['u'], B.classical(sine, 0.3), atol=6e-3)
    assert BurgersEquation(4, 0.05).nonlinearity(f) > 1 and np.isinf(B.nonlinearity(f))
    with pytest.raises(ValueError):
        B.solve(lambda x: 1 + sine(x), 0.3, 'cole_hopf')

def test_lattice_boltzmann():
    B = LatticeBoltzmann((4, 4), (0.1, -0.2))
    start = np.zeros((16, 16))
    start[8, 8] = 1
    r = B.solve(start, 6)
    assert np.allclose(r['u'], B.classical(start, 6), atol=1e-13) and np.isclose(r['u'].sum(), 1)
    assert np.isclose(r['success_probability'], np.sum(r['u']**2))
    i = np.arange(16) - 8
    mean = np.array([i @ r['u'].sum(axis=1), i @ r['u'].sum(axis=0)])
    covariance = np.einsum('ij,i,j->', r['u'], i - mean[0], i - mean[1])
    variance = i**2 @ r['u'].sum(axis=1) - mean[0]**2
    D = B.diffusivity()
    assert np.allclose(mean, [0.6, -1.2]) and np.isclose(variance, 12*D[0, 0]) and np.isclose(covariance, 12*D[0, 1])
    with pytest.raises(ValueError):
        LatticeBoltzmann(4, 0.5)

# ---- many-body physics
H5 = transverse_field_ising(5, 1.0, 0.9) + [(0.3, 'ZIIII'), (0.2, 'IIIII'), (0.4, 'IIYYI')]

def test_time_evolution():
    psi, U = _random_state(5), expm(-1.3j*hamiltonian_matrix(H5))
    assert np.allclose(time_evolution(H5, psi, 1.3), U @ psi, atol=1e-12)
    circuit = Wavefunction(None, psi.copy())
    trotter_circuit(circuit, H5, 1.3, 7, 4)                  # also the global phase of the identity term
    assert np.allclose(circuit.amplitude, time_evolution(H5, psi, 1.3, 7, 4), atol=1e-12)
    controlled = Wavefunction(None, np.kron([1, 1], psi).astype(complex)/np.sqrt(2))
    trotter_circuit(controlled, H5, 1.3, 7, 4, offset=1, control=0)
    assert np.allclose(controlled.amplitude*np.sqrt(2), np.concatenate([psi, circuit.amplitude]), atol=1e-12)
    words = ['ZIIII', 'IIXII']
    exact = expectation_values(U @ psi, words)
    r = multi_product_expectation(H5, psi, words, 1.3, (4, 6, 8))
    assert np.abs(r['values'] - exact).max() < np.abs(r['single'][-1] - exact).max()/20
    assert np.allclose(observables_in_time(H5, psi, [0, 0.5, 1.3], words)[-1], exact, atol=1e-12)
    for wrong in (lambda: time_evolution(H5, np.ones(4), 1), lambda: time_evolution([(1j, 'X')], np.ones(2), 1),
                  lambda: observables_in_time(H5, psi, [1, 0], words)):
        with pytest.raises(ValueError):
            wrong()

def test_otoc():
    psi, U = _random_state(5), expm(-1.3j*hamiltonian_matrix(H5))
    A = U.conj().T @ _pauli('IIIYI') @ U @ _pauli('ZIIII')
    for order in (1, 2):
        exact = np.linalg.matrix_power(A, 2*order)
        assert np.isclose(otoc(H5, 'IIIYI', 'ZIIII', 1.3, psi, order), np.vdot(psi, exact @ psi), atol=1e-10)
        circuit, value = otoc_circuit(H5, 'IIIYI', 'ZIIII', 1.3, psi, order, 40)
        assert circuit.qubit_num == 6 and abs(value - np.vdot(psi, exact @ psi)) < 2e-3
        assert abs(otoc(H5, 'IIIYI', 'ZIIII', 1.3, order=order, samples=50) - np.trace(exact)/32) < 0.03
    s = scrambling_map(transverse_field_ising(7), np.linspace(0, 3, 13))
    assert np.allclose(s['otoc'][0], [-1, 1, 1, 1, 1, 1, 1]) and np.all(np.diff(s['front'][1:6]) > 0)
    assert 1.2 < s['velocity'] < 2.6                         # free fermions: maximal group velocity 2
    assert np.isclose(s['otoc'][5, 2], otoc(transverse_field_ising(7), 'IIZIIII', 'XIIIIII', 1.25, samples=2).real)

def test_spectroscopy():
    psi, U = _random_state(5), expm(-1.3j*hamiltonian_matrix(H5))
    exact = np.vdot(psi, U.conj().T @ _pauli('IYIII') @ U @ _pauli('IIZXI') @ psi)
    assert np.isclose(time_correlation(H5, psi, 'IYIII', 'IIZXI', 1.3), exact)
    assert abs(correlation_circuit(H5, psi, 'IYIII', 'IIZXI', 1.3, 40)[1] - exact) < 1e-3
    n, w = 6, np.linspace(-1, 10, 221)                       # one magnon of a ferromagnet: 4 J (1 - cos q)
    q = 2*np.pi*np.arange(4)/n
    S = structure_factor(heisenberg(n, -1.0, True), basis_state('0'*n), q, w, 'X', 0.15)
    assert np.allclose(w[S.argmax(axis=1)], 4*(1 - np.cos(q)), atol=0.03) and np.allclose(S.sum(axis=1)*(w[1] - w[0]), 1, atol=1e-3)

def test_krylov_methods():
    H = heisenberg(8)
    E, start = ground_state(H)[0], basis_state('01'*4)
    r = krylov_diagonalization(H, start, 10)
    assert np.all(np.diff(r['energies']) < 1e-9) and 0 <= r['energy'] - E < 2e-3
    assert abs(krylov_diagonalization(H, start, 10, n_steps=4)['energy'] - E) < 0.05
    noisy = krylov_diagonalization(H, start, 10, shots=10**6, seed=1)
    assert noisy['rank'] < 10 and abs(noisy['energy'] - E) < 0.7
    s = sample_krylov(H, start, 6, 300, seed=0)
    assert np.all(np.diff(s['energies']) < 1e-9) and 0 <= s['energy'] - E < 0.1 and s['dimension'] <= 70
    assert np.isclose(subspace_ground_state(H, range(256))['energy'], E)
    H = H5 + [(0.2, 'XYZXY')]
    keep = [3, 8, 9, 21, 30]
    assert np.isclose(subspace_ground_state(H, [format(k, '05b') for k in keep])['energy'],
                      np.linalg.eigvalsh(hamiltonian_matrix(H)[np.ix_(keep, keep)])[0])
    constant = krylov_diagonalization([(1.5, 'II')], basis_state('00'), 3)        # this looped forever
    assert np.isclose(constant['energy'], 1.5) and constant['rank'] == 1
    shifted = krylov_diagonalization(heisenberg(4) + [(1e4, 'IIII')], basis_state('0101'), 4)['energy']
    assert np.isclose(shifted - 1e4, krylov_diagonalization(heisenberg(4), basis_state('0101'), 4)['energy'], atol=1e-6)
    big = [(1.0, 'Z'*50), (0.5, 'X' + 'I'*49)]               # no state vector
    assert np.isclose(subspace_ground_state(big, ['0'*50, '1' + '0'*49])['energy'], -np.sqrt(1.25))
    with pytest.raises(ValueError):
        subspace_ground_state(big, [])

# ---- open systems
def test_lindblad_equation():
    lower = np.array([[0, 1], [0, 0]])
    L = LindbladEquation(transverse_field_ising(3), [(0.6*lower, [q]) for q in range(3)] + [(0.4*np.kron(lower, lower.T), [2, 0])])
    psi = basis_state('110')
    G = np.array([L.apply(e.reshape(8, 8)).ravel() for e in np.eye(64)]).T
    exact = (expm(G) @ np.outer(psi, psi.conj()).ravel()).reshape(8, 8)
    assert np.allclose(L.evolve(psi, 1.0), exact, atol=1e-11)
    errors = [np.abs(L.simulate(psi, 1.0, k) - exact).max() for k in (10, 20)]
    assert 1.8 < errors[0]/errors[1] < 2.2
    assert np.abs(L.simulate(psi, 1.0, 10, trajectories=200, trotter=2, seed=1) - L.simulate(psi, 1.0, 10)).max() < 0.1
    steady = L.steady_state()
    assert np.abs(L.apply(steady)).max() < 1e-12 and np.isclose(np.trace(steady), 1) and np.linalg.eigvalsh(steady)[0] > -1e-12
    decay = LindbladEquation([(0.7, 'Z')], [(np.sqrt(0.5)*lower, [0])]).evolve(np.array([1, 1])/np.sqrt(2), 2.0)
    assert np.isclose(decay[1, 1], np.exp(-1.0)/2) and np.isclose(decay[0, 1], np.exp(-0.5 - 2.8j)/2)
    with pytest.raises(ValueError):
        LindbladEquation([(1.0, 'ZZ')], [(lower, [0, 1])])

def test_reset():
    rng, bits = np.random.default_rng(0), []
    for _ in range(300):
        circuit = Wavefunction(None, np.array([0.6, 0, 0, 0.8j], dtype=complex))
        bits.append(reset(circuit, 0, rng))
        assert np.isclose(abs(circuit.amplitude[bits[-1]]), 1)
    assert abs(np.mean(bits) - 0.64) < 0.09

def test_thermal_states():
    H = transverse_field_ising(3, 1.0, 0.8)
    M = hamiltonian_matrix(H)
    assert np.allclose(gibbs_state(H, 1.0), expm(-M)/np.trace(expm(-M)))
    for beta in (1.0, np.inf):
        distances = [ThermalPreparation(H, beta, 0.5, sigma).fixed_point()['distance'] for sigma in (1.0, 2.0, 4.0)]
        assert distances[0] > 2*distances[1] > 4*distances[2] and distances[2] < 2e-3
    T = ThermalPreparation(H, np.inf, 1.0, 1.0)
    channel = T.channel().reshape(8, 8, 8, 8)
    assert np.allclose(np.einsum('aacd->cd', channel), np.eye(8), atol=1e-12)      # trace preserving
    r = T.run(np.eye(8), 150)
    assert r['distances'][-1] < 0.2 < r['distances'][0]
    U = Wavefunction(None, np.kron(basis_state('010'), [1, 0]).astype(complex))       # the circuit = the matrices of the channel
    fine = ThermalPreparation(H, np.inf, 1.0, 1.0, dt=0.05)
    fine.cycle_circuit(U, 'IXI', 1.7)
    a, Z = np.kron(M, np.eye(2)), np.kron(np.eye(8), np.diag([1, -1]))
    V = np.eye(16)
    for f in fine.envelope:
        V = expm(-1j*fine.dt*(a - 0.85*Z + f*_pauli('IXIX'))) @ V
    assert np.allclose(U.amplitude, V @ np.kron(basis_state('010'), [1, 0]), atol=5e-3)
    one = ThermalPreparation([(-1.0, 'Z'), (-0.5, 'X')], np.inf, 1.0, 1.5)
    runs = np.mean([one.trajectory(basis_state('1'), 40, seed=s)['energies'][-10:].mean() for s in range(4)])
    assert abs(runs + np.sqrt(1.25)) < 0.25
    with pytest.raises(ValueError):
        ThermalPreparation(H, -1.0)
    assert np.isclose(trace_distance(np.diag([1, 0]), np.diag([0, 1])), 1)

# ---- gauge theories, neutrinos
def test_schwinger_model_against_explicit_gauge_fields():
    N, m, w, J, l0, charges = 4, 0.4, 0.9, 0.7, 0.2, {0: 1, 3: -1}
    states = {}                                              # (occupations, fields) allowed by the Gauss law with integer links
    for occupation in product((0, 1), repeat=N):
        field, L = 0, []
        for n in range(N):
            field += occupation[n] - n % 2 + charges.get(n, 0)
            L.append(field)
        states[occupation, tuple(L[:-1])] = len(states)
    H = np.zeros((len(states),)*2)
    for (occupation, L), i in states.items():
        H[i, i] = J*sum((x + l0)**2 for x in L) + m*sum((-1)**n*(occupation[n] - 0.5) for n in range(N))
        for n in range(N - 1):                               # hopping of a fermion raises or lowers the link
            if occupation[n] == 0 and occupation[n + 1] == 1:
                new, links = list(occupation), list(L)
                new[n], new[n + 1], links[n] = 1, 0, L[n] + 1
                j = states[tuple(new), tuple(links)]
                H[i, j] = H[j, i] = w
    model = SchwingerModel(N, m, w, J, l0, charges)
    assert np.allclose(np.linalg.eigvalsh(H), np.linalg.eigvalsh(hamiltonian_matrix(model.hamiltonian())), atol=1e-12)

def test_schwinger_physics():
    S = SchwingerModel(8, 0.5, 1.0, 0.7)
    assert S.particle_density(basis_state(S.vacuum())) == 0 and np.allclose(S.electric_field(basis_state(S.vacuum())), 0)
    pair = basis_state(S.pair(2, 5))
    assert np.allclose(S.charge(pair), [0, 0, 1, 0, 0, -1, 0, 0]) and np.allclose(S.electric_field(pair), [0, 0, 1, 1, 1, 0, 0])
    r = S.evolve(S.vacuum(), [0, 0.5, 1.0], steps_per_unit=20)
    assert r['density'][1] > 0.1 and np.allclose(r['charge'].sum(axis=1), 0, atol=1e-12)       # pair creation
    assert np.allclose(r['density'], S.evolve(S.vacuum(), [0, 0.5, 1.0])['density'], atol=2e-3)
    heavy = SchwingerModel(10, 20.0, 0.05, 1.0).static_potential([1, 3, 5])                   # no pairs: linear potential J d
    assert np.allclose(heavy['energy'], [1, 3, 5], atol=0.02) and np.allclose(heavy['field'], 1, atol=0.01)
    light = SchwingerModel(12, 0.5, 0.3, 1.0).static_potential([1, 3, 5, 7, 9])               # string breaking
    assert light['field'][0] > 0.9 and light['field'][-1] < 0.3 and np.ptp(light['energy'][-3:]) < 0.1
    for wrong in (lambda: SchwingerModel(5), lambda: S.pair(1, 3), lambda: S.static_potential([2])):
        with pytest.raises(ValueError):
            wrong()

def test_z2_gauge_theory():
    Z = Z2GaugeTheory(5, 1.0, 0.6, 0.3)
    H = hamiltonian_matrix(Z.hamiltonian())
    for word in Z.gauss_operators():
        G = _pauli(word)
        assert np.allclose(H @ G, G @ H)
    psi = Z.state([1, 3])
    r = Z.observables(psi)
    assert np.allclose(r['density'], [0, 1, 0, 1, 0]) and np.allclose(r['string'], [0, 1, 1, 0]) and np.isclose(Z.distance(psi), 2)
    assert np.isclose(np.vdot(psi, H @ psi).real, 0.6 - 0.6*(2 - 2))       # two masses, two flipped and two unflipped links
    r = Z.observables(time_evolution(Z.hamiltonian(), psi, 2.0))
    assert np.allclose(r['gauss'], 1) and np.isclose(r['density'].sum(), 2)
    far = [Z2GaugeTheory(6, 1.0, h) for h in (0.0, 3.0)]     # confinement keeps the particles together
    d = [z.distance(time_evolution(z.hamiltonian(), z.state([2, 3]), 1.5)) for z in far]
    assert d[0] > d[1] + 0.5
    with pytest.raises(ValueError):
        Z.state([1])

def test_neutrinos():
    t = np.linspace(0, 5, 6)
    one = NeutrinoSystem([1.3], mixing_angle=0.3).evolve('e', t)
    assert np.allclose(one['electron'][:, 0], 1 - np.sin(0.6)**2*np.sin(0.65*t)**2) and np.allclose(one['entropy'], 0)
    two = NeutrinoSystem([0.0, 0.0], mu=2.0).evolve('ex', t)                  # exchange: P = cos^2(mu t/2) for N = 2
    assert np.allclose(two['electron'][:, 0], np.cos(t)**2) and np.isclose(two['electron'].sum(axis=1), 1).all()
    many = NeutrinoSystem([1.0, 0.8, 1.2, 0.5], 3.0, directions=[0, 0.5, 1.5, 3.0])
    a, b = many.evolve('eexx', [0, 1.0]), many.evolve('eexx', [0, 1.0], steps_per_unit=40)
    assert np.allclose(a['electron'], b['electron'], atol=2e-3) and a['entropy'][1].max() > 0.3
    with pytest.raises(ValueError):
        NeutrinoSystem([1.0]).evolve('m', [0])
