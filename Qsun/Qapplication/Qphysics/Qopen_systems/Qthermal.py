# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Thermal and ground states by a weak contact with one bath qubit that is reset
    one cycle: choose a system operator A (one-qubit Pauli) and a bath frequency w in [0, w_max] at random,
        prepare the bath qubit in exp(beta w Z/2)/trace (or |0> for the ground state), evolve for a time 2T with
        H - w Z_bath/2 + alpha f(t) A x X_bath,   f(t) = (2 pi sigma^2)^{-1/4} exp(-t^2/(4 sigma^2)),   |t| <= T
        and reset the bath qubit
    the system exchanges the energy w (up to 1/sigma) with the bath: transitions down are more likely than up by exp(beta w),
    so the fixed point is close to exp(-beta H)/Z; the distance falls with a longer (sigma) and weaker (alpha) contact.
    Only forward time evolution and one extra qubit; no variational parameter; the state is reached from any initial state
    The number of cycles depends on the mixing time, which can be exponential for hard (e.g. glassy) systems

References: Z. Ding, Y. Zhan, J. Preskill, L. Lin, Nat. Phys. (2026), arXiv:2508.05703 (this protocol and its proof);
            J. Lloyd et al., arXiv:2404.12175 (2024) (quasiparticle cooling);
            R. C. Farrell et al., arXiv:2605.26245 (2026) (thermal states of frustrated magnets on 139 qubits)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import RZ, X
from Qsun.Qapplication.Qoptimization.Qhamiltonian import hamiltonian_matrix
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import _real_terms, pauli_evolution, trotter_circuit
from Qsun.Qapplication.Qphysics.Qopen_systems.Qlindblad import as_density_matrix, reset

def gibbs_state(hamiltonian, beta):
    """exact exp(-beta H)/Z; beta = inf: uniform mixture of the ground states"""
    w, V = np.linalg.eigh(hamiltonian_matrix(hamiltonian))
    if np.isinf(beta):
        p = (w - w[0] < 1e-9*max(1.0, abs(w[0]))).astype(float)
    else:
        p = np.exp(-beta*(w - w[0]))
    return (V*(p/p.sum())) @ V.conj().T

def trace_distance(rho, sigma):
    return float(np.abs(np.linalg.eigvalsh(np.asarray(rho) - np.asarray(sigma))).sum()/2)

class ThermalPreparation:
    def __init__(self, hamiltonian, beta=np.inf, coupling=0.5, sigma=2.0, couplings='XYZ', max_frequency=None, dt=0.2):
        """beta: inverse temperature (inf: ground state); coupling: alpha; sigma: duration of the contact
        couplings: letters of the one-qubit operators A; max_frequency: w_max, default the largest energy that one
        operator A can exchange, 2 sum |c_k| over the terms that do not commute with A; dt: Trotter step"""
        self.hamiltonian, self.n = _real_terms(hamiltonian), len(hamiltonian[0][1])
        if beta < 0 or coupling <= 0 or sigma <= 0 or dt <= 0:
            raise ValueError("beta >= 0; coupling, sigma and dt must be positive")
        self.beta, self.coupling, self.sigma = float(beta), float(coupling), float(sigma)
        self.operators = ['I'*q + c + 'I'*(self.n - 1 - q) for q in range(self.n) for c in couplings]
        exchange = [2*sum(abs(c) for c, p in self.hamiltonian if p[q] not in ('I', letter))
                    for q in range(self.n) for letter in couplings]
        self.max_frequency = float(max(exchange) if max_frequency is None else max_frequency)
        self.steps = int(np.ceil(8*self.sigma/dt))           # |t| <= 4 sigma
        self.dt = 8*self.sigma/self.steps
        t = -4*self.sigma + self.dt*(np.arange(self.steps) + 0.5)
        self.envelope = self.coupling*(2*np.pi*self.sigma**2)**-0.25*np.exp(-t**2/(4*self.sigma**2))
        self._channel = None

    def excited_probability(self, w):
        """probability of |1> for the bath qubit"""
        return 0.0 if np.isinf(self.beta) and w > 0 else 1/(1 + np.exp(min(self.beta*w if w > 0 else 0.0, 700)))

    # ---- circuit
    def cycle_circuit(self, circuit, operator, w):
        """one contact on n + 1 qubits, the bath qubit is the last one (symmetric product formula)"""
        half, word = self.dt/2, operator + 'X'
        for f in self.envelope:
            trotter_circuit(circuit, self.hamiltonian, half, 1)
            RZ(circuit, self.n, -w*half)
            pauli_evolution(circuit, word, f*self.dt)
            RZ(circuit, self.n, -w*half)
            trotter_circuit(circuit, self.hamiltonian, half, 1)
        return circuit

    def trajectory(self, psi, cycles, seed=None):
        """dict: energies after every cycle, state (vector); one random run of the circuit"""
        from Qsun.Qapplication.Qoptimization.Qansatz import PauliOperator
        rng, H = np.random.default_rng(seed), PauliOperator(self.hamiltonian)
        psi = np.asarray(psi, dtype=complex)
        circuit = Wavefunction(None, np.kron(psi/np.linalg.norm(psi), [1.0, 0.0]).astype(complex))
        energies, v = [], psi/np.linalg.norm(psi)
        for _ in range(cycles):
            w = self.max_frequency*rng.random()
            if rng.random() < self.excited_probability(w):
                X(circuit, self.n)
            self.cycle_circuit(circuit, self.operators[rng.integers(len(self.operators))], w)
            reset(circuit, self.n, rng)
            circuit.visual.clear()                           # only the last cycle would be useful in the log
            v = np.array(circuit.amplitude)[::2]
            energies.append(float(np.vdot(v, H.apply(v)).real))
        return {'energies': np.array(energies), 'state': v}

    # ---- average over the random choices (small systems)
    def channel(self, n_frequencies=None):
        """4^n x 4^n matrix of the average cycle (row-major vec(rho)), exact time evolution between the kicks; n <= 4
        n_frequencies: points for the average over w (default: the lines of width 1/sigma are resolved)"""
        if n_frequencies is None:
            n_frequencies = max(12, int(np.ceil(2*self.max_frequency*self.sigma)))
        if self.n > 4:
            raise ValueError("the matrix of the channel needs at most 4 qubits: use trajectory")
        if self._channel is not None and self._channel[0] == n_frequencies:
            return self._channel[1]
        d = 2**self.n
        E, V = np.linalg.eigh(hamiltonian_matrix(self.hamiltonian))
        x, weight = np.polynomial.legendre.leggauss(n_frequencies)
        total = np.zeros((d*d, d*d), dtype=complex)
        plus = np.array([[1, 1], [1, -1]])/np.sqrt(2)
        for word in self.operators:
            a, W = np.linalg.eigh(V.conj().T @ hamiltonian_matrix([(1.0, word)]) @ V)
            Q = np.kron(W, plus)                             # eigenvectors of A x X
            values = np.kron(a, [1, -1])
            for y, g in zip(x, weight/2):
                w = self.max_frequency*(y + 1)/2
                half = np.exp(-0.5j*self.dt*(np.kron(E, [1, 1]) + np.kron(np.ones(d), [-w/2, w/2])))
                U = np.eye(2*d, dtype=complex)
                for f in self.envelope:
                    U = half[:, None]*U
                    U = Q @ (np.exp(-1j*f*self.dt*values)[:, None]*(Q.conj().T @ U))
                    U = half[:, None]*U
                U = U.reshape(d, 2, d, 2)
                p = self.excited_probability(w)
                for start, q in ((0, 1 - p), (1, p)):
                    for end in (0, 1):
                        K = V @ U[:, end, :, start] @ V.conj().T
                        total += g*q/len(self.operators)*np.kron(K, K.conj())
        self._channel = (n_frequencies, total)
        return total

    def run(self, state, cycles, n_frequencies=None):
        """dict: energies, distances (trace distance to the exact Gibbs state) after 0, 1, ..., cycles, rho"""
        rho, M, target = as_density_matrix(state), self.channel(n_frequencies), gibbs_state(self.hamiltonian, self.beta)
        H, d = hamiltonian_matrix(self.hamiltonian), 2**self.n
        energies, distances = [], []
        for k in range(cycles + 1):
            if k:
                rho = (M @ rho.ravel()).reshape(d, d)
            energies.append(float(np.trace(rho @ H).real))
            distances.append(trace_distance(rho, target))
        return {'energies': np.array(energies), 'distances': np.array(distances), 'rho': rho}

    def fixed_point(self, n_frequencies=None):
        """dict: rho, distance to the exact Gibbs state, gap (1 - second largest |eigenvalue|: about 1/gap cycles are needed)"""
        w, V = np.linalg.eig(self.channel(n_frequencies))
        order = np.argsort(-np.abs(w))
        rho = V[:, order[0]].reshape(2**self.n, 2**self.n)
        rho = rho/np.trace(rho)
        rho = (rho + rho.conj().T)/2
        return {'rho': rho, 'distance': trace_distance(rho, gibbs_state(self.hamiltonian, self.beta)),
                'gap': float(1 - abs(w[order[1]]))}
