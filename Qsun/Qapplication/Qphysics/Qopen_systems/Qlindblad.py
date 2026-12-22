# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Open quantum systems: Lindblad equation
    drho/dt = -i [H, rho] + sum_k (L_k rho L_k^dag - {L_k^dag L_k, rho}/2)
    evolve      : solution of the equation (no time discretization)
    simulate    : quantum algorithm with one ancilla that is reset: in every step of length dt, exp(-i H dt), then for every k
                  exp(-i sqrt(dt) (L_k x |1><0| + h.c.)) with the ancilla in |0>, and the ancilla is discarded; error O(dt)
                  density matrix (average over the measurement results), or random trajectories of a circuit
    steady_state: rho with drho/dt = 0
    jumps: (matrix, qubits) on a few qubits, or a full 2^n x 2^n matrix

References: R. Cleve, C. Wang, arXiv:1612.09512 (2016) (simulation of Lindblad evolution);
            Z. Ding, C.-F. Chen, L. Lin, Phys. Rev. Research 6, 033147 (2024) (single ancilla)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import Unitary
from Qsun.Qapplication.Qoptimization.Qhamiltonian import hamiltonian_matrix
from Qsun.Qapplication.Qphysics.Qproduct_formulas import evolve_exact, expm
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import trotter_circuit

def embed(matrix, qubits, n):
    """2^n x 2^n matrix of an operator on some qubits (qubits[0] = most significant bit of the operator)"""
    k, qubits = len(qubits), list(qubits)
    rest = [q for q in range(n) if q not in qubits]
    full = np.kron(np.asarray(matrix, dtype=complex), np.eye(2**(n - k))).reshape([2]*(2*n))
    order = np.argsort(qubits + rest)
    return full.transpose(list(order) + [n + i for i in order]).reshape(2**n, 2**n)

def as_density_matrix(state):
    state = np.asarray(state, dtype=complex)
    if state.ndim == 1:
        state = np.outer(state, state.conj())
    return state/np.trace(state).real

class LindbladEquation:
    def __init__(self, hamiltonian, jumps):
        """hamiltonian: list of Pauli terms; jumps: list of (matrix, qubits) or full matrices"""
        self.hamiltonian, self.n = hamiltonian, len(hamiltonian[0][1])
        if self.n > 8:
            raise ValueError("density matrices: at most 8 qubits")
        self.H = hamiltonian_matrix(hamiltonian)
        self.local = [(np.asarray(j[0], dtype=complex), [int(q) for q in j[1]]) if isinstance(j, tuple)
                      else (np.asarray(j, dtype=complex), list(range(self.n))) for j in jumps]
        for M, qubits in self.local:
            if M.shape != (2**len(qubits),)*2 or len(set(qubits)) != len(qubits) or not all(0 <= q < self.n for q in qubits):
                raise ValueError("a jump operator needs a 2^k x 2^k matrix and k different qubits")
        self.jumps = [embed(M, qubits, self.n) for M, qubits in self.local]

    def apply(self, rho):
        """right-hand side of the equation"""
        out = -1j*(self.H @ rho - rho @ self.H)
        for L in self.jumps:
            LdL = L.conj().T @ L
            out = out + L @ rho @ L.conj().T - (LdL @ rho + rho @ LdL)/2
        return out

    def evolve(self, state, t):
        """density matrix at time t; state: vector or density matrix"""
        bound = 2*np.linalg.norm(self.H, 2) + 2*sum(np.linalg.norm(L, 2)**2 for L in self.jumps)
        return evolve_exact(lambda r: 1j*self.apply(r), as_density_matrix(state), t, max(bound, 1e-300))

    def steady_state(self):
        """steady density matrix (one of them when there are several); n <= 5"""
        d = 2**self.n
        if self.n > 5:
            raise ValueError("steady_state: at most 5 qubits")
        one = np.eye(d)
        G = -1j*(np.kron(self.H, one) - np.kron(one, self.H.T))
        for L in self.jumps:
            LdL = L.conj().T @ L
            G = G + np.kron(L, L.conj()) - (np.kron(LdL, one) + np.kron(one, LdL.T))/2
        G = np.vstack([G, one.ravel()])                      # and trace 1
        rho = np.linalg.lstsq(G, np.concatenate([np.zeros(d*d), [1.0]]), rcond=None)[0].reshape(d, d)
        return (rho + rho.conj().T)/2

    def _dilation(self, M, dt):
        """exp(-i sqrt(dt) (L x |1><0| + h.c.)), the ancilla is the last qubit"""
        lower = np.array([[0, 0], [1, 0]])
        G = np.kron(M, lower)
        return expm(-1j*np.sqrt(dt)*(G + G.conj().T))

    def simulate(self, state, t, n_steps, trajectories=None, trotter=1, seed=None):
        """density matrix after n_steps steps; trajectories=None: exact average over the discarded ancilla, otherwise the
        average of that many runs of the circuit (state: vector). trotter: Trotter steps of exp(-i H dt) in the circuit"""
        if n_steps < 1:
            raise ValueError("n_steps must be positive")
        dt = t/n_steps
        if trajectories is None:
            rho, U = as_density_matrix(state), expm(-1j*dt*self.H)
            kraus = []
            for M, qubits in self.local:
                V = self._dilation(M, dt).reshape(len(M), 2, len(M), 2)
                kraus.append([embed(V[:, a, :, 0], qubits, self.n) for a in (0, 1)])
            for _ in range(n_steps):
                rho = U @ rho @ U.conj().T
                for pair in kraus:
                    rho = sum(K @ rho @ K.conj().T for K in pair)
            return rho
        psi = np.asarray(state, dtype=complex)
        if psi.ndim != 1:
            raise ValueError("trajectories need a state vector")
        rng, rho = np.random.default_rng(seed), 0
        gates = [(self._dilation(M, dt), qubits + [self.n]) for M, qubits in self.local]
        for _ in range(trajectories):
            circuit = Wavefunction(None, np.kron(psi/np.linalg.norm(psi), [1.0, 0.0]).astype(complex))
            for _ in range(n_steps):
                trotter_circuit(circuit, self.hamiltonian, dt, trotter)
                for V, qubits in gates:
                    Unitary(circuit, qubits, V)
                    reset(circuit, self.n, rng)
            v = np.array(circuit.amplitude)[::2]
            rho = rho + np.outer(v, v.conj())/trajectories
        return rho

def reset(circuit, qubit, rng=None):
    """measure a qubit and bring it back to |0>; return the measured bit"""
    rng = np.random.default_rng() if rng is None else rng
    a = np.moveaxis(np.asarray(circuit.amplitude).reshape([2]*circuit.qubit_num), qubit, 0)
    p = float(np.sum(np.abs(a[1])**2))
    bit = int(rng.random() < p)
    a = a.copy()
    kept = a[bit]/np.sqrt(p if bit else np.sum(np.abs(a[0])**2))
    a[0], a[1] = kept, 0
    circuit.amplitude = np.moveaxis(a, 0, qubit).reshape(-1)
    return bit
