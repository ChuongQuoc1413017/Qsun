# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Simulators of noisy circuits (a gate log and a Qsun.Qnoise.NoiseModel), behind the same interface
    DensityMatrixSimulator : rho exactly, 16 * 4^n bytes (n <= 13); any channel
    LowRankSimulator       : rho = L L^dagger with L a 2^n x r matrix: every channel multiplies r by its number of Kraus
                             operators, then the smallest eigenvalues of rho are dropped (rank <= max_rank);
                             memory 16 * 2^n * r: weak noise on more qubits than rho allows.
                             truncation_error = total discarded trace = bound on the trace-norm error ||rho - rho_exact||_1
    PauliFrameSimulator    : Clifford circuits with Pauli noise on any number of qubits: every shot is an ideal sample
                             of the stabilizer state XOR the X part of a Pauli error propagated to the end of the circuit
    TrajectorySimulator    : Monte Carlo wavefunction, 16 * 2^n bytes, any channel, statistical error 1/sqrt(trajectories)
    readout errors of the noise model are applied to the samples (not to the expectations)
    (Pauli propagation, Qpropagation, also accepts a noise model: exact expectations for any number of qubits)

References: M. A. Nielsen and I. L. Chuang, Chapter 8; Y.-T. Chen, C. Farquhar, R. M. Parrish, npj Quantum Inf. 7, 61 (2021)
            (low-rank density matrices); C. Gidney, Quantum 5, 497 (2021) (Pauli frames, Stim);
            J. Dalibard, Y. Castin, K. Molmer, Phys. Rev. Lett. 68, 580 (1992) (trajectories)
"""
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, apply_dense, bit_rows, count_rows, sub_index
from Qsun.Qsimulator.Qgates_log import entry_matrix
from Qsun.Qsimulator.Qpauli import conjugate, parse_pauli, pauli_decomposition
from Qsun.Qsimulator.Qstabilizer import StabilizerState, _gate_table

def pauli_channel_rows(channel, tol=1e-9):
    """(probabilities, x, z) of a channel that applies random Pauli operators, or None"""
    if channel.mixture is None:
        return None
    p, unitaries = channel.mixture
    xs, zs = [], []
    for U in unitaries:
        x, z, alpha = pauli_decomposition(U, tol)
        if len(alpha) != 1:
            return None
        xs.append(x[0])
        zs.append(z[0])
    p = np.asarray(p, dtype=float)
    return p/p.sum(), np.array(xs), np.array(zs)

def is_pauli_noise(noise):
    """every gate error of the model is a random Pauli operator"""
    return all(pauli_channel_rows(channel) is not None for channel, _, _ in noise.rules)

class _Noisy(Simulator):
    def __init__(self, n, noise=None):
        super().__init__(n)
        self.noise = noise

    def _dense(self, output):
        raise NotImplementedError(f"a noisy circuit has no {output}: use probability, sample or expectation")

    def _errors(self, entry):
        return [] if self.noise is None else self.noise.errors_after(entry)

    def _readout(self, rows, rng):
        """flip the measured bits with the readout errors of the noise model"""
        if self.noise is None or not self.noise.readout:
            return rows
        rows = rows.copy()
        for q in range(self.n):
            A = self.noise.readout_matrix(q)
            flip = np.where(rows[:, q], A[0, 1], A[1, 0])
            rows[:, q] ^= rng.random(len(rows)) < flip
        return rows

    def _sample_diagonal(self, p, shots, seed):
        rng = np.random.default_rng(seed)
        index = rng.choice(len(p), shots, p=p/p.sum())
        rows = ((index[:, None] >> np.arange(self.n - 1, -1, -1)) & 1).astype(bool)
        return count_rows(self._readout(rows, rng))

    def probability(self, bits):
        rows, single = bit_rows(bits, self.n)
        out = self.probabilities()[sub_index(rows, range(self.n))]
        return float(out[0]) if single else out

    def sample(self, shots, seed=None):
        return self._sample_diagonal(self.probabilities(), shots, seed)

class DensityMatrixSimulator(_Noisy):
    """exact density matrix (the same evolution as Qsun.Qnoise.density_matrix, gate by gate)"""
    method = 'density_matrix'
    native = ('probability', 'sample', 'expectation')

    def __init__(self, n, noise=None, max_qubits=13):
        super().__init__(n, noise)
        if n > max_qubits:
            raise MemoryError(f"a density matrix of {n} qubits needs {16*4**n/2**30:.3g} GB (max_qubits = {max_qubits})")
        self.vector = np.zeros(4**n, complex)      # vec(rho): row qubits 0..n-1, column qubits n..2n-1
        self.vector[0] = 1

    def apply(self, entry):
        self.log.append(entry)
        qubits, M = entry_matrix(entry)
        columns = [q + self.n for q in qubits]
        conj = (M[0], np.conj(M[1])) if isinstance(M, tuple) else M.conj()
        self.vector = apply_dense(apply_dense(self.vector, 2*self.n, qubits, M), 2*self.n, columns, conj)
        for channel, targets in self._errors(entry):
            self.vector = apply_dense(self.vector, 2*self.n, list(targets) + [q + self.n for q in targets],
                                      channel.superoperator())

    @property
    def rho(self):
        return self.vector.reshape(2**self.n, 2**self.n)

    def density(self):
        """a Qsun.Qnoise.DensityMatrix (purity, fidelity, entropy, ...)"""
        from Qsun.Qnoise.Qdensity import DensityMatrix
        return DensityMatrix(self.rho.copy())

    def probabilities(self):
        return np.real(np.diag(self.rho)).clip(0)

    def expectation(self, pauli):
        x, z, k = parse_pauli(pauli)
        if len(x) != self.n:
            raise ValueError("the Pauli string needs one letter per qubit")
        index = np.arange(2**self.n)               # P|j> = i^k (-1)^{z.j} |j ^ x>
        flip = int(sub_index(x[None], range(self.n))[0])
        mask = int(sub_index(z[None], range(self.n))[0])
        sign = np.where(np.bitwise_count(index & mask) % 2, -1, 1) if hasattr(np, 'bitwise_count') else \
            np.array([(-1)**bin(j & mask).count('1') for j in index])
        return float(np.real(1j**k*np.sum(sign*self.rho[index, index ^ flip])))

class LowRankSimulator(_Noisy):
    """rho = L L^dagger with at most max_rank columns; eigenvalues below cutoff (relative) are dropped"""
    method = 'low_rank'
    native = ('probability', 'sample', 'expectation')

    def __init__(self, n, noise=None, max_rank=64, cutoff=1e-10):
        super().__init__(n, noise)
        self.max_rank, self.cutoff = max_rank, cutoff
        self.L = np.zeros((2**n, 1), complex)
        self.L[0, 0] = 1
        self.truncation_error = 0.0

    @property
    def rank(self):
        return self.L.shape[1]

    def apply(self, entry):
        self.log.append(entry)
        qubits, M = entry_matrix(entry)
        self.L = apply_dense(self.L, self.n, qubits, M)
        for channel, targets in self._errors(entry):
            self.L = np.concatenate([apply_dense(self.L, self.n, list(targets), K) for K in channel.kraus], axis=1)
            self._compress()

    def _compress(self):
        w, V = np.linalg.eigh(self.L.conj().T @ self.L)                 # the non-zero eigenvalues of rho
        w, V = w[::-1].clip(0), V[:, ::-1]
        keep = max(1, min(self.max_rank, int(np.sum(w > self.cutoff*w.sum()))))
        self.truncation_error += float(w[keep:].sum())
        self.L = self.L @ V[:, :keep]                                    # not renormalized: tr rho = 1 - truncation_error

    def probabilities(self):
        return np.sum(np.abs(self.L)**2, axis=1)

    def expectation(self, pauli):
        from Qsun.Qsimulator.Qtensor import _PAULIS
        pauli = pauli.upper()
        if len(pauli) != self.n or set(pauli) - set('IXYZ'):
            raise ValueError("the Pauli string needs one letter I, X, Y, Z per qubit")
        G = self.L
        for q, c in enumerate(pauli):
            if c != 'I':
                G = apply_dense(G, self.n, [q], _PAULIS[c])
        return float(np.real(np.vdot(self.L, G)))

class PauliFrameSimulator(_Noisy):
    """Clifford circuit with Pauli noise; shots: number of frames used by `expectation` (standard error in `stderr`)"""
    method = 'pauli_frame'
    native = ('sample', 'expectation (Monte Carlo)')

    def __init__(self, n, noise=None, shots=10000, seed=None):
        super().__init__(n, noise)
        self.state = StabilizerState(n)
        self.steps = []                            # ('gate', qubits, table) or ('noise', qubits, p, x, z)
        self.shots, self.seed = shots, seed
        self.stderr = None

    def apply(self, entry):
        qubits, table, _ = _gate_table(entry)
        if table is None:
            raise ValueError(f"gate {entry[len(qubits)]} is not a Clifford gate: use trajectories or Pauli propagation")
        self.log.append(entry)
        self.state.apply_clifford(qubits, table)
        self.steps.append(('gate', list(qubits), table))
        for channel, targets in self._errors(entry):
            rows = pauli_channel_rows(channel)
            if rows is None:
                raise ValueError(f"the channel {channel.name} is not a Pauli channel: use trajectories or Pauli propagation")
            self.steps.append(('noise', list(targets)) + rows)

    def frames(self, shots, rng):
        """X and Z parts of the propagated Pauli errors, one row per shot"""
        x, z = np.zeros((shots, self.n), bool), np.zeros((shots, self.n), bool)
        zero = np.zeros(shots, np.int64)
        for step in self.steps:
            if step[0] == 'gate':
                conjugate(x, z, zero, step[1], step[2])
            else:
                _, qubits, p, px, pz = step
                k = rng.choice(len(p), shots, p=p)
                x[:, qubits] ^= px[k]
                z[:, qubits] ^= pz[k]
        return x, z

    def probabilities(self):
        raise NotImplementedError("the Pauli-frame simulator only samples: use sample(shots) or the density-matrix simulator")

    def sample(self, shots, seed=None):
        rng = np.random.default_rng(self.seed if seed is None else seed)
        x0, basis = self.state.support_basis()
        coefficients = rng.integers(0, 2, (shots, len(basis)))
        rows = x0 ^ ((coefficients @ basis.astype(np.int64)) % 2).astype(bool)
        return count_rows(self._readout(rows ^ self.frames(shots, rng)[0], rng))

    def expectation(self, pauli):
        """ideal value times the average of (-1)^(error anticommutes with P) over the frames"""
        px, pz, pk = parse_pauli(pauli)
        if len(px) != self.n:
            raise ValueError("the Pauli string needs one letter per qubit")
        ideal = float(np.real(self.state.pauli_values(px, pz, pk)[0]))
        self.stderr = 0.0
        if ideal == 0:
            return 0.0
        x, z = self.frames(self.shots, np.random.default_rng(self.seed))
        signs = 1 - 2*((x[:, pz].sum(axis=1) + z[:, px].sum(axis=1)) % 2)
        self.stderr = float(signs.std()/np.sqrt(self.shots))
        return ideal*float(signs.mean())

class TrajectorySimulator(_Noisy):
    """average over `trajectories` noisy state vectors (run when an output is asked for)"""
    method = 'trajectories'
    native = ('probability', 'sample', 'expectation (Monte Carlo)')

    def __init__(self, n, noise=None, trajectories=200, seed=None):
        super().__init__(n, noise)
        self.trajectories, self.seed = trajectories, seed
        self.stderr = None

    def _states(self):
        from Qsun.Qnoise.Qnoise_model import apply_channel
        from Qsun.Qsimulator.Qstatevector import StateVectorSimulator
        rng = np.random.default_rng(self.seed)
        for _ in range(self.trajectories):
            s = StateVectorSimulator(self.n)
            for entry in self.log:
                s.apply(entry)
                for channel, targets in self._errors(entry):
                    apply_channel(s.wavefunction, channel, targets, rng)
            yield s

    def probabilities(self):
        return sum(np.abs(s.statevector())**2 for s in self._states())/self.trajectories

    def expectation(self, pauli):
        values = np.array([s.expectation(pauli) for s in self._states()])
        self.stderr = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.0
        return float(values.mean())
