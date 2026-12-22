# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Neural-network quantum states: the state is a restricted Boltzmann machine with complex parameters
    psi(x) = exp(a.x) prod_h (1 + exp(b_h + W_h.x)),   x in {0, 1}^n,   n + H + n H parameters instead of 2^n amplitudes
    exact gates   : Z rotations (a), controlled phases (one more hidden unit), X and SWAP (change of variables), any
                    one-qubit gate on a qubit that has not interacted yet
    other gates   : U is split in roots U^(1/m) close to the identity, and the machine is trained on each target
                    U^(1/m) psi by natural-gradient steps on the fidelity (stochastic reconfiguration)
                    the sums over x are exact for n <= exact_qubits, and Monte Carlo estimates (Metropolis) above
    `fidelity_estimate` is the product of the training fidelities, `fidelity_bound` the guaranteed value when every one of
    them is exact (the angles arccos sqrt(F) add up)
    a heuristic: the quality depends on the circuit. It is not faster than a state vector for small n, and random deep
    circuits need exponentially many hidden units

References: B. Jonsson, B. Bauer, G. Carleo, arXiv:1808.05232 (2018); M. Medvidovic and G. Carleo, npj Quantum Inf. 7, 101
            (2021) (fidelity optimization for QAOA circuits)
"""
import numpy as np
from Qsun.Qsimulator.Qbase import Simulator, bit_rows, count_rows, dense_matrix, set_bits, sub_index
from Qsun.Qsimulator.Qpropagation import pauli_terms

_LARGE = 40.0                                                # log-amplitude of a basis state

def _softplus(t):
    """log(1 + exp(t)) for complex t"""
    big = t.real > 0
    return np.where(big, t, 0) + np.log1p(np.exp(np.where(big, -t, t)))

class NeuralNetworkSimulator(Simulator):
    """n_hidden: hidden units added before the first training (default 2 n); tol: target infidelity of every training;
    samples: Monte Carlo configurations when n > exact_qubits"""
    method = 'neural_network'
    native = ('amplitude (up to the norm)', 'sample', 'expectation')

    def __init__(self, n, n_hidden=None, tol=1e-6, iterations=60, exact_qubits=12, samples=2000, seed=0):
        super().__init__(n)
        self.a, self.b, self.W = np.full(n, -_LARGE, complex), np.zeros(0, complex), np.zeros((0, n), complex)
        self.n_hidden = 2*n if n_hidden is None else n_hidden
        self.tol, self.iterations, self.samples = tol, iterations, samples
        self.exact = n <= exact_qubits
        self.rng = np.random.default_rng(seed)
        self.fidelities, self._ready, self._log_norm = [], False, None
        if self.exact:
            self._all = ((np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(float)

    @property
    def n_parameters(self):
        return self.a.size + self.b.size + self.W.size

    @property
    def fidelity_estimate(self):
        return float(np.prod(self.fidelities))

    @property
    def fidelity_bound(self):
        angle = np.sum(np.arccos(np.sqrt(np.clip(self.fidelities, 0, 1))))
        return float(np.cos(angle)**2) if angle < np.pi/2 else 0.0

    def log_psi(self, x):
        """log psi (up to a constant) of every row of bits"""
        x = np.asarray(x, dtype=float)
        return x @ self.a + _softplus(self.b + x @ self.W.T).sum(axis=1)

    # ---- gates
    def apply(self, entry):
        super().apply(entry)
        self._log_norm = None
        qubits, M = dense_matrix(entry)
        qubits, k = list(qubits), len(qubits)
        if k > 4:
            raise ValueError("the gates must act on at most 4 qubits (decompose them with Qsun.Qcompiler)")
        if k == 1 and not np.any(self.W[:, qubits[0]]):      # product factor (1, e^a) of this qubit
            q = qubits[0]
            v = M @ (np.array([1, np.exp(self.a[q])]) if self.a[q].real < 0 else np.array([np.exp(-self.a[q]), 1]))
            v = np.where(np.abs(v) < np.exp(-_LARGE), np.exp(-_LARGE), v)
            self.a[q] = np.log(v[1]) - np.log(v[0])
        elif np.count_nonzero(np.abs(M - np.diag(np.diag(M))) > 1e-14) == 0 and k <= 2:
            self._diagonal(qubits, np.diag(M))
        elif k == 1 and np.abs(np.diag(M)).max() < 1e-14:    # x -> 1 - x, with phases
            q = qubits[0]
            self.b, self.W[:, q] = self.b + self.W[:, q], -self.W[:, q]
            self.a[q] = -self.a[q] + np.log(M[1, 0]) - np.log(M[0, 1])
        elif k == 2 and np.allclose(M, [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], rtol=0, atol=1e-14):
            self.a[qubits], self.W[:, qubits] = self.a[qubits[::-1]], self.W[:, qubits[::-1]]
        else:
            self._train_gate(qubits, M)

    def _diagonal(self, qubits, d):
        phase = np.angle(d)
        if len(qubits) == 1:
            self.a[qubits[0]] += 1j*(phase[1] - phase[0])
            return
        p, q = qubits
        self.a[p] += 1j*(phase[2] - phase[0])
        self.a[q] += 1j*(phase[1] - phase[0])
        E = np.exp(1j*(phase[3] - phase[2] - phase[1] + phase[0]))                   # exp(i phi x_p x_q) is left
        if abs(E - 1) < 1e-14:
            return
        t = (E + 2*np.sqrt(E - 1 + 0j))/(2 - E)              # e^{alpha (x_p + x_q)} (1 + t^(x_p + x_q)) is proportional to it
        alpha = np.log(2/(1 + t))
        self.a[[p, q]] += alpha
        row = np.zeros((1, self.n), complex)
        row[0, [p, q]] = np.log(t)
        self.b, self.W = np.append(self.b, 0), np.vstack([self.W, row])

    def _train_gate(self, qubits, M):
        source = (self.a, self.b.copy(), self.W.copy())      # the target is built from the state before any change
        if not self._ready:                                  # new units with small random weights
            scale = 0.05
            noise = lambda *shape: scale*(self.rng.normal(size=shape) + 1j*self.rng.normal(size=shape))
            before = self.b.size
            self.b = np.append(self.b, noise(self.n_hidden))
            self.W = np.vstack([self.W, noise(self.n_hidden, self.n)])
            self._linear_part(before)
            self._ready = True
        self.a = self.a.real.clip(-10, 10) + 1j*self.a.imag  # a basis state cannot be trained
        w, V = np.linalg.eig(M)
        angles = np.angle(w/w[0])
        m = max(int(np.ceil(np.ptp(angles)/(np.pi/4))), 1)
        root = V @ np.diag(np.exp(1j*angles/m)) @ np.linalg.inv(V)
        for _ in range(m):
            self.fidelities.append(self._fit(qubits, root, source))
            source = (self.a, self.b, self.W)

    def _linear_part(self, first):
        """the new units change psi at first order only by a factor exp(c.x): it is removed from a"""
        s = 1/(1 + np.exp(-self.b[first:]))
        self.a = self.a - s @ self.W[first:]

    # ---- training
    def _target(self, x, qubits, U):
        """log phi, phi = U psi, for every row"""
        index = sub_index(x.astype(np.int64), qubits)
        logs = []
        for y in range(len(U)):
            row = x.astype(np.int64).copy()
            set_bits(row, qubits, np.full(len(x), y))
            logs.append(self.log_psi(row))
        logs = np.array(logs)
        top = logs.real.max(axis=0)
        value = np.sum(U[index].T*np.exp(logs - top), axis=0)
        return np.log(np.where(np.abs(value) < 1e-300, 1e-300, value)) + top

    def _metropolis(self, log_p, count, start=None):
        """configurations distributed as exp(log_p) (parallel chains, flips of one or two bits)"""
        chains = min(count, 200)
        x = self.rng.integers(0, 2, (chains, self.n)) if start is None else start
        value, out = log_p(x), []
        rounds = -(-count//chains)
        for step in range(20*self.n + 2*self.n*rounds):
            new = x.copy()
            flips = self.rng.integers(0, self.n, (chains, 2))
            new[np.arange(chains), flips[:, 0]] ^= 1
            two = self.rng.random(chains) < 0.5
            new[np.flatnonzero(two), flips[two, 1]] ^= 1
            other = log_p(new)
            accept = np.log(self.rng.random(chains)) < other - value
            x, value = np.where(accept[:, None], new, x), np.where(accept, other, value)
            if step >= 20*self.n and (step - 20*self.n) % (2*self.n) == 2*self.n - 1:
                out.append(x.copy())
        return np.concatenate(out)[:count]

    def _configurations(self, qubits, U):
        """(x, log weight): sum_x f(x) ~ sum of f exp(log weight) over the rows (exact when all the rows are listed)"""
        if self.exact:
            return self._all, np.zeros(len(self._all))
        density = lambda x: 2*self.log_psi(x).real
        image = lambda x: 2*self._target(x, qubits, U).real                  # same norm: U is unitary
        x = np.concatenate([self._metropolis(density, self.samples//2), self._metropolis(image, self.samples//2)])
        return x.astype(float), -np.logaddexp(density(x), image(x))

    def _fit(self, qubits, U, source):
        start, self._before = (self.a, self.b, self.W), source
        self.a, self.b, self.W = source
        x, log_w = self._configurations(qubits, U)
        target = self._target(x, qubits, U)
        self.a, self.b, self.W = start
        def fidelity(log_psi):
            p, q = 2*log_psi.real + log_w, 2*target.real + log_w
            c = log_psi.conj() + target + log_w
            shift = (p.max() + q.max())/2
            overlap = np.abs(np.sum(np.exp(c - shift)))**2
            return overlap/(np.sum(np.exp(p - p.max()))*np.sum(np.exp(q - q.max())))
        log_psi = self.log_psi(x)
        best, damping = fidelity(log_psi), 1e-3
        for _ in range(self.iterations):
            if 1 - best < self.tol:
                break
            p = 2*log_psi.real + log_w
            p = np.exp(p - p.max())
            p /= p.sum()
            ratio = target - log_psi
            keep = p > 1e-14
            r = np.where(keep, np.exp(np.where(keep, ratio - ratio[np.argmax(p)], 0)), 0)
            r = r/np.sum(p*r)
            s = 1/(1 + np.exp(-(self.b + x @ self.W.T)))
            O = np.concatenate([x, s, (s[:, :, None]*x[:, None, :]).reshape(len(x), -1)], axis=1)
            O = O - p @ O
            half = O*np.sqrt(p)[:, None]
            rhs = np.sqrt(p)*(r - 1)
            if half.shape[1] <= half.shape[0]:
                S, F = half.conj().T @ half, half.conj().T @ rhs
                solve = lambda e: np.linalg.solve(S + e*np.eye(len(S)), F)
            else:                                            # fewer configurations than parameters
                K = half @ half.conj().T
                solve = lambda e: half.conj().T @ np.linalg.solve(K + e*np.eye(len(K)), rhs)
            old, improved = (self.a, self.b, self.W), False
            for _ in range(8):
                step = solve(damping)
                h, n = len(old[1]), self.n
                self.a, self.b = old[0] + step[:n], old[1] + step[n:n + h]
                self.W = old[2] + step[n + h:].reshape(h, n)
                new_log = self.log_psi(x)
                value = fidelity(new_log) if np.all(np.isfinite(new_log)) else 0
                if value > best:
                    improved = True
                    break
                damping *= 8
            if not improved:
                self.a, self.b, self.W = old
                break
            gain, best, log_psi, damping = value - best, value, new_log, max(damping/8, 1e-9)
            if gain < 1e-3*self.tol:
                break
        if not self.exact:                                   # other configurations, not used for the training
            trained = (self.a, self.b, self.W)
            best = min(best, self._validate(trained, qubits, U, x, target))
        return float(min(best, 1.0))

    def _validate(self, trained, qubits, U, x, target):
        """fidelity from <psi|phi>/<psi|psi> on new samples of the trained state and on the training samples of phi"""
        half = len(x)//2
        new = self._metropolis(lambda v: 2*self.log_psi(v).real, half).astype(float)
        old = self._previous(trained, qubits, U, x, target)
        a = np.mean(np.exp(old(new) - self.log_psi(new) - old.shift))
        b = np.mean(np.exp(self.log_psi(x[half:]) - target[half:] + old.shift))
        return float(np.clip(abs(a*b), 0, 1))

    def _previous(self, trained, qubits, U, x, target):
        shift = np.median((target - self.log_psi(x)).real)
        a, b, W = self._before
        def log_phi(v):
            self.a, self.b, self.W = a, b, W
            out = self._target(v, qubits, U)
            self.a, self.b, self.W = trained
            return out
        log_phi.shift = shift
        return log_phi

    # ---- outputs
    def _norm(self):
        if self._log_norm is None:
            if self.n > 20:
                raise NotImplementedError("the norm of the network needs n <= 20: use log_psi, sample or expectation")
            index = np.arange(2**self.n)
            logs = np.concatenate([2*self.log_psi((part[:, None] >> np.arange(self.n - 1, -1, -1)) & 1).real
                                   for part in np.array_split(index, max(2**self.n//2**14, 1))])
            self._log_norm = logs.max() + np.log(np.sum(np.exp(logs - logs.max())))
        return self._log_norm

    def amplitude(self, bits):
        """normalized amplitude, up to a global phase"""
        rows, single = bit_rows(bits, self.n)
        out = np.exp(self.log_psi(rows) - self._norm()/2)
        return out[0] if single else out

    def statevector(self, max_qubits=20):
        return self.amplitude((np.arange(2**self.n)[:, None] >> np.arange(self.n - 1, -1, -1)) & 1)

    def _draw(self, shots):
        if self.exact:
            p = np.abs(self.statevector())**2
            return self._all[self.rng.choice(len(p), shots, p=p/p.sum())].astype(np.int64)
        return self._metropolis(lambda v: 2*self.log_psi(v).real, shots)

    def sample(self, shots, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return count_rows(self._draw(shots))

    def expectation(self, observable):
        """<P> or <H>: exact sum over x for small n, Monte Carlo otherwise (`stderr`)"""
        px, pz, c = pauli_terms(observable, self.n)
        rows = self._all.astype(np.int64) if self.exact else self._draw(self.samples)
        logs, local = self.log_psi(rows), np.zeros(len(rows), complex)
        weight = np.exp(2*logs.real - (2*logs.real).max()) if self.exact else np.ones(len(rows))
        for x, z, v in zip(px, pz, c):                       # <r|P|r + x> with P = i^(x.z) X^x Z^z
            other = rows ^ x
            sign = (1 - 2*(np.sum(other & z, axis=1) % 2))*1j**int(np.sum(x & z))
            keep = weight > 0
            local[keep] += v*sign[keep]*np.exp(self.log_psi(other[keep]) - logs[keep])
        value = np.real(local)
        mean = float(np.sum(weight*value)/weight.sum())
        self.stderr = 0.0 if self.exact else float(value.std(ddof=1)/np.sqrt(len(value)))
        return mean
