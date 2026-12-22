# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Approximate Optimization Algorithm (QAOA) for diagonal costs C(x) (QUBO, Max-Cut, Ising)
    |gamma, beta> = prod_k exp(-i beta_k B) exp(-i gamma_k C) |+>^n,   B = sum X_i (transverse-field mixer)
    minimize <C> over (gamma, beta), then sample good bitstrings

The cost layer exp(-i gamma C) is applied as one diagonal phase (Qgates.Diagonal), which equals the
RZ / CNOT-RZ-CNOT gate decomposition; C is rescaled to [-1, 1] internally (gamma is in rescaled units).

Updated on Tuesday Dec 22, 2026:
    mixer            : any mixer of Qmixers (constraints kept exactly, warm start, one angle per qubit)
    cvar             : minimize the mean of the best fraction of the outcomes instead of <C>
    counterdiabatic  : one more unitary per layer, exp(-i alpha A) with A ~ i [H_mixer, C] ('y': sum Y_i weighted by the
                       fields and YZ + ZY on the couplings; 'xy': X_i Y_j - Y_i X_j for the xy mixers)
    linear_ramp      : fixed angles, no optimization (LR-QAOA)

Reference: E. Farhi, J. Goldstone, S. Gutmann, arXiv:1411.4028 (2014);
           L. Zhou et al., Phys. Rev. X 10, 021067 (2020) (linear-ramp initialization);
           P. Kl. Barkoutsos et al., Quantum 4, 256 (2020) (CVaR); P. Chandarana et al., Phys. Rev. Research 4, 013141 (2022),
           J. Falla and I. Safro, arXiv:2605.06858 (2026) (counterdiabatic terms); J. A. Montanez-Barrera and K. Michielsen,
           npj Quantum Inf. 11, 131 (2025) (linear ramp)
"""
import numpy as np
from Qsun.Qwave import basis_states
from Qsun.Qgates import Diagonal, Unitary
from Qsun.Qapplication.Qoptimization.Qhamiltonian import diagonal
from Qsun.Qapplication.Qoptimization.Qoptimizers import finite_difference_gradient, adam
from Qsun.Qapplication.Qoptimization.Qmixers import XYMixer, build_mixer

def cost_vector(cost):
    """cost given as a diagonal Hamiltonian [(c, 'ZZI'), ...] or as a vector of 2**n energies"""
    if isinstance(cost, list) and len(cost) and isinstance(cost[0], tuple):
        return diagonal(cost)
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 1:
        # Updated on Tuesday Dec 08, 2026: a QUBO matrix was silently read as a short cost vector
        raise ValueError("cost must be a vector of 2**n energies: for a QUBO matrix Q use Qqubo.qubo_diagonal(Q)")
    return cost

class QAOA:
    def __init__(self, cost, p=1, iterations=100, lr=0.05, n_restarts=3, seed=None, mixer='x', cvar=1.0,
                 counterdiabatic=False, **mixer_options):
        """
        Parameters:
        -----------
        cost : vector of C(x) for all 2**n bitstrings (e.g. Qqubo.qubo_diagonal(Q)) or a diagonal Hamiltonian
        p : int, number of QAOA layers
        iterations, lr : Adam optimizer settings
        n_restarts : the first start is a linear ramp, the others are random
        mixer : name of Qmixers.MIXERS with its options (e.g. 'xy_ring', ones=3) or a Qmixers.Mixer; for a mixer with a
            feasible set, the infeasible bitstrings have an infinite cost
        cvar : fraction in (0, 1] of the best outcomes in the objective (1: the expectation value)
        counterdiabatic : add the first-order counterdiabatic unitary to every layer (one more angle per layer)
        """
        self.cost = cost_vector(cost)
        if len(self.cost) < 2 or len(self.cost) & (len(self.cost) - 1):
            raise ValueError("cost must have 2**n entries (one per bitstring)")
        self.qubit_num = len(self.cost).bit_length() - 1
        self._rescale()
        self.p = p
        self.iterations = iterations
        self.lr = lr
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)
        if not 0 < cvar <= 1:
            raise ValueError("cvar must be in (0, 1]")
        self.cvar = cvar
        self.mixer = build_mixer(mixer, self.qubit_num, **mixer_options)
        if self.mixer.feasible is not None:
            self.cost = np.where(self.mixer.feasible, self.cost, np.inf)
            self._rescale()
        self.counterdiabatic = counterdiabatic
        if counterdiabatic:
            self._counterdiabatic_unitary()
        self._order = np.argsort(self.cost, kind='stable')

    def _rescale(self):
        """cost rescaled to [-1, 1] over the valid (finite-cost) solutions, 0 for infeasible ones"""
        valid = np.isfinite(self.cost)
        if not valid.any():
            raise ValueError("cost has no finite entry")
        center = self.cost[valid].mean()
        spread = max(np.max(np.abs(self.cost[valid] - center)), 1e-12)
        self.scaled = np.where(valid, (np.where(valid, self.cost, center) - center)/spread, 0.0)

    def _counterdiabatic_unitary(self):
        """eigenvectors of the counterdiabatic generator (dense: n <= 10)"""
        n = self.qubit_num
        if n > 10:
            raise ValueError("the counterdiabatic term is simulated for at most 10 qubits")
        # Ising coefficients of the rescaled cost by a Walsh-Hadamard transform (fields and pair couplings)
        index = np.arange(2**n)
        bit = 1 << (n - 1 - np.arange(n))
        spin = 1 - 2*((index[:, None] & bit) != 0)
        fields = spin.T @ self.scaled/2**n
        couplings = (spin*self.scaled[:, None]).T @ spin/2**n
        A = np.zeros((2**n, 2**n), dtype=complex)
        xy = isinstance(self.mixer, XYMixer)
        for i in range(n):
            if not xy and fields[i] != 0:                                        # Y_i
                A[index ^ bit[i], index] += 1j*spin[:, i]*fields[i]
            for j in range(i + 1, n):
                if xy:                                                           # (X_i Y_j - Y_i X_j)/2 (h_i - h_j)
                    weight = fields[i] - fields[j]
                    A[index ^ bit[i] ^ bit[j], index] += 0.5j*(spin[:, j] - spin[:, i])*weight
                elif couplings[i, j] != 0:                                       # Y_i Z_j + Z_i Y_j
                    A[index ^ bit[i], index] += 1j*spin[:, i]*spin[:, j]*couplings[i, j]
                    A[index ^ bit[j], index] += 1j*spin[:, i]*spin[:, j]*couplings[i, j]
        self._cd = np.linalg.eigh(A/max(np.abs(np.linalg.eigvalsh(A)).max(), 1e-12))

    def _initial_circuit(self):
        return self.mixer.initial()

    def _mix(self, circuit, betas):
        self.mixer.apply(circuit, betas if self.mixer.n_params > 1 else [betas])

    @property
    def n_params(self):
        return self.p*(1 + self.mixer.n_params + bool(self.counterdiabatic))

    def circuit(self, params):
        """params = [gamma_1..gamma_p, betas of layer 1, ..., betas of layer p, (alpha_1..alpha_p)]"""
        circuit = self._initial_circuit()
        m = self.mixer.n_params
        for k in range(self.p):
            Diagonal(circuit, np.exp(-1j*params[k]*self.scaled))
            if self.counterdiabatic:
                w, V = self._cd
                Unitary(circuit, range(self.qubit_num), (V*np.exp(-1j*params[self.p*(1 + m) + k]*w)) @ V.conj().T)
            self._mix(circuit, params[self.p + k] if m == 1 else params[self.p + k*m:self.p + (k + 1)*m])
        return circuit

    def objective(self, params):
        """mean cost of the best fraction `cvar` of the outcomes (cvar = 1: the expectation value)"""
        if self.cvar == 1:
            return self.expectation(params)
        probs = self.circuit(params).probabilities()[self._order]
        taken = np.clip(self.cvar - (np.cumsum(probs) - probs), 0, probs)
        valid = np.isfinite(self.cost[self._order])
        return float(taken[valid] @ self.cost[self._order][valid]/self.cvar)

    def linear_ramp(self, delta_gamma=0.6, delta_beta=0.3):
        """fixed schedule beta_i = (1 - i/p) delta_beta, gamma_i = (i + 1)/p delta_gamma (i = 0..p-1), without optimization;
        gamma in units of the largest Ising coefficient of the cost, beta with the sign of exp(+i beta H_mixer);
        return self with the same results as run()"""
        n = self.qubit_num
        spin = 1 - 2*((np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1)
        largest = np.abs(np.triu((spin*self.scaled[:, None]).T @ spin/2**n, 1)).max(initial=0)
        largest = max(largest, np.abs(spin.T @ self.scaled/2**n).max())
        i = np.arange(self.p)
        gammas = (i + 1)/self.p*delta_gamma/max(largest, 1e-12)
        betas = -np.repeat((1 - i/self.p)*delta_beta, self.mixer.n_params)      # the start is the highest mixer state
        params = np.concatenate([gammas, betas, np.zeros(self.p*bool(self.counterdiabatic))])
        return self._finish(params, [self.objective(params)])

    def expectation(self, params):
        """<C> (in the original units of the cost, over the valid solutions: infinite cost = infeasible)"""
        probs = self.circuit(params).probabilities()
        valid = np.isfinite(self.cost)
        return float(probs[valid] @ self.cost[valid])

    def _initial_params(self, restart):
        # Updated on Tuesday Dec 22, 2026: the mixer angles are negative. The start is the highest state of the mixer, so
        # with positive angles the ramp annealed towards the maximum of the cost (ratio 0.14 instead of 0.87 before the
        # optimization for random QUBOs with p = 8), and the random starts were in the same wrong half of the angles
        if restart == 0:
            # linear ramp (discretized annealing): gamma grows, |beta| decreases
            t = (np.arange(self.p) + 0.5)/self.p
            start = np.concatenate([0.8*np.pi*t, -np.repeat(0.4*np.pi*(1 - t), self.mixer.n_params)])
        else:
            start = np.concatenate([self.rng.uniform(0, np.pi, self.p),
                                    -self.rng.uniform(0, np.pi/2, self.p*self.mixer.n_params)])
        return np.concatenate([start, np.zeros(self.p)]) if self.counterdiabatic else start

    def run(self):
        """optimize, return self (results in self.params_, self.expectation_, self.probabilities_, ...)"""
        best = None
        for restart in range(self.n_restarts):
            params, history = adam(self.objective, self._initial_params(restart), finite_difference_gradient,
                                   lr=self.lr, iterations=self.iterations)
            value = self.objective(params)
            if best is None or value < best[1]:
                best = (params, value, history)
        return self._finish(best[0], best[2])

    def _finish(self, params, history):
        self.params_, self.history_ = params, history
        self.expectation_ = self.expectation(params)
        self.probabilities_ = self.circuit(self.params_).probabilities()
        index = int(np.argmax(self.probabilities_))
        self.best_bitstring_ = basis_states(self.qubit_num, [index])[0]
        self.best_cost_ = float(self.cost[index])
        valid = np.isfinite(self.cost)
        best, worst = np.min(self.cost[valid]), np.max(self.cost[valid])
        optimal = valid & np.isclose(self.cost, best)
        self.success_probability_ = float(np.sum(self.probabilities_[optimal]))
        # approximation ratio for a minimization: 1 = optimum, 0 = worst bitstring
        self.approximation_ratio_ = float((worst - self.expectation_)/(worst - best)) if worst - best > 1e-12 else 1.0
        return self

    def sample(self, n_samples=1000):
        """measure the optimized circuit: (bitstrings, counts)"""
        inds = np.random.choice(len(self.probabilities_), n_samples, p=self.probabilities_/self.probabilities_.sum())
        inds, counts = np.unique(inds, return_counts=True)
        order = np.argsort(-counts)
        return basis_states(self.qubit_num, inds[order]), counts[order]
