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
    counterdiabatic  : one more unitary per layer, exp(-i alpha A) with ||A|| = 1, A ~ i [H_mixer, C] ('y': sum Y_i weighted by the
                       fields and YZ + ZY on the couplings; 'xy': X_i Y_j - Y_i X_j for the xy mixers)
    linear_ramp      : fixed angles, no optimization (LR-QAOA)
    gradients        : exact, one forward and one backward pass
Updated on Wednesday Dec 23, 2026: with infinite costs (invalid bitstrings) the objective is the mean over the valid outcomes,
    <C> = sum_valid p_x C(x)/sum_valid p_x. Before, there was no division, so an invalid bitstring counted as a cost of 0 and
    the optimizer moved the probability there

Reference: E. Farhi, J. Goldstone, S. Gutmann, arXiv:1411.4028 (2014);
           L. Zhou et al., Phys. Rev. X 10, 021067 (2020) (linear-ramp initialization);
           P. Kl. Barkoutsos et al., Quantum 4, 256 (2020) (CVaR); P. Chandarana et al., Phys. Rev. Research 4, 013141 (2022),
           J. Falla and I. Safro, arXiv:2605.06858 (2026) (counterdiabatic terms); J. A. Montanez-Barrera and K. Michielsen,
           npj Quantum Inf. 11, 131 (2025) (linear ramp)
"""
import numpy as np
from Qsun.Qwave import basis_states
from Qsun.Qgates import Diagonal, Unitary
from Qsun.Qapplication.Qoptimization.Qhamiltonian import diagonal, optimal_mask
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

def _bessel(x):
    """J_0(x), ..., J_K(x), with K such that the rest is below 1e-16 (Miller's backward recurrence)"""
    K = int(x + 20 + 6*x**(1/3))
    J = np.zeros(2*K + 22)
    J[-2] = 1e-290
    for k in range(len(J) - 2, 0, -1):
        J[k - 1] = 2*k/x*J[k] - J[k + 1]
        if abs(J[k - 1]) > 1e200:
            J *= 1e-250
    J = J/(J[0] + 2*J[2::2].sum())
    return J[:K + 1]

def _spectral_norm(apply, size, steps=80, tol=1e-12):
    """largest |eigenvalue| of a Hermitian operator (Lanczos with full orthogonalization)"""
    rng = np.random.default_rng(0)
    v = rng.normal(size=size) + 1j*rng.normal(size=size)
    V, a, b, best = [v/np.linalg.norm(v)], [], [], 0.0
    for k in range(min(steps, size)):
        w = apply(V[-1])
        a.append(np.real(np.vdot(V[-1], w)))
        basis = np.array(V)
        for _ in range(2):
            w = w - basis.T @ (basis.conj() @ w)
        T = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
        new = np.abs(np.linalg.eigvalsh(T)).max()
        b.append(np.linalg.norm(w))
        if b[-1] < 1e-10 or k > 10 and abs(new - best) < tol*new:
            return float(new)
        best = new
        V.append(w/b[-1])
    return float(best)

class QAOA:
    def __init__(self, cost, p=1, iterations=100, lr=0.05, n_restarts=3, seed=None, mixer='x', cvar=1.0,
                 counterdiabatic=False, **mixer_options):
        """
        Parameters:
        -----------
        cost : vector of C(x) for all 2**n bitstrings (e.g. Qqubo.qubo_diagonal(Q)) or a diagonal Hamiltonian
            np.inf marks an invalid bitstring: the objective is the mean over the valid outcomes, so it does not lower the
            probability of the invalid ones (valid_probability_). A finite penalty, larger than the valid costs, or a mixer
            with a feasible set does
        p : int, number of QAOA layers
        iterations, lr : Adam optimizer settings
        n_restarts : the first start is a linear ramp, the others are random
        mixer : name of Qmixers.MIXERS with its options (e.g. 'xy_ring', ones=3) or a Qmixers.Mixer; for a mixer with a
            feasible set, the infeasible bitstrings have an infinite cost
        cvar : fraction in (0, 1] of the best outcomes in the objective (1: the expectation value)
        counterdiabatic : add the first-order counterdiabatic unitary to every layer (one more angle per layer); not with
            the mixers 'xy_blocks', 'grover' and 'independent_set', whose constraints it breaks
        """
        self.cost = cost_vector(cost)
        if len(self.cost) < 2 or len(self.cost) & (len(self.cost) - 1):
            raise ValueError("cost must have 2**n entries (one per bitstring)")
        if np.any(np.isnan(self.cost)) or np.any(self.cost == -np.inf):
            raise ValueError("cost must be finite, or +inf for an invalid bitstring")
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
            # Updated on Wednesday Dec 23, 2026: the term flips single qubits, so it left the feasible set of these mixers
            if self.mixer.feasible is not None and not isinstance(self.mixer, XYMixer):
                raise ValueError("counterdiabatic=True does not keep the constraints of this mixer: use 'xy_ring', "
                                 "'xy_complete' or a mixer without a feasible set")
            self._counterdiabatic_generator()
        self._order = np.argsort(self.cost, kind='stable')
        self._mixer_factors = None

    def _rescale(self):
        """cost rescaled to [-1, 1] over the valid (finite-cost) solutions, 0 for infeasible ones"""
        valid = np.isfinite(self.cost)
        if not valid.any():
            raise ValueError("cost has no finite entry")
        center = self.cost[valid].mean()
        spread = max(np.max(np.abs(self.cost[valid] - center)), 1e-12)
        self.scaled = np.where(valid, (np.where(valid, self.cost, center) - center)/spread, 0.0)

    def _counterdiabatic_generator(self):
        """A as a sum of bit flips: A psi = sum_f c_f(x) psi(x ^ f), scaled to ||A|| = 1; time O(n 2^n) per product
        (O(n^2 2^n) with the xy mixers)
        Updated on Tuesday Dec 22, 2026: matrix-free, so n is no longer limited to 10"""
        n = self.qubit_num
        # Ising coefficients of the rescaled cost by a Walsh-Hadamard transform (fields and pair couplings)
        index = np.arange(2**n)
        bit = 1 << (n - 1 - np.arange(n))
        spin = 1.0 - 2*((index[:, None] & bit) != 0)
        fields = spin.T @ self.scaled/2**n
        couplings = (spin*self.scaled[:, None]).T @ spin/2**n
        np.fill_diagonal(couplings, 0)
        flips = []
        if isinstance(self.mixer, XYMixer):                  # (X_i Y_j - Y_i X_j)/2 (h_i - h_j)
            for i in range(n):
                for j in range(i + 1, n):
                    if fields[i] != fields[j]:
                        flips.append((index ^ bit[i] ^ bit[j], 0.5j*(spin[:, i] - spin[:, j])*(fields[i] - fields[j])))
        else:                                                # sum_i Y_i (h_i + sum_j J_ij Z_j)
            for i in range(n):
                field = fields[i] + spin @ couplings[i]
                if np.any(field != 0):
                    flips.append((index ^ bit[i], -1j*spin[:, i]*field))
        self._cd = flips
        norm = _spectral_norm(self._apply_cd, 2**n) if flips else 0
        self._cd = [(target, c/norm) for target, c in flips] if norm > 1e-12 else []

    def _apply_cd(self, psi):
        out = np.zeros(len(psi), dtype=complex)
        for target, c in self._cd:
            out += c*psi[target]
        return out

    def _evolve_cd(self, psi, alpha):
        """exp(-i alpha A) psi by a Chebyshev series, exact to rounding (about |alpha| + 20 products)"""
        if not self._cd or alpha == 0:
            return psi
        J = _bessel(abs(alpha))
        sign = -1j*np.sign(alpha)
        previous, current = psi, self._apply_cd(psi)
        out, power = J[0]*psi + 2*sign*J[1]*current, sign
        for k in range(2, len(J)):
            previous, current = current, 2*self._apply_cd(current) - previous
            power = power*sign
            out = out + 2*power*J[k]*current
        return out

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
                alpha = params[self.p*(1 + m) + k]
                if self.qubit_num <= 8:                      # recorded as one gate
                    U = np.array([self._evolve_cd(e, alpha) for e in np.eye(2**self.qubit_num, dtype=complex)]).T
                    Unitary(circuit, range(self.qubit_num), U)
                else:
                    circuit.amplitude = self._evolve_cd(np.asarray(circuit.amplitude), alpha)
            self._mix(circuit, params[self.p + k] if m == 1 else params[self.p + k*m:self.p + (k + 1)*m])
        return circuit

    def objective(self, params):
        """mean cost of the best fraction `cvar` of the outcomes (cvar = 1: the expectation value)"""
        if self.cvar == 1:
            return self.expectation(params)
        probs, cost = self.circuit(params).probabilities()[self._order], self.cost[self._order]
        valid = np.isfinite(cost)                            # the valid outcomes come first
        if not valid.all():
            probs, cost = probs[valid], cost[valid]
            if probs.sum() < 1e-12:
                return float(cost[-1])
            probs = probs/probs.sum()
        taken = np.clip(self.cvar - (np.cumsum(probs) - probs), 0, probs)
        return float(taken @ cost/self.cvar)

    def _factors(self):
        """factors of the mixer on plain arrays, or None"""
        return self.mixer.factors()

    def value_and_gradient(self, params):
        """(objective, exact gradient) with one forward and one backward pass (adjoint method), whatever the number of
        angles; finite differences for a mixer without `factors`. With cvar < 1 the objective is only piecewise smooth:
        the gradient is the one for a fixed quantile
        Updated on Tuesday Dec 22, 2026: before, 2 n_params evaluations of the circuit"""
        params = np.asarray(params, dtype=float)
        if self._mixer_factors is None:
            self._mixer_factors = self._factors() or ()
            self._start = np.asarray(self._initial_circuit().amplitude, dtype=complex)
        if not self._mixer_factors:
            return self.objective(params), finite_difference_gradient(self.objective, params)
        p, m, factors = self.p, self.n_betas, self._mixer_factors
        psi = self._start
        for k in range(p):
            psi = psi*np.exp(-1j*params[k]*self.scaled)
            if self.counterdiabatic:
                psi = self._evolve_cd(psi, params[p*(1 + m) + k])
            for f in factors:
                psi = f.evolve(psi, params[p + k*m + f.parameter])
        valid = np.isfinite(self.cost)
        probs = np.abs(psi)**2
        if not valid.all():
            total = probs[valid].sum()                       # probability of the valid outcomes
            if total < 1e-12:
                return float(self.cost[valid].max()), np.zeros(len(params))
            probs = np.where(valid, probs, 0.0)/total
        cost = np.where(valid, self.cost, 0.0)
        if self.cvar < 1:                                    # CVaR = v + sum_x p_x min(C_x - v, 0)/cvar, v = quantile
            order = self._order
            last = min(int(np.searchsorted(np.cumsum(probs[order]), self.cvar - 1e-12)), len(order) - 1)
            last = min(last, int(valid.sum()) - 1)
            v = self.cost[order[last]]
            weight = np.minimum(np.where(valid, self.cost, v) - v, 0)/self.cvar
            mean = probs @ weight
            value = float(v + mean)
        else:
            mean = probs @ cost
            value, weight = float(mean), cost
        if not valid.all():                                  # derivative of the ratio (sum p w)/(sum p)
            weight = np.where(valid, weight - mean, 0.0)/total
        lam, gradient = weight*psi, np.zeros(len(params))
        for k in range(p - 1, -1, -1):                       # d/dt <O> = 2 Im <lambda|G psi> for a factor exp(-i t G)
            for f in reversed(factors):
                i = p + k*m + f.parameter
                gradient[i] += 2*np.imag(np.vdot(lam, f.generator(psi)))
                psi, lam = f.evolve(psi, -params[i]), f.evolve(lam, -params[i])
            if self.counterdiabatic:
                i = p*(1 + m) + k
                gradient[i] = 2*np.imag(np.vdot(lam, self._apply_cd(psi)))
                psi, lam = self._evolve_cd(psi, -params[i]), self._evolve_cd(lam, -params[i])
            gradient[k] = 2*np.imag(np.vdot(lam, self.scaled*psi))
            phase = np.exp(1j*params[k]*self.scaled)
            psi, lam = psi*phase, lam*phase
        return value, gradient

    @property
    def n_betas(self):
        return self.mixer.n_params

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
        if valid.all():
            return float(probs @ self.cost)
        total = probs[valid].sum()
        return float(probs[valid] @ self.cost[valid]/total) if total > 1e-12 else float(self.cost[valid].max())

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
            last = [None, None]                              # Adam asks for the cost, then for the gradient at the point
            def cost(x):
                last[:] = self.value_and_gradient(x)
                return last[0]
            params, history = adam(cost, self._initial_params(restart), lambda f, x: last[1], lr=self.lr,
                                   iterations=self.iterations)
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
        optimal = optimal_mask(self.cost)
        self.success_probability_ = float(np.sum(self.probabilities_[optimal]))
        self.valid_probability_ = float(np.sum(self.probabilities_[valid]))
        # approximation ratio for a minimization: 1 = optimum, 0 = worst bitstring
        self.approximation_ratio_ = float((worst - self.expectation_)/(worst - best)) if worst - best > 1e-12 else 1.0
        return self

    def sample(self, n_samples=1000):
        """measure the optimized circuit: (bitstrings, counts)"""
        inds = np.random.choice(len(self.probabilities_), n_samples, p=self.probabilities_/self.probabilities_.sum())
        inds, counts = np.unique(inds, return_counts=True)
        order = np.argsort(-counts)
        return basis_states(self.qubit_num, inds[order]), counts[order]
