# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Variants of QAOA
    AdaptQAOA     : the mixer of every layer is chosen in a pool (sum X, sum Y, X_i, Y_i, and two-qubit strings) as the one
                    with the largest derivative of <C>, then all the angles are optimized again (BFGS, exact gradients)
                    when every derivative vanishes (e.g. the state is one bitstring: a gradient trough), the mixer that
                    lowers <C> the most at a finite angle is taken instead
    recursive_qaoa: run QAOA, find the variable or the pair with the largest |<Z_i>| or |<Z_i Z_j>|, fix Z_i = +-1 or
                    Z_i = +-Z_j, and repeat on the smaller problem; the last variables are enumerated

References: L. Zhu et al., Phys. Rev. Research 4, 033029 (2022) (ADAPT-QAOA); S. Bravyi, A. Kliesch, R. Koenig, E. Tang,
            Phys. Rev. Lett. 125, 260505 (2020) (recursive QAOA)
"""
import numpy as np
from Qsun.Qwave import basis_states
from Qsun.Qapplication.Qoptimization.Qansatz import PauliOperator, pauli_action
from Qsun.Qapplication.Qoptimization.Qhamiltonian import optimal_mask
from Qsun.Qapplication.Qoptimization.Qoptimizers import bfgs
from Qsun.Qapplication.Qoptimization.Qqaoa import QAOA

def mixer_pool(qubit_num, two_qubit=True):
    """lists of commuting Pauli strings: sum X, sum Y, X_i, Y_i, and X_i X_j, Y_i Y_j, Z_i Z_j, X_i Y_j, Y_i Z_j, X_i Z_j"""
    n = qubit_num
    word = lambda d: ''.join(d.get(q, 'I') for q in range(n))
    pool = [[word({q: c}) for q in range(n)] for c in 'XY'] + [[word({q: c})] for c in 'XY' for q in range(n)]
    if two_qubit:
        pool += [[word({i: a, j: b})] for i in range(n) for j in range(n) if i != j
                 for a, b in ('XX', 'YY', 'ZZ', 'XY', 'YZ', 'XZ') if a != b or i < j]
    return pool

class AdaptQAOA:
    def __init__(self, cost, max_layers=6, pool=None, gamma0=0.01, threshold=1e-3, iterations=100):
        """cost: as in QAOA, but finite; pool: lists of commuting Pauli strings (default mixer_pool);
        gamma0: first value of every new cost angle (at 0 the derivatives can vanish by symmetry)"""
        self._qaoa = QAOA(cost, p=1)
        if not np.all(np.isfinite(self._qaoa.cost)):         # Updated on Wednesday Dec 23, 2026: <C> was inf
            raise ValueError("cost must be finite: replace the infinite costs by a penalty larger than the valid costs")
        self.cost, self.qubit_num, self.scaled = self._qaoa.cost, self._qaoa.qubit_num, self._qaoa.scaled
        self.pool = mixer_pool(self.qubit_num) if pool is None else pool
        self.max_layers, self.gamma0, self.threshold, self.iterations = max_layers, gamma0, threshold, iterations

    def _rotate(self, psi, strings, beta):
        for p in strings:                                    # exp(-i beta sum P), commuting strings
            target, phase = self._actions[p]
            psi = np.cos(beta)*psi - 1j*np.sin(beta)*(psi*phase)[target]
        return psi

    def state(self, params, layers=None):
        """params = [gamma_1, beta_1, gamma_2, beta_2, ...]"""
        psi = np.full(2**self.qubit_num, 2**(-self.qubit_num/2), dtype=complex)
        for k, strings in enumerate(self.layers_ if layers is None else layers):
            psi = self._rotate(psi*np.exp(-1j*params[2*k]*self.scaled), strings, params[2*k + 1])
        return psi

    def _value_and_gradient(self, params, layers):
        psi = self.state(params, layers)
        lam, g = self.scaled*psi, np.zeros(len(params))
        value = float(np.real(np.vdot(psi, lam)))
        for k in range(len(layers) - 1, -1, -1):
            for p in layers[k]:
                target, phase = self._actions[p]
                g[2*k + 1] += 2*np.imag(np.vdot(lam, (psi*phase)[target]))
            psi, lam = (self._rotate(v, layers[k], -params[2*k + 1]) for v in (psi, lam))
            g[2*k] = 2*np.imag(np.vdot(lam, self.scaled*psi))
            back = np.exp(1j*params[2*k]*self.scaled)
            psi, lam = psi*back, lam*back
        return value, g

    def run(self):
        """results: params_, layers_ (strings of every mixer), history_ (<C> after every layer), expectation_,
        probabilities_, best_bitstring_, best_cost_, success_probability_, approximation_ratio_"""
        self._actions = {p: pauli_action(p) for strings in self.pool for p in strings}
        operators = [PauliOperator([(1.0, p) for p in strings]) for strings in self.pool]
        params, layers = np.zeros(0), []
        self.history_ = [float(self.cost.mean())]
        for _ in range(self.max_layers):
            psi = self.state(params, layers)*np.exp(-1j*self.gamma0*self.scaled)
            Cpsi = self.scaled*psi
            derivative = np.array([2*np.imag(np.vdot(Cpsi, A.apply(psi))) for A in operators])
            k = int(np.argmax(np.abs(derivative)))
            beta0 = 0.0
            if abs(derivative[k]) < self.threshold:
                now = float(np.real(np.vdot(psi, Cpsi)))
                angles = np.linspace(-np.pi/2, np.pi/2, 9)[1:]
                trial = np.array([[np.sum(np.abs(self._rotate(psi, strings, b))**2*self.scaled) for b in angles]
                                  for strings in self.pool])
                k, b = np.unravel_index(int(np.argmin(trial)), trial.shape)
                if trial[k, b] > now - self.threshold:
                    break
                k, beta0 = int(k), float(angles[b])
            layers = layers + [self.pool[k]]
            start = np.concatenate([params, [self.gamma0, beta0]])
            params, _ = bfgs(lambda x: self._value_and_gradient(x, layers), start, self.iterations)
            probs = np.abs(self.state(params, layers))**2
            self.history_.append(float(probs @ self.cost))
        self.params_, self.layers_ = params, layers
        self.probabilities_ = np.abs(self.state(params))**2
        self.expectation_ = float(self.probabilities_ @ self.cost)
        index = int(np.argmax(self.probabilities_))
        self.best_bitstring_, self.best_cost_ = basis_states(self.qubit_num, [index])[0], float(self.cost[index])
        low, high = self.cost.min(), self.cost.max()
        self.success_probability_ = float(self.probabilities_[optimal_mask(self.cost)].sum())
        self.approximation_ratio_ = float((high - self.expectation_)/(high - low)) if high - low > 1e-12 else 1.0
        return self

def recursive_qaoa(Q, offset=0.0, p=1, cutoff=3, seed=0, **qaoa):
    """minimize x^T Q x + offset; cutoff: number of variables left for enumeration; qaoa: options of QAOA (iterations, ...)
    return dict: bitstring, cost, eliminations [(i, j or None, sign, correlation)], in the original numbering"""
    Q = np.asarray(Q, dtype=float)
    n = len(Q)
    if not 1 <= cutoff:
        raise ValueError("cutoff must be at least 1")
    S = (Q + Q.T)/2
    J = S/2                                  # x = (1 - z)/2: C = sum h_i z_i + sum_{i<j} J_ij z_i z_j + const
    np.fill_diagonal(J, 0)
    h = -S.sum(axis=1)/2
    names, eliminations = list(range(n)), []
    def energies(h, J):
        m = len(h)
        z = 1 - 2*((np.arange(2**m)[:, None] >> np.arange(m - 1, -1, -1)) & 1)
        return z @ h + 0.5*np.einsum('ki,ij,kj->k', z, J, z), z
    while len(names) > cutoff:
        m = len(names)
        cost, z = energies(h, J)
        if np.ptp(cost) < 1e-12:                             # nothing left to decide
            break
        probs = QAOA(cost, p=p, seed=seed, **qaoa).run().probabilities_
        one, two = probs @ z, np.triu((z*probs[:, None]).T @ z, 1)
        i1 = int(np.argmax(np.abs(one)))
        i2, j2 = np.unravel_index(int(np.argmax(np.abs(two))), two.shape)
        if abs(one[i1]) >= abs(two[i2, j2]):                 # Z_i = sign
            i, sign = i1, 1.0 if one[i1] >= 0 else -1.0
            eliminations.append((names[i], None, int(sign), float(one[i])))
            h = h + sign*J[:, i]
        else:                                                # Z_i = sign Z_j
            i, j, sign = int(j2), int(i2), 1.0 if two[i2, j2] >= 0 else -1.0
            eliminations.append((names[i], names[j], int(sign), float(two[i2, j2])))
            h[j] += sign*h[i]
            row = sign*J[i].copy()
            row[[i, j]] = 0
            J[j] += row
            J[:, j] += row
        keep = [k for k in range(m) if k != i]
        h, J, names = h[keep], J[np.ix_(keep, keep)], [names[k] for k in keep]
    cost, z = energies(h, J)
    spins = np.zeros(n)
    spins[names] = z[int(np.argmin(cost))]
    for i, j, sign, _ in reversed(eliminations):
        spins[i] = sign if j is None else sign*spins[j]
    x = ((1 - spins)/2).astype(int)
    return {'bitstring': ''.join(map(str, x)), 'cost': float(x @ Q @ x + offset), 'eliminations': eliminations}
