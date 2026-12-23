# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

VaR and CVaR of a portfolio of options with quantum signal processing
    market scenarios x (price of the underlying at the horizon) with probability p(x); in every scenario the portfolio must
    be priced again: value V(x), loss L(x) = V_today - V(x)
    classically: nested Monte Carlo, many price paths for every scenario
    quantum    : 1. superposition of the scenarios sum_x sqrt(p(x)) |x>
                 2. a pricing circuit gives, in every scenario, the amplitude a(x) = sqrt((V(x) - V_min)/(V_max - V_min))
                 3. quantum signal processing on this amplitude (d uses of the pricing circuit) applies a polynomial close to
                    a step: |P(a)|^2 ~ 1 if L > l, ~ 0 otherwise: one amplitude for P(L > l), without reading the prices
                 4. amplitude estimation of P(L > l), and bisection on l for VaR_alpha
                 CVaR: E[(L - VaR)^+] needs one more estimation, with the polynomial of the excess loss
    the step has a finite width ~ 1/d in a: the scenarios close to l are counted partly (`polynomial_error`)
    the pricing circuit is simulated by its amplitude: one rotation per scenario, computed with the Black-Scholes formula

Reference: N. Stamatopoulos, B. D. Clader, S. Woerner, W. J. Zeng, arXiv:2404.10088 (2024)
"""
import numpy as np
from math import erf
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, H, RZ, Unitary, X
from Qsun.Qapplication.Qalgorithm.Qsignal_processing import qsp_phases, qsp_polynomial
from Qsun.Qapplication.Qfinance.Qdistributions import lognormal_distribution
from Qsun.Qapplication.Qfinance.Qestimation import estimate_objective
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qeuropean import black_scholes
from Qsun.Qapplication.Qfinance.Qrisk.Qvar import RiskAnalysis, check_confidence
from Qsun.Qapplication.Qfinance.Qstate_preparation import load_distribution

class DerivativePortfolioRisk:
    def __init__(self, positions, S0, r, sigma, horizon, mu=None, n_qubits=5, degree=60, n_std=3):
        """positions: list of (quantity, 'call' | 'put' | 'stock', strike, maturity) on one underlying (stock: strike and
        maturity None; quantity < 0: sold); horizon in years, before all the maturities; mu: real-world drift (default r)
        n_qubits: 2^n scenarios; degree: even degree of the polynomials = uses of the pricing circuit"""
        if any(p[1] not in ('call', 'put', 'stock') for p in positions):
            raise ValueError("a position is a 'call', a 'put' or a 'stock'")
        if any(p[1] != 'stock' and p[3] <= horizon for p in positions):
            raise ValueError("the options must expire after the horizon")
        if degree < 2 or degree % 2:
            raise ValueError("the degree must be even")
        self.positions, self.r, self.sigma, self.horizon = list(positions), r, sigma, horizon
        self.n_qubits, self.degree = n_qubits, degree
        self.prices, self.probabilities = lognormal_distribution(n_qubits, S0, r if mu is None else mu, sigma, horizon,
                                                                    n_std=n_std)
        self.value_today = self.value(S0, 0.0)
        self.values = np.array([self.value(s, horizon) for s in self.prices])
        self.losses = self.value_today - self.values
        self.classical = RiskAnalysis(self.losses, self.probabilities)
        span = np.ptp(self.values)
        if span == 0:
            raise ValueError("the portfolio has no risk")
        self.span, self.low = float(span), float(self.values.min())
        self.amplitudes = np.sqrt(np.clip((self.values - self.low)/span, 0, 1))

    def value(self, S, t):
        """value of the portfolio at time t when the price of the underlying is S"""
        return float(sum(q*(S if kind == 'stock' else black_scholes(S, K, self.r, self.sigma, T - t, kind))
                         for q, kind, K, T in self.positions))

    def _amplitude_of(self, level):
        """pricing amplitude at the loss `level`"""
        return float(np.sqrt(np.clip((self.value_today - level - self.low)/self.span, 0, 1)))

    def _phases(self, target):
        """QSP phases of an even polynomial that approximates `target` on [0, 1] (|P| <= 1)"""
        c = np.polynomial.chebyshev.chebinterpolate(lambda x: target(np.abs(x)), 4*self.degree)[:self.degree + 1]
        c = c*(1 - np.arange(self.degree + 1)/(self.degree + 1))**0.25                      # damped oscillations
        c[1::2] = 0
        largest = np.abs(np.polynomial.chebyshev.chebval(np.cos(np.linspace(0, np.pi, 40*self.degree)), c)).max()
        scale = max(largest/0.98, 1.0)
        return qsp_phases(c/scale, self.degree)[0], scale

    def _tail_polynomial(self, level):
        """P^2 ~ 1 where the loss is larger than `level` (small amplitudes), 1/2 at the level"""
        a, k = self._amplitude_of(level), self.degree/5
        return self._phases(lambda x: np.array([np.sqrt((1 - erf(k*(v - a)))/2) for v in np.ravel(x)]).reshape(np.shape(x)))

    def _excess_polynomial(self, level):
        """P^2 ~ (L - level)^+/span = (a^2 - amplitude^2)^+"""
        a = self._amplitude_of(level)
        return self._phases(lambda x: np.sqrt(np.maximum(a*a - x*x, 0)))

    def circuit(self, phases):
        """qubits [scenarios, signal, ancilla, objective]: P(objective = 1) = sum_x p(x) P(a(x))^2"""
        n = self.n_qubits
        signal, ancilla, objective = n, n + 1, n + 2
        circuit = Qubit(n + 3)
        load_distribution(circuit, range(n), self.probabilities)
        # W(a) = exp(i arccos(a) X) in every scenario: the pricing circuit
        angles = np.arccos(np.clip(self.amplitudes, 0, 1))
        W = np.zeros((2**(n + 1),)*2, dtype=complex)
        x = 2*np.arange(2**n)
        W[x, x] = W[x + 1, x + 1] = np.cos(angles)
        W[x, x + 1] = W[x + 1, x] = 1j*np.sin(angles)
        def phase(phi):
            CNOT(circuit, ancilla, signal)
            RZ(circuit, signal, -2*phi)
            CNOT(circuit, ancilla, signal)
        H(circuit, ancilla)
        for k in range(self.degree, 0, -1):
            phase(phases[k])
            Unitary(circuit, list(range(n + 1)), W)
        phase(phases[0])
        H(circuit, ancilla)
        X(circuit, signal)
        X(circuit, ancilla)
        Unitary(circuit, [objective], np.array([[0, 1], [1, 0]]), controls=[signal, ancilla])
        return circuit

    def _estimate(self, phases, scale, exact, quantum, estimation):
        encoded = scale**2*float(self.probabilities @ qsp_polynomial(phases, self.amplitudes).real**2)
        out = {'exact': exact, 'encoded': encoded, 'polynomial_error': abs(encoded - exact)}
        if quantum:
            r = estimate_objective(self.circuit(phases), self.n_qubits + 2, **{'method': 'iae', **estimation})
            out.update(estimate=scale**2*r['estimate'], error_bound=scale**2*r['error_bound'],
                       oracle_calls=r['oracle_calls'], pricing_calls=self.degree*(2*r['oracle_calls'] + r.get('shots', 1)))
        else:
            out.update(estimate=encoded, error_bound=0.0, oracle_calls=0, pricing_calls=0)
        return out

    def tail_probability(self, level, quantum=True, **estimation):
        """dict: estimate of P(L > level), exact, polynomial_error, error_bound, oracle_calls, pricing_calls
        quantum=False: exact value of the circuit (no amplitude estimation)"""
        return self._estimate(*self._tail_polynomial(level), float(self.probabilities[self.losses > level].sum()),
                              quantum, estimation)

    def var(self, alpha=0.95):
        """exact VaR on the scenarios"""
        return self.classical.var(alpha)

    def cvar(self, alpha=0.95):
        """exact CVaR on the scenarios: VaR + E[(L - VaR)^+]/(1 - alpha)"""
        check_confidence(alpha, 1 - 1e-12)
        v = self.var(alpha)
        return float(v + self.probabilities @ np.maximum(self.losses - v, 0)/(1 - alpha))

    def var_quantum(self, alpha=0.95, quantum=True, **estimation):
        """bisection on the loss levels of the scenarios: smallest l with P(L > l) <= 1 - alpha"""
        check_confidence(alpha)
        levels = np.unique(self.losses)
        middle = np.append((levels[1:] + levels[:-1])/2, levels[-1])                     # between two scenarios
        low, high, calls, steps = 0, len(levels) - 1, 0, 0
        while low < high:
            mid = (low + high)//2
            r = self.tail_probability(float(middle[mid]), quantum, **estimation)
            calls, steps = calls + r['pricing_calls'], steps + 1
            low, high = (low, mid) if r['estimate'] <= 1 - alpha else (mid + 1, high)
        return {'var': float(levels[low]), 'exact': self.var(alpha), 'estimations': steps, 'pricing_calls': calls}

    def cvar_quantum(self, alpha=0.95, quantum=True, **estimation):
        """VaR by bisection, then E[(L - VaR)^+] with one more polynomial"""
        check_confidence(alpha, 1 - 1e-12)
        v = self.var_quantum(alpha, quantum, **estimation)
        excess = float(self.probabilities @ np.maximum(self.losses - v['var'], 0))/self.span
        r = self._estimate(*self._excess_polynomial(v['var']), excess, quantum, estimation)
        return {'cvar': v['var'] + self.span*max(r['estimate'], 0)/(1 - alpha), 'exact': self.cvar(alpha), 'var': v['var'],
                'pricing_calls': v['pricing_calls'] + r['pricing_calls']}

    def nested_monte_carlo(self, alpha=0.95, n_scenarios=1000, n_paths=100, seed=None):
        """classical baseline: every scenario is priced with n_paths simulated final prices; dict: var, cvar, pricing_calls"""
        check_confidence(alpha, 1 - 1e-12)
        rng = np.random.default_rng(seed)
        S = rng.choice(self.prices, n_scenarios, p=self.probabilities)
        total = np.zeros(n_scenarios)
        for q, kind, K, T in self.positions:
            if kind == 'stock':
                total += q*S
                continue
            tau = T - self.horizon
            z = rng.normal(size=(n_scenarios, n_paths))
            final = S[:, None]*np.exp((self.r - self.sigma**2/2)*tau + self.sigma*np.sqrt(tau)*z)
            sign = 1 if kind == 'call' else -1
            total += q*np.exp(-self.r*tau)*np.maximum(sign*(final - K), 0).mean(axis=1)
        losses = self.value_today - total
        v = RiskAnalysis(losses, np.ones(n_scenarios)).var(alpha)
        # Updated on Wednesday Dec 23, 2026: same definition as `cvar` (the scenarios can have equal losses)
        cvar = float(v + np.maximum(losses - v, 0).mean()/(1 - alpha))
        return {'var': v, 'cvar': cvar, 'pricing_calls': n_scenarios*n_paths}
