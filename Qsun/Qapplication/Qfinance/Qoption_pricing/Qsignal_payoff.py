# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Option payoffs with Quantum Signal Processing: no quantum arithmetic and no payoff table
    price of a call = exp(-rT) E[(S_T - K)^+],  S_T = exp(x),  x = log-price on a uniform grid of 2^n points
    1. load sum_i sqrt(p_i)|i>, and flag the states with x_i > ln K with a comparator
    2. signal: W(s_i) = exp(i phi_i X) on one signal qubit with s_i = cos(phi_i) and phi_i linear in i:
       one RX and n controlled RX gates
    3. QSP with d uses of the signal gives <0|U_Phi|0> = P(s_i); the phases +Phi and -Phi, selected by an ancilla between
       two Hadamard gates, keep the real part
    4. P(s) ~ sqrt((exp(x(s)) - K)/C):  P(flag = 1, signal = ancilla = 0) = sum_i p_i P(s_i)^2 = price exp(rT)/C
    the polynomial is fitted (even, degree d) on the grid points above the strike, weighted by their probability, and is
    rescaled so that |P| <= 1; its error (`polynomial_error`) is a bias of the price that falls (not monotonically) with
    the degree
    cost of the payoff: d (n + 1) signal rotations, against 2^n rotations for a payoff table

Reference: N. Stamatopoulos and W. J. Zeng, Quantum 8, 1322 (2024) (they use a comparator-based signal sqrt(x); the
           signal by controlled rotations is the one of S. McArdle, A. Gilyen, M. Berta, arXiv:2210.14892 (2022))
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from statistics import NormalDist
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, CRX, H, RX, RZ, Unitary, X
from Qsun.Qapplication.Qalgorithm.Qsignal_processing import qsp_phases, qsp_polynomial
from Qsun.Qapplication.Qfinance.Qdistributions import check_positive, _interval_masses
from Qsun.Qapplication.Qfinance.Qestimation import estimate_objective
from Qsun.Qapplication.Qfinance.Qstate_preparation import comparator, load_distribution
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qeuropean import black_scholes

def payoff_polynomial(s, target, degree, weights=None, bound=0.98):
    """(even Chebyshev coefficients c, scale): scale * P(s) ~ target at the given points, with |P| <= bound on [-1, 1]
    weighted least squares; outside the range of the points the polynomial is only kept small (weight 1e-2)"""
    if degree % 2 or degree < 2:
        raise ValueError("the degree must be even and at least 2")
    s, target = np.asarray(s, dtype=float), np.asarray(target, dtype=float)
    weights = np.ones(len(s)) if weights is None else np.asarray(weights, dtype=float)
    other = np.cos(np.linspace(0, np.pi/2, 4*degree + 1))
    other = other[(other < s.min()) | (other > s.max())]
    nodes = np.concatenate([s, other])
    values = np.concatenate([target, np.where(other < s.min(), target[np.argmin(s)], target[np.argmax(s)])])
    w = np.concatenate([weights/weights.max() + 1e-3, np.full(len(other), 1e-2)])
    basis = np.cos(np.outer(np.arccos(nodes), np.arange(0, degree + 1, 2)))                 # T_k(cos t) = cos(k t)
    solution = np.linalg.lstsq(basis*w[:, None], values*w, rcond=1e-10)[0]
    coefficients = np.zeros(degree + 1)
    coefficients[::2] = solution
    largest = np.abs(C.chebval(np.cos(np.linspace(0, np.pi, 40*degree + 1)), coefficients)).max()
    scale = largest/bound
    return coefficients/scale, scale

class QSPOption:
    def __init__(self, S0, K, r, sigma, T, n_qubits=5, degree=12, n_std=4):
        """European call; n_qubits: log-price register (n_qubits + 4 qubits in total), degree: even QSP degree,
        n_std: the grid covers the mean of ln S_T +- n_std standard deviations"""
        check_positive(S0=S0, K=K, sigma=sigma, T=T)
        self.S0, self.K, self.r, self.sigma, self.T = S0, K, r, sigma, T
        self.n_qubits, self.degree = n_qubits, degree
        mean, std = np.log(S0) + (r - sigma**2/2)*T, sigma*np.sqrt(T)
        self.log_prices = np.linspace(mean - n_std*std, mean + n_std*std, 2**n_qubits)
        self.probabilities = _interval_masses(self.log_prices, NormalDist(mean, std).cdf)
        self.discount = float(np.exp(-r*T))
        self.index = int(np.searchsorted(self.log_prices, np.log(K), side='right'))         # first grid point above K
        if self.index >= 2**n_qubits - 1:
            raise ValueError("the strike must be below the largest price of the grid")
        self.angles = np.linspace(0.49*np.pi, 0.05*np.pi, 2**n_qubits)                      # phi_i, decreasing with x
        self.signal = np.cos(self.angles)
        above = slice(self.index, None)
        self.payoffs = np.maximum(np.exp(self.log_prices) - K, 0.0)
        span = self.payoffs[-1]
        c, scale = payoff_polynomial(self.signal[above], np.sqrt(self.payoffs[above]/span), degree,
                                     np.sqrt(self.probabilities[above]))
        self.phases, self.phase_error = qsp_phases(c, degree)
        self.scale = float(span*scale**2)                                                   # payoff = scale * P(s)^2
        encoded = self.scale*qsp_polynomial(self.phases, self.signal).real**2
        encoded[:self.index] = 0
        self.encoded_payoffs = encoded
        self.polynomial_error = float(self.discount*abs(self.probabilities @ (encoded - self.payoffs)))

    def exact_price(self):
        """price on the discretized distribution with the exact payoff"""
        return self.discount*float(self.probabilities @ self.payoffs)

    def black_scholes_price(self):
        return black_scholes(self.S0, self.K, self.r, self.sigma, self.T, 'call')

    def circuit(self):
        """circuit A on the qubits [log-price register, flag, signal, ancilla, objective];
        P(objective = 1) = E[payoff]/scale"""
        n = self.n_qubits
        flag, signal, ancilla, objective = n, n + 1, n + 2, n + 3
        circuit = Qubit(n + 4)
        load_distribution(circuit, range(n), self.probabilities)
        comparator(circuit, range(n), flag, self.index)
        step = self.angles[1] - self.angles[0]
        def phase(phi):                            # exp(i phi Z) for ancilla 0, exp(-i phi Z) for ancilla 1
            CNOT(circuit, ancilla, signal)
            RZ(circuit, signal, -2*phi)
            CNOT(circuit, ancilla, signal)
        H(circuit, ancilla)
        for k in range(self.degree, 0, -1):
            phase(self.phases[k])
            RX(circuit, signal, -2*self.angles[0])
            for q in range(n):
                CRX(circuit, q, signal, -2*step*2**(n - 1 - q))
        phase(self.phases[0])
        H(circuit, ancilla)
        X(circuit, signal)
        X(circuit, ancilla)
        Unitary(circuit, [objective], np.array([[0, 1], [1, 0]]), controls=[flag, signal, ancilla])
        return circuit

    def quantum_price(self, method='iae', **estimation):
        """price from amplitude estimation on the circuit; estimation: epsilon, alpha, shots, seed ('iae') or n_count ('qpe')"""
        circuit = self.circuit()
        r = estimate_objective(circuit, self.n_qubits + 3, method=method, **estimation)
        factor = self.discount*self.scale
        out = {'price': factor*r['estimate'], 'circuit_value': factor*r['exact'], 'exact_discrete': self.exact_price(),
               'black_scholes': self.black_scholes_price(), 'polynomial_error': self.polynomial_error,
               'error_bound': factor*r['error_bound'], 'oracle_calls': r['oracle_calls'], 'qubits': circuit.qubit_num,
               'payoff_rotations': self.degree*(self.n_qubits + 1)}
        if method == 'iae':
            out['confidence_interval'] = tuple(factor*v for v in r['confidence_interval'])
        return out
