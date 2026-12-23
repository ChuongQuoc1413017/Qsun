# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Heston model (stochastic volatility) on a superposition of variance paths
    dS = r S dt + sqrt(v) S dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,   dW1 dW2 = rho dt
    1. variance: v_{t+dt} given v_t is a scaled noncentral chi-square variable. It is replaced by the 2^n-point Gauss
       quadrature of this exact distribution (the first 2^(n+1) - 1 moments are exact): no time-step error on v
    2. I = int v dt by the trapezoidal rule (the only time-step error), and int sqrt(v) dW2 = (v_T - v_0 - kappa theta T +
       kappa I)/xi exactly
    3. ln S_T = ln S0 + r T - I/2 + rho int sqrt(v) dW2 + sqrt((1 - rho^2) I) Z, with Z on a Gauss-Hermite register
    4. the prices are rescaled so that E[S_T] = S0 exp(r T) exactly (`martingale_error`: the correction, from step 2)
    the state holds all the paths in superposition; the price is one amplitude estimation (Black-Scholes: xi = 0, v0 = theta)
    heston_price       : reference, one-dimensional integral of the characteristic function (Lewis)
    implied_volatility : Black-Scholes volatility that gives a price (the smile)

References: S. L. Heston, Rev. Financ. Stud. 6, 327 (1993); D. Herman et al., arXiv:2602.03725 (2026) (quantum algorithms
            that sample the exact transitions); M. Broadie and O. Kaya, Oper. Res. 54, 217 (2006) (exact simulation);
            A. L. Lewis, Option Valuation under Stochastic Volatility (2000)
"""
import numpy as np
from math import comb, factorial
from Qsun.Qapplication.Qfinance.Qdistributions import check_positive
from Qsun.Qapplication.Qfinance.Qestimation import cap_values, classical_expectation, quantum_expectation
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qeuropean import black_scholes, payoff
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qpath_dependent import gauss_hermite

def heston_price(S0, K, r, v0, kappa, theta, xi, rho, T, kind='call'):
    """semi-analytical price; K: number or array; kind: 'call', 'put' or 'digital' (pays 1 when S_T > K)
    Updated on Wednesday Dec 23, 2026: digital options (they had the price of a put), very small variances"""
    if kind not in ('call', 'put', 'digital'):
        raise ValueError("kind must be 'call', 'put' or 'digital'")
    K = np.asarray(K, dtype=float)
    deviation = np.sqrt((theta + (v0 - theta)*(1 - np.exp(-kappa*T))/(kappa*T))*T)          # of ln S_T
    limit, wide = 200/np.sqrt(max(theta, v0)*T)**0.5, 12/deviation                          # the integrand ends near `wide`
    u, w = np.polynomial.legendre.leggauss(400 if wide <= limit else 3000)
    limit = max(limit, wide)
    u, w = (u + 1)*limit/2, w*limit/2
    z = u - 0.5j
    d = np.sqrt((rho*xi*1j*z - kappa)**2 + xi**2*(1j*z + z**2))
    g = (kappa - rho*xi*1j*z - d)/(kappa - rho*xi*1j*z + d)
    e = np.exp(-d*T)
    C = kappa*theta/xi**2*((kappa - rho*xi*1j*z - d)*T - 2*np.log((1 - g*e)/(1 - g)))
    D = (kappa - rho*xi*1j*z - d)/xi**2*(1 - e)/(1 - g*e)
    phi = np.exp(C + D*v0)
    k = np.log(S0/K) + r*T
    integral = np.real(np.exp(1j*np.multiply.outer(k, u))*phi) @ (w/(u**2 + 0.25))
    if kind == 'digital':                                    # minus the derivative of the call with respect to K
        slope = np.real(1j*u*np.exp(1j*np.multiply.outer(k, u))*phi) @ (w/(u**2 + 0.25))
        price = np.sqrt(S0/K)*np.exp(-r*T/2)/np.pi*(integral/2 - slope)
        return float(price) if price.ndim == 0 else price
    call = S0 - np.sqrt(S0*K)*np.exp(-r*T/2)/np.pi*integral
    price = call if kind == 'call' else call - S0 + K*np.exp(-r*T)
    return float(price) if price.ndim == 0 else price

def implied_volatility(price, S0, K, r, T, kind='call'):
    """bisection on the Black-Scholes formula (nan outside the no-arbitrage bounds)"""
    low, high = 1e-6, 5.0
    if not black_scholes(S0, K, r, low, T, kind) <= price <= black_scholes(S0, K, r, high, T, kind):
        return float('nan')
    for _ in range(80):
        mid = (low + high)/2
        low, high = (mid, high) if black_scholes(S0, K, r, mid, T, kind) < price else (low, mid)
    return (low + high)/2

def _gauss_from_moments(moments):
    """(nodes, weights) of the m-point Gauss quadrature with the given moments mu_0 .. mu_{2m} (last axis; batch)"""
    m = (moments.shape[-1] - 1)//2
    H = moments[..., np.arange(m + 1)[:, None] + np.arange(m + 1)]
    R = np.swapaxes(np.linalg.cholesky(H), -1, -2)           # H = R^T R
    diagonal = np.diagonal(R, axis1=-2, axis2=-1)
    ratio = np.stack([R[..., j, j + 1]/diagonal[..., j] for j in range(m)], axis=-1)
    a = ratio - np.concatenate([np.zeros_like(ratio[..., :1]), ratio[..., :-1]], axis=-1)
    b = diagonal[..., 1:m]/diagonal[..., :m - 1]
    J = np.zeros(moments.shape[:-1] + (m, m))
    i = np.arange(m)
    J[..., i, i] = a
    J[..., i[:-1], i[1:]] = J[..., i[1:], i[:-1]] = b
    x, V = np.linalg.eigh(J)
    return x, V[..., 0, :]**2

def cir_transition(v, kappa, theta, xi, dt, n_qubits):
    """(values, probabilities), shape (len(v), 2^n): quadrature of the exact law of v_{t+dt} given v_t = v"""
    v, m = np.asarray(v, dtype=float), 2**n_qubits
    c = xi**2*(1 - np.exp(-kappa*dt))/(4*kappa)
    degrees, shift = 4*kappa*theta/xi**2, v*np.exp(-kappa*dt)/c                      # v' = c chi'^2(degrees, shift)
    mean = c*(degrees + shift)
    scale = c*np.sqrt(2*(degrees + 2*shift))                 # standardized: the moments stay of order 1
    cumulants = [None] + [2.0**(j - 1)*factorial(j - 1)*(degrees + j*shift)*(c/scale)**j for j in range(1, 2*m + 1)]
    cumulants[1] = np.zeros_like(v)
    moments = [np.ones_like(v)]
    for j in range(1, 2*m + 1):
        moments.append(sum(comb(j - 1, i - 1)*cumulants[i]*moments[j - i] for i in range(1, j + 1)))
    x, w = _gauss_from_moments(np.stack(moments, axis=-1))
    return np.maximum(mean[:, None] + scale[:, None]*x, 0.0), w/w.sum(axis=1, keepdims=True)

class HestonOption:
    def __init__(self, S0, K, r, v0, kappa, theta, xi, rho, T, kind='call', n_steps=4, n_qubits=2, price_qubits=5):
        """v0, theta: initial and long-run variance; kappa: speed of the mean reversion; xi: volatility of the variance;
        rho: correlation; n_steps dates with n_qubits (1 or 2) each for the variance, price_qubits for the price"""
        if n_qubits not in (1, 2) or n_steps*n_qubits + price_qubits > 18:
            raise ValueError("n_qubits must be 1 or 2, with at most 18 qubits in total")
        if min(v0, kappa, theta, xi, T) <= 0 or abs(rho) > 1:
            raise ValueError("v0, kappa, theta, xi and T must be positive, and rho in [-1, 1]")
        check_positive(S0=S0, K=K)
        self.S0, self.K, self.r, self.T, self.kind = S0, K, r, T, kind
        self.parameters = (v0, kappa, theta, xi, rho)
        dt, v = T/n_steps, np.array([float(v0)])
        probability, integral = np.ones(1), np.zeros(1)
        martingale, rest = np.zeros(1), np.zeros(1)          # int sqrt(v) dW: part known from the variance path, variance left
        for _ in range(n_steps):
            new, p = cir_transition(v, kappa, theta, xi, dt, n_qubits)
            # Updated on Wednesday Dec 23, 2026: I = int v and M = int sqrt(v) dW of a step are replaced by their linear
            # regressions on the new variance, with the exact conditional moments: E[I], Cov(I, v'), Var(v'), Var(M) = E[I].
            # Before: trapezoid rule for I, and M = (v' - v - kappa theta dt + kappa I)/xi, which amplifies its error by 1/xi
            decay = np.exp(-kappa*dt)
            a = (1 - decay)/kappa
            mean_new, mean_integral = theta + (v - theta)*decay, theta*dt + (v - theta)*a
            variance = v*decay*a + theta*kappa*a**2/2                                                      # Var(v')/xi^2
            covariance = (v*decay*(dt - a) + theta/2*(a - 2*dt*decay + decay*a))/kappa                    # Cov(I, v')/xi^2
            slope = covariance/variance
            gain = 1 + kappa*slope                           # Cov(M, v')/Var(v') = gain/xi
            move = new - mean_new[:, None]
            integral = (integral[:, None] + np.maximum(mean_integral[:, None] + slope[:, None]*move, 0.0)).reshape(-1)
            martingale = (martingale[:, None] + gain[:, None]*move/xi).reshape(-1)
            rest = np.repeat(rest + np.maximum(mean_integral - gain**2*variance, 0.0), new.shape[1])
            probability, v = (probability[:, None]*p).reshape(-1), new.reshape(-1)
        z, w = gauss_hermite(price_qubits)
        drift = r*T - integral/2 + rho*martingale
        logs = drift[:, None] + np.sqrt((1 - rho**2)*integral + rho**2*rest)[:, None]*z
        self.variance, self.integrated_variance, self.path_probabilities = v, integral, probability
        self.probabilities = np.outer(probability, w).reshape(-1)
        self.prices = S0*np.exp(logs).reshape(-1)
        self.martingale_error = float(self.probabilities @ self.prices*np.exp(-r*T)/S0 - 1)
        self.prices = self.prices/(1 + self.martingale_error)
        self.payoffs = payoff(self.prices, K, kind)
        self.discount = float(np.exp(-r*T))
        self.qubits = n_steps*n_qubits + price_qubits + 1

    def exact_price(self, K=None):
        """price on the discrete distribution, for the strike of the option or for other strikes"""
        if K is None:
            return self.discount*float(self.probabilities @ self.payoffs)
        out = np.array([self.discount*float(self.probabilities @ payoff(self.prices, k, self.kind)) for k in np.atleast_1d(K)])
        return float(out[0]) if np.ndim(K) == 0 else out

    def reference_price(self):
        """price of the continuous model"""
        v0, kappa, theta, xi, rho = self.parameters
        return heston_price(self.S0, self.K, self.r, v0, kappa, theta, xi, rho, self.T, self.kind)

    def quantum_price(self, method='iae', cap_tolerance=1e-3, **estimation):
        """price by amplitude estimation; the payoffs are capped where that changes the price by less than cap_tolerance
        (relative), `cap_error` is this bias"""
        capped, bias = cap_values(self.probabilities, self.payoffs, cap_tolerance)
        r = quantum_expectation(self.probabilities, capped, method=method, **estimation)
        return {'price': self.discount*r['estimate'], 'exact_discrete': self.exact_price(),
                'reference': self.reference_price(), 'error_bound': self.discount*r['error_bound'],
                'oracle_calls': r['oracle_calls'], 'qubits': self.qubits,
                'cap_error': self.discount*bias}

    def classical_price(self, n_samples, seed=None):
        r = classical_expectation(self.probabilities, self.payoffs, n_samples, seed)
        return {'price': self.discount*r['estimate'], 'stderr': self.discount*r['stderr'], 'samples': n_samples}
