# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Greeks with the quantum gradient algorithm: all the sensitivities of a price from one measurement
    register of n qubits per parameter in a uniform superposition of points d in a small cube of edge l around x0
    phase oracle  |d> -> exp(2 pi i (N/l) f_m(d)) |d>,  N = 2^n, with the 2m-point central difference
        f_m(d) = sum_{j=1..m} a_j [f(x0 + j d) - f(x0 - j d)] ~ grad f . d,   a_j = (-1)^{j+1} (m!)^2/(j (m+j)! (m-j)!)
    an inverse quantum Fourier transform of every register gives N df/dx_i (mod N) with high probability
    N/l phase queries for all the k Greeks, instead of k separate estimations; f must satisfy |df/dx_i| < 1/2
    on a device the phase oracle is made of amplitude-encoded prices (block encoding); here the phases are exact

References: N. Stamatopoulos, G. Mazzola, S. Woerner, W. J. Zeng, Quantum 6, 770 (2022);
            A. Gilyen, S. Arunachalam, N. Wiebe, SODA 2019, 1425 (2019); S. P. Jordan, Phys. Rev. Lett. 95, 050501 (2005)
"""
from math import factorial
import numpy as np
from statistics import NormalDist
from Qsun.Qwave import Wavefunction
from Qsun.Qapplication.Qalgorithm.Qfourier import IQFT
from Qsun.Qapplication.Qfinance.Qdistributions import _interval_masses

def central_difference_coefficients(order):
    """a_1, ..., a_m of the 2m-point central difference"""
    m = order
    return np.array([(-1)**(j + 1)*factorial(m)**2/(j*factorial(m + j)*factorial(m - j)) for j in range(1, m + 1)])

def quantum_gradient(f, x0, n_qubits=5, edge=0.1, order=2, shots=100, seed=None):
    """gradient of f at x0
    f: vectorized function of an array (points, k) with |df/dx_i| < 1/2;  n_qubits: per parameter (resolution 2^-n)
    return dict: gradient (median of the shots), distribution (list: probabilities of the 2^n outcomes of every register,
    outcome m = derivative m/2^n, m from -N/2 to N/2 - 1), phase_queries, qubits"""
    x0 = np.asarray(x0, dtype=float)
    k, N = len(x0), 2**n_qubits
    if k*n_qubits > 22:
        raise ValueError("at most 22 qubits (parameters * n_qubits)")
    index = np.indices((N,)*k).reshape(k, -1).T
    d = edge*(index - (N - 1)/2)/N
    phase = np.zeros(len(d))
    for j, a in enumerate(central_difference_coefficients(order), start=1):
        phase += a*(np.asarray(f(x0 + j*d)) - np.asarray(f(x0 - j*d)))
    circuit = Wavefunction(None, np.exp(2j*np.pi*N/edge*phase)/np.sqrt(len(d)))
    for i in range(k):
        IQFT(circuit, list(range(i*n_qubits, (i + 1)*n_qubits)))
    joint = np.abs(np.asarray(circuit.amplitude)).reshape((N,)*k)**2
    signed = (np.arange(N) + N//2) % N - N//2
    rng = np.random.default_rng(seed)
    samples = np.stack(np.unravel_index(rng.choice(N**k, shots, p=joint.reshape(-1)/joint.sum()), (N,)*k), axis=1)
    marginals = [joint.sum(axis=tuple(a for a in range(k) if a != i)) for i in range(k)]
    return {'gradient': np.median(signed[samples], axis=0)/N, 'distribution': [np.fft.fftshift(p) for p in marginals],
            'phase_queries': int(np.ceil(N/edge*2*np.abs(central_difference_coefficients(order)).sum())),
            'qubits': k*n_qubits}

def black_scholes_greeks(S0, K, r, sigma, T, kind='call'):
    """closed-form delta, vega and rho of a European call or put"""
    normal = NormalDist()
    d1 = (np.log(S0/K) + (r + sigma**2/2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    sign = {'call': 1, 'put': -1}[kind]
    return {'delta': float(sign*normal.cdf(sign*d1)), 'vega': float(S0*np.sqrt(T)*normal.pdf(d1)),
            'rho': float(sign*K*T*np.exp(-r*T)*normal.cdf(sign*d2))}

def quantum_greeks(S0, K, r, sigma, T, kind='call', n_qubits=6, edge=0.1, order=2, price_qubits=7, shots=100, seed=None):
    """delta, vega and rho of a European option from one quantum gradient (3 n_qubits qubits)
    parameters: ln S0, sigma, r;  the price is the expectation over a normal variable on 2^price_qubits points, smoothed
    over its cells, and it is divided by a bound of the derivatives so that they fit in (-1/2, 1/2)
    edge: at most sigma/order is used, so that the difference formula stays at positive volatilities (Updated on Wednesday
    Dec 23, 2026: vega was wrong for sigma below 0.05: 13.8 instead of 39.9 for 0.02); a smaller edge needs more queries
    Updated on Wednesday Dec 23, 2026: |rho| <= K T exp(-rT), which is larger than K T for a negative rate (wrong sign before)"""
    if kind not in ('call', 'put'):
        raise ValueError("kind must be 'call' or 'put'")
    z = np.linspace(-5, 5, 2**price_qubits)
    p = _interval_masses(z, NormalDist().cdf)
    sign, edge = 1 if kind == 'call' else -1, min(edge, sigma/order)
    # Updated on Wednesday Dec 23, 2026: with 2 or 3 qubits the largest derivative was rounded to N/2, which is read as -N/2
    bound = max(2.2, 2/(1 - 1.5/2**n_qubits))*max(S0, 0.4*S0*np.sqrt(T), K*T*max(1.0, np.exp(-r*T)))
    def price(x):
        x = np.atleast_2d(x)
        out = np.empty(len(x))
        for i in range(0, len(x), 2**14):
            s0, vol, rate = (x[i:i + 2**14, [a]] for a in range(3))
            S = np.exp(s0 + (rate - vol**2/2)*T + vol*np.sqrt(T)*z)
            out[i:i + 2**14] = np.exp(-rate[:, 0]*T)*(np.maximum(sign*(S - K), 0) @ p)
        return out/bound
    result = quantum_gradient(price, [np.log(S0), sigma, r], n_qubits, edge, order, shots, seed)
    g = result['gradient']*bound
    resolution = bound/2**n_qubits
    return {'delta': float(g[0]/S0), 'vega': float(g[1]), 'rho': float(g[2]),
            'resolution': {'delta': resolution/S0, 'vega': resolution, 'rho': resolution},
            'exact': black_scholes_greeks(S0, K, r, sigma, T, kind), 'phase_queries': result['phase_queries'],
            'qubits': result['qubits']}
