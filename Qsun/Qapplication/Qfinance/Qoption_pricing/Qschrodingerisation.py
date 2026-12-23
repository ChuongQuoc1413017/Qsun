# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Option pricing with the Fokker-Planck equation as a Hamiltonian simulation (Schroedingerisation)
    density p(x, t) of the log-price x = ln S with volatility sigma(S):
        dp/dt = -d/dx[(r - sigma^2/2) p] + 1/2 d^2/dx^2[sigma^2 p]  ->  dp/dt = A p   (central differences, periodic grid)
    A = H1 + i H2 (Hermitian parts) is not anti-Hermitian, so the evolution is not unitary. With an auxiliary variable xi,
        v(xi, t) = psi(xi) p(t),  psi(xi) = e^{-xi} for xi >= 0   =>   dv/dt = -H1 dv/dxi + i H2 v
    and, after a quantum Fourier transform in xi (dv/dxi -> i eta v), every mode evolves with a Hermitian Hamiltonian:
        i dv/dt = (eta H1 - H2) v                              (unitary on n + n_xi qubits)
    a measurement of xi in the region xi >= max(0, largest eigenvalue of H1) T gives a state proportional to p(T)
    price = exp(-rT) sum_x p(x, T) payoff(exp x): an overlap, estimated by a swap test
    here the unitaries are applied exactly (matrix exponentials of the 2^n x 2^n blocks): no Trotter error. `density` can be
    compared with `density_classical` (matrix exponential of A), and with Black-Scholes when sigma is constant; time O(2^{n_xi} 8^n): use n_qubits <= 6
    Updated on Wednesday Dec 23, 2026: the grid covers the drift (r - sigma^2/2) T, and for a local volatility it is widened
        until the density is negligible at its ends (or the lowest price is far below the strike), with no flow through them. Before, the density could cross an end of the periodic grid (0.14 instead
        of 18.13 for r = 0.1, sigma = 0.02, T = 2)
    a large volatility needs a finer grid of xi, because the payoff amplifies the small errors of the density: `quantum_price`
        halves xi_step (one more qubit) until the price agrees with the discretized equation, and warns when it cannot
        (added on Wednesday Dec 23, 2026). The grid itself can be too coarse for a large sigma^2 T: `quantum_price` warns too
    the overlap is small for a density much narrower than the payoff, so the swap test needs many runs

References: N. Guseynov et al., arXiv:2511.04942 (2025) (local volatility, forward equation, swap test);
            S. Jin, N. Liu, Y. Yu, Phys. Rev. Lett. 133, 230602 (2024) (Schroedingerisation);
            N. Guseynov et al., arXiv:2605.26610 (2026) (several assets, Heston)
"""
import warnings
import numpy as np
from Qsun.Qapplication.Qfinance.Qdistributions import check_positive
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qeuropean import black_scholes, payoff

def _expm(A):
    """matrix exponential by scaling and squaring of a Taylor series"""
    s = max(0, int(np.ceil(np.log2(max(np.linalg.norm(A, 1), 1e-300)))) + 1)
    B = A/2**s
    out, term = np.eye(len(A), dtype=B.dtype), np.eye(len(A), dtype=B.dtype)
    for k in range(1, 20):
        term = term @ B/k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out

def _warped_phase(xi):
    """psi(xi): e^{-xi} for xi >= 0, a polynomial on [-1, 0] with two continuous derivatives, 0 below -1"""
    rows, value = [], [0, 0, 0, 1, -1, 1]
    for t in (-1.0, 0.0):
        rows += [[t**k for k in range(6)], [k*t**(k - 1) if k else 0 for k in range(6)],
                 [k*(k - 1)*t**(k - 2) if k > 1 else 0 for k in range(6)]]
    c = np.linalg.solve(np.array(rows, dtype=float), np.array(value, dtype=float))
    return np.where(xi >= 0, np.exp(-np.clip(xi, 0, 700)), np.where(xi > -1, np.polyval(c[::-1], np.clip(xi, -1, 0)), 0.0))

class SchrodingerisedOption:
    def __init__(self, S0, K, r, sigma, T, kind='call', n_qubits=6, n_std=5, xi_step=0.1):
        """sigma: constant volatility or a function sigma(S) (local volatility); n_qubits: log-price register;
        xi_step: grid step of the auxiliary variable (its number of qubits follows from the fastest mode)"""
        check_positive(S0=S0, K=K, sigma=sigma(S0) if callable(sigma) else sigma, T=T)
        self.S0, self.K, self.r, self.sigma, self.T, self.kind = S0, K, r, sigma, T, kind
        self.n_qubits, self.xi_step = n_qubits, xi_step
        N = 2**n_qubits
        vol = float(sigma(S0)) if callable(sigma) else sigma
        width = n_std*vol*np.sqrt(T) + abs(r - vol**2/2)*T
        if callable(sigma):
            width = self._local_volatility_width(width)
        self.dx, self.log_prices, self.generator = self._grid(width, N)
        self.prices = np.exp(self.log_prices)
        self.payoffs = payoff(self.prices, K, kind)
        self.discount = float(np.exp(-r*T))
        self._result = None

    def _grid(self, width, N):
        """(step, log-prices, generator) on N points of [ln S0 - width, ln S0 + width)"""
        dx = 2*width/N
        x = np.log(self.S0) + dx*(np.arange(N) - N//2)                                       # S0 is a grid point
        # below 2 % of S0 and K the price no longer matters: the volatility is frozen (it can grow without limit there)
        floor = 0.02*min(self.S0, self.K)
        vol = np.array([float(self.sigma(max(s, floor))) for s in np.exp(x)]) if callable(self.sigma) else \
            np.full(N, float(self.sigma))
        shift = np.roll(np.eye(N), 1, axis=0)                                                 # |j> -> |j + 1>
        first = (shift.T - shift)/(2*dx)
        second = (shift + shift.T - 2*np.eye(N))/dx**2
        generator = -first*(self.r - vol**2/2) + second*(vol**2/2)                            # acts on p: d/dx (drift p)
        if callable(self.sigma):                             # reflecting ends: no jump from the lowest to the highest price
            generator[0, -1] = generator[-1, 0] = 0.0
            generator[[0, -1], [0, -1]] -= generator[:, [0, -1]].sum(axis=0)
        return dx, x, generator

    def _local_volatility_width(self, width, N=64, tol=1e-4, growth=1.2):
        """widen the grid until the density on 1/16 of the points at each end is below tol (the volatility can be much larger
        away from S0 than at S0); the lower end does not matter once its prices are below 2 % of S0 and K"""
        for _ in range(40):
            _, x, generator = self._grid(width, N)
            if not np.all(np.isfinite(generator)):           # the volatility is not defined so far from S0
                return width/growth
            p = np.abs(_expm(generator*self.T)[:, N//2])
            low = 0.0 if np.exp(x[N//16]) < 0.02*min(self.S0, self.K) else p[:N//16].sum()
            if low + p[-(N//16):].sum() < tol*p.sum():
                break
            width *= growth
        return width

    def density_classical(self):
        """p(x, T) from the matrix exponential of the same discretized equation"""
        return _expm(self.generator*self.T)[:, len(self.prices)//2]

    def evolve(self, xi_step=None):
        """dict: density p(x, T), success_probability of the measurement of xi, xi_qubits; xi_step: default self.xi_step"""
        if xi_step is None and self._result is not None:
            return self._result
        step = self.xi_step if xi_step is None else xi_step
        A, N, T = self.generator, len(self.prices), self.T
        H1, H2 = (A + A.T)/2, (A - A.T)/2j
        speeds = np.linalg.eigvalsh(H1)
        start = max(speeds[-1], 0.0)*T                       # beyond the right-moving part of the wave
        # the left-moving part must not come back on the periodic grid, and the window must fit on the right
        length = max(max(-speeds[0], 0.0)*T + start + 24.0, 2*start + 28.0)
        n_xi = int(np.ceil(np.log2(length/step)))
        if n_xi + self.n_qubits > 23:
            raise MemoryError(f"the evolution needs {n_xi + self.n_qubits} qubits: use fewer n_qubits, or a smaller volatility or T")
        M = 2**n_xi
        xi = step*(np.arange(M) - M//2)
        psi = _warped_phase(xi)
        eta = 2*np.pi*np.fft.fftfreq(M, d=step)
        weight = np.fft.fft(psi)                             # QFT of the auxiliary register
        initial = np.zeros(N, dtype=complex)
        initial[N//2] = 1.0
        v = np.empty((M, N), dtype=complex)
        block = max(1, 2**22//N**2)
        for i in range(0, M, block):
            e = eta[i:i + block]
            w, V = np.linalg.eigh(e[:, None, None]*H1 - H2)
            c = np.einsum('mji,j->mi', V.conj(), initial)
            v[i:i + block] = np.einsum('mji,mi->mj', V, np.exp(-1j*w*T)*c)
        v = np.fft.ifft(v*weight[:, None], axis=0)
        window = (xi >= start) & (xi <= start + 6.0)
        e = np.exp(-xi[window])
        density = np.real(e @ v[window])/float(e @ e)        # every xi of the window holds e^{-xi} p(T)
        success = float(np.sum(np.abs(v[window])**2)/np.sum(np.abs(psi)**2))
        result = {'density': density, 'success_probability': success, 'xi_qubits': n_xi}
        if xi_step is None:
            self._result = result
        return result

    def _refined(self, tolerance=2e-3, halvings=3):
        """evolve with the largest step of xi (self.xi_step/2^k) for which the price is right within the tolerance"""
        exact = self.exact_price()/self.discount
        scale = max(abs(exact), 1e-3*self.S0 if self.kind != 'digital' else 1e-3)
        best, error = None, np.inf
        for k in range(halvings + 1):
            try:
                r = self.evolve(None if k == 0 else self.xi_step/2**k)
            except MemoryError:
                if best is None:
                    raise
                break
            new = abs(float(r['density'] @ self.payoffs) - exact)/scale
            previous = error
            if new < error:
                best, error = r, new
            if error < tolerance:
                return best
            if error > 1 or k and new > previous/2:             # the signal exp(-lambda T) is lost: a finer grid does not help
                break
        warnings.warn(f"the density of the quantum evolution is not accurate enough: relative error {error:.2g} of the price. "
                      "The volatility or the maturity is too large for this method: compare with 'exact_discrete'",
                      RuntimeWarning, stacklevel=3)
        return best

    def exact_price(self):
        """price of the discretized equation, solved classically"""
        return self.discount*float(self.density_classical() @ self.payoffs)

    def black_scholes_price(self):
        if callable(self.sigma):
            raise ValueError("there is no Black-Scholes formula for a local volatility")
        return black_scholes(self.S0, self.K, self.r, self.sigma, self.T, self.kind)

    def quantum_price(self, shots=None, seed=None):
        """price from the overlap of the states |p(T)> and |payoff>: exact, or estimated by a swap test with `shots` runs
        (P(0) = (1 + |overlap|^2)/2; the norms of p and of the payoff are known classically here)"""
        r = self._refined()
        if not callable(self.sigma):
            reference, grid = self.black_scholes_price(), self.exact_price()
            if abs(grid - reference) > 0.05*max(abs(reference), 0.01*self.S0 if self.kind != 'digital' else 0.01):
                warnings.warn(f"the grid of 2^{self.n_qubits} prices is too coarse for this volatility and maturity: {grid:.4g} instead "
                              f"of {reference:.4g} (Black-Scholes). Use more n_qubits", RuntimeWarning, stacklevel=2)
        p, g = r['density'], self.payoffs
        norm = float(np.linalg.norm(p)*np.linalg.norm(g))
        square = min(float((p @ g)/norm)**2, 1.0) if norm > 0 else 0.0
        out = {'exact_discrete': self.exact_price(), 'success_probability': r['success_probability'],
               'qubits': self.n_qubits + r['xi_qubits']}
        if shots is not None:
            zeros = np.random.default_rng(seed).binomial(shots, (1 + square)/2)
            estimate = max(2*zeros/shots - 1, 0.0)
            half = np.sqrt(estimate)
            error = np.sqrt(max(1 - square**2, 0.0)/shots)
            out['stderr'] = float(self.discount*norm*error/(2*max(half, np.sqrt(error))))
            square = estimate
        out['price'] = self.discount*norm*float(np.sqrt(square))
        return out
