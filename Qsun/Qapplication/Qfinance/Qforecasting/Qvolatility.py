# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Realized-volatility forecasting with quantum reservoir computing
    realized volatility of a period: RV_t = sqrt(sum of the squared returns of the period)
    reservoir: n_input + n_hidden qubits with a fixed random Hamiltonian  H = sum_{i<j} J_ij X_i X_j + v sum_i Z_i,
        J_ij uniform in [0, v], evolution time tau = 1/v
    for the last k periods (k = memory): the features are encoded in fresh input qubits by RY rotations, the reservoir
        evolves by exp(-i H tau), and the input qubits are discarded (partial trace); the hidden qubits carry the memory
    after the last period the <Z_i> of all the qubits are the features of a ridge regression, the only trained part
    baseline: HAR model, a linear regression on the last value and on two longer averages (Corsi)
    forecasts are for ln RV, which is closer to normal and keeps RV positive

References: Q. Li, C. Mukhopadhyay, A. Bayat, A. Habibnia, Phys. Rev. Research 8, 023028 (2026), arXiv:2505.13933;
            F. Corsi, J. Financ. Econom. 7, 174 (2009) (HAR); A. J. Patton, J. Econom. 160, 246 (2011) (QLIKE)
"""
import numpy as np

def realized_volatility(returns, period=21):
    """RV of consecutive blocks of `period` returns (an incomplete last block is dropped)"""
    r = np.asarray(returns, dtype=float)
    n = len(r)//period
    return np.sqrt((r[:n*period].reshape(n, period)**2).sum(axis=1))

def simulate_volatility(n_periods=400, period=21, persistence=0.9, vol_of_vol=0.25, leverage=0.0, mean=0.04, seed=None):
    """returns of a log stochastic-volatility model: h_t = persistence h_{t-1} + vol_of_vol e_t (e_t lowered by the last
    return of the period when leverage > 0), daily volatility = mean/sqrt(period) exp(h_t); synthetic data
    mean: typical (median) volatility of a period; the average is larger, because exp(h_t) is log-normal"""
    rng = np.random.default_rng(seed)
    h, last, out = 0.0, 0.0, []
    for _ in range(n_periods):
        h = persistence*h + vol_of_vol*(rng.normal() - leverage*last)
        z = rng.normal(size=period)
        out.append(mean/np.sqrt(period)*np.exp(h)*z)
        last = z.sum()/np.sqrt(period)
    return np.concatenate(out)

def mse(actual, forecast):
    return float(np.mean((np.asarray(actual) - np.asarray(forecast))**2))

def qlike(actual, forecast):
    """mean of ln f^2 + (RV/f)^2: an under-forecast costs more than an over-forecast"""
    a, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.mean(np.log(f**2) + (a/f)**2))

def _lags(series, memory):
    """HAR regressors of every target t: last value, mean of the last 3 and mean of the last 12 periods; shape
    (targets, memory, 3) for the values known at t - memory, ..., t - 1; first target = memory + 11"""
    x = np.asarray(series, dtype=float)
    c = np.concatenate([[0.0], np.cumsum(x)])
    t = np.arange(12, len(x) + 1)                              # information available before period t
    known = np.stack([x[t - 1], (c[t] - c[t - 3])/3, (c[t] - c[t - 12])/12], axis=1)
    windows = len(known) - memory + 1
    return known[np.arange(windows)[:, None] + np.arange(memory)[None]], memory + 11

class _LogForecaster:
    """one-step forecasts of a positive series: features of ln RV, then a ridge regression"""
    memory = 1

    def _design(self, log_series):
        raise NotImplementedError

    def fit(self, series):
        """series: realized volatilities, at least memory + 13 periods"""
        y = np.log(np.asarray(series, dtype=float))
        if len(y) < self.memory + 13:
            raise ValueError(f"at least {self.memory + 13} periods are needed")
        self._prepare(y)
        F, first = self._design(y)
        F, target = F[:-1], y[first:]                          # the last row predicts the unknown next period
        self.mean_, self.std_ = F.mean(axis=0), np.maximum(F.std(axis=0), 1e-12)
        G = (F - self.mean_)/self.std_
        self.intercept_ = target.mean()
        self.coef_ = np.linalg.solve(G.T @ G + self.ridge*len(G)*np.eye(G.shape[1]), G.T @ (target - self.intercept_))
        return self

    def _prepare(self, y):
        pass

    def forecast(self, series):
        """one-step-ahead forecasts from `series`: (forecasts, first), forecasts[i] predicts period first + i with the
        periods before it only; the last one predicts the period after the end of the series"""
        F, first = self._design(np.log(np.asarray(series, dtype=float)))
        return np.exp(self.intercept_ + (F - self.mean_)/self.std_ @ self.coef_), first

    def evaluate(self, series, start):
        """dict(mse, qlike, forecasts) for the periods from `start` (out of sample when fitted on series[:start])"""
        f, first = self.forecast(series)
        if start < first:
            raise ValueError(f"start must be at least {first}")
        f, actual = f[start - first:-1], np.asarray(series, dtype=float)[start:]
        return {'mse': mse(actual, f), 'qlike': qlike(actual, f), 'forecasts': f}

class HARModel(_LogForecaster):
    def __init__(self, ridge=0.0):
        self.ridge = ridge

    def _design(self, y):
        x, first = _lags(y, 1)
        return x[:, 0], first

class VolatilityReservoir(_LogForecaster):
    def __init__(self, n_hidden=3, memory=3, field=1.0, ridge=1e-3, n_reservoirs=1, seed=0):
        """3 input qubits (last value, short and long averages of ln RV) + n_hidden qubits; memory: periods fed to the
        reservoir; n_reservoirs: independent random reservoirs whose outputs are joined"""
        if n_hidden < 1 or n_hidden > 6:
            raise ValueError("n_hidden must be between 1 and 6")
        self.n_input, self.n_hidden, self.memory, self.ridge = 3, n_hidden, memory, ridge
        n = self.n_input + n_hidden
        bits = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
        self.signs_ = 1 - 2*bits                               # eigenvalues of Z_i
        rng = np.random.default_rng(seed)
        self.unitaries_ = []
        index = np.arange(2**n)
        for _ in range(n_reservoirs):
            Hm = np.diag(field*self.signs_.sum(axis=1).astype(float))
            for i in range(n):
                for j in range(i + 1, n):
                    Hm[index ^ (1 << (n - 1 - i)) ^ (1 << (n - 1 - j)), index] += field*rng.random()
            w, V = np.linalg.eigh(Hm)
            self.unitaries_.append((V*np.exp(-1j*w/field)) @ V.T)

    def _prepare(self, y):
        x = _lags(y, 1)[0][:, 0]
        self.low_, self.high_ = x.min(axis=0), x.max(axis=0)

    def reservoir_features(self, angles):
        """<Z_i> of all the qubits for a batch of input sequences, angles of shape (batch, memory, 3)"""
        out = []
        for U in self.unitaries_:
            dh = 2**self.n_hidden
            rho = np.zeros((len(angles), dh, dh), dtype=complex)
            rho[:, 0, 0] = 1
            for t in range(angles.shape[1]):
                psi = np.ones((len(angles), 1))
                for q in range(self.n_input):
                    a = angles[:, t, q]/2
                    psi = np.einsum('bi,bj->bij', psi, np.stack([np.cos(a), np.sin(a)], axis=1)).reshape(len(angles), -1)
                W = np.einsum('xih,bi->bxh', U.reshape(len(U), -1, dh), psi)         # U |psi_input>, map of the hidden space
                joint = W @ rho @ W.conj().transpose(0, 2, 1)
                blocks = joint.reshape(len(angles), -1, dh, joint.shape[1]//dh, dh)
                rho = np.einsum('bihik->bhk', blocks)
            out.append(np.real(np.einsum('bxx->bx', joint)) @ self.signs_)
        return np.concatenate(out, axis=1)

    def _design(self, y):
        x, first = _lags(y, self.memory)
        scaled = (x - self.low_)/np.maximum(self.high_ - self.low_, 1e-12)
        return self.reservoir_features(np.pi*np.clip(scaled, -0.25, 1.25)), first
