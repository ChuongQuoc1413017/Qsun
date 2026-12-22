# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Poisson equation -laplacian u = f in one or several dimensions (electrostatics, pressure, stationary heat)
    'fourier': the quantum Fourier transform diagonalizes the Laplacian: |f> -> sum_k f_k |k>, a rotation of an ancilla by
               2 arcsin(lambda_min/lambda_k), inverse transform; the ancilla is measured in |1>
               success probability = sum_k |f_k|^2 (lambda_min/lambda_k)^2 / ||f||^2
               here the rotation uses a table (2^n CNOT); on a device arithmetic circuits compute lambda_k in poly(n) gates
    'qsvt'   : quantum singular value transformation with a polynomial close to 1/x, any matrix: its degree grows
               with the condition number, O(N^2): small grids only
    boundary: 'periodic' (mean of f = 0, the solution with mean 0) or 'dirichlet' (u = 0 on the boundary: odd extension of f
    to a periodic grid, one more qubit per direction)

References: Y. Cao, A. Papageorgiou, I. Petras, J. Traub, S. Kais, New J. Phys. 15, 013021 (2013);
            A. M. Childs, J.-P. Liu, A. Ostrander, Quantum 5, 574 (2021) (high precision, spectral method)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qencodes import load_vector, uniformly_controlled_rotation
from Qsun.Qapplication.Qalgorithm.Qfourier import IQFT, QFT
from Qsun.Qapplication.Qalgorithm.Qsvt import qsvt_linear_solver
from Qsun.Qapplication.Qphysics.Qpde.Qwave_equations import grid_registers

class PoissonEquation:
    def __init__(self, n_qubits, length=1.0, boundary='periodic', scheme='finite_difference'):
        """grid x_j = j L/2^n (with 'dirichlet', j = 0 and j = 2^n are on the boundary);
        scheme: 'finite_difference' (error O(dx^2)) or 'spectral' (exact derivative of the interpolating plane waves)"""
        if boundary not in ('periodic', 'dirichlet') or scheme not in ('finite_difference', 'spectral'):
            raise ValueError("boundary: 'periodic' or 'dirichlet'; scheme: 'finite_difference' or 'spectral'")
        self.n, self.length, self.dx, _ = grid_registers(n_qubits, length)
        self.dim, self.boundary, self.scheme = len(self.n), boundary, scheme
        self.shape = tuple(2**k for k in self.n)

    def grid(self):
        axes = [np.arange(N)*h for N, h in zip(self.shape, self.dx)]
        return axes[0] if self.dim == 1 else np.meshgrid(*axes, indexing='ij')

    def _source(self, f):
        x = self.grid()
        if callable(f):
            f = f(x) if self.dim == 1 else f(*x)
        f = np.array(np.broadcast_to(np.asarray(f, dtype=float), self.shape))
        if self.boundary == 'periodic':
            if abs(f.mean()) > 1e-8*np.abs(f).max():
                raise ValueError("a periodic problem needs a source with mean value 0")
            return f - f.mean()
        for k in range(self.dim):                            # f(-x) = -f(x), the values on the boundary are not used
            np.moveaxis(f, k, 0)[0] = 0
        return f

    def eigenvalues(self, shape):
        out = np.zeros(shape)
        for k, (N, h) in enumerate(zip(shape, self.dx)):
            theta = 2*np.pi*np.fft.fftfreq(N)
            value = (theta/h)**2 if self.scheme == 'spectral' else 2*(1 - np.cos(theta))/h**2
            out = out + value.reshape([-1 if i == k else 1 for i in range(self.dim)])
        return out

    def _extend(self, f):
        if self.boundary == 'dirichlet':
            for k in range(self.dim):
                f = np.concatenate([f, -np.roll(np.flip(f, k), 1, axis=k)], axis=k)
        return f

    def matrix(self):
        """finite-difference matrix of -laplacian on the unknowns (without the boundary points for 'dirichlet')"""
        parts = []
        for N, h in zip(self.shape, self.dx):
            M = N if self.boundary == 'periodic' else N - 1
            A = 2*np.eye(M) - np.eye(M, k=1) - np.eye(M, k=-1)
            if self.boundary == 'periodic':
                A[0, -1] -= 1
                A[-1, 0] -= 1
            parts.append(A/h**2)
        total = np.zeros((1, 1))
        for A in parts:
            total = np.kron(total, np.eye(len(A))) + np.kron(np.eye(len(total)), A)
        return total

    def classical(self, f):
        """solution of the same discretized equation by a fast Fourier transform"""
        g = self._extend(self._source(f))
        w = self.eigenvalues(g.shape)
        w.flat[0] = 1.0
        g = np.fft.fftn(g)
        g.flat[0] = 0
        return np.fft.ifftn(g/w).real[tuple(slice(N) for N in self.shape)]

    def solve(self, f, method='fourier', epsilon=1e-2):
        """dict: u, success_probability, qubits, circuit ('fourier'), degree ('qsvt', epsilon: accuracy of the polynomial)"""
        f = self._source(f)
        if not np.any(f):
            raise ValueError("the source is zero")
        if method == 'qsvt':
            if self.boundary != 'dirichlet' or self.scheme != 'finite_difference':
                raise ValueError("'qsvt' needs an invertible matrix: boundary='dirichlet', scheme='finite_difference'")
            inner = tuple(slice(1, None) for _ in self.shape)
            r = qsvt_linear_solver(self.matrix(), f[inner].ravel(), epsilon=epsilon)
            u = np.zeros(self.shape)
            u[inner] = r['x'].real.reshape(u[inner].shape)
            return {'u': u, 'success_probability': r['success'], 'qubits': r['qubits'], 'degree': r['degree'],
                    'kappa': r['kappa']}
        if method != 'fourier':
            raise ValueError("method must be 'fourier' or 'qsvt'")
        g = self._extend(f)
        n = [int(np.log2(N)) for N in g.shape]
        start = np.concatenate([[0], np.cumsum(n)])
        registers, total = [list(range(start[i], start[i + 1])) for i in range(self.dim)], int(start[-1])
        zero = np.zeros(2**(total + 1), dtype=complex)
        zero[0] = 1
        circuit = Wavefunction(None, zero)                   # system register, then the ancilla
        load_vector(circuit, range(total), g.ravel())
        for register in registers:
            IQFT(circuit, register)
        w = self.eigenvalues(g.shape).ravel()
        smallest = np.min(w[1:])
        ratio = np.concatenate([[0.0], smallest/w[1:]])
        uniformly_controlled_rotation(circuit, 'Y', list(range(total)), total, 2*np.arcsin(ratio))
        for register in registers:
            QFT(circuit, register)
        out = np.array(circuit.amplitude).reshape(-1, 2)[:, 1]
        success = float(np.sum(np.abs(out)**2))
        u = out.reshape(g.shape)[tuple(slice(N) for N in self.shape)]*np.linalg.norm(g)/smallest
        return {'u': u.real, 'success_probability': success, 'qubits': total + 1, 'circuit': circuit}
