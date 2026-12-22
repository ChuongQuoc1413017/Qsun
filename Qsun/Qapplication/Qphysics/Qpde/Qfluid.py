# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Fluid models
    BurgersEquation  : du/dt + u du/dx = nu d^2u/dx^2, nonlinear, but quantum evolutions are linear; two ways out
        'carleman'   : the products y = (u, u x u, ..., u^{x K}) obey a linear system
                       dy/dt = A y + (terms of degree K + 1, dropped)
                       A couples u^{x j} with F1 (diffusion) to itself and with F2 (-d(u^2/2)/dx) to u^{x (j + 1)}
                       proved to converge when R = ||u0|| ||F2||/|lambda_1(F1)| < 1 (weak nonlinearity);
                       often also for larger R and short times. The state has N + ... + N^K amplitudes: K log2 N + 1 qubits
        'cole_hopf'  : u = -2 nu (dphi/dx)/phi turns the equation into the heat equation for phi (exact, any nonlinearity),
                       but phi can vary over many orders of magnitude, exp(max|int u|/(2 nu)), for a small viscosity
    LatticeBoltzmann : advection-diffusion of a density by particles that jump on a grid (D1Q3 or D2Q5 model, relaxation time 1)
                       density(x, t + 1) = sum_a w_a (1 + 3 e_a . c) density(x - e_a, t)
                       one step = linear combination of shifts: prepare sqrt(weights) on 2 or 3 qubits, controlled shifts,
                       unprepare, measure 0; success probability = ||density(t + 1)||^2/||density(t)||^2
                       velocity c and diffusivity 1/6 - c_k^2/2 (+ transport between directions) in units of the grid
    Limits: a review of Carleman methods for lattice Boltzmann finds no quantum advantage at high Reynolds numbers
    (arXiv:2511.13072); reading the whole field from the state is as expensive as solving the equation classically

References: J.-P. Liu et al., Proc. Natl. Acad. Sci. 118, e2026805118 (2021) (Carleman linearization, Burgers equation);
            L. Budinski, Quantum Inf. Process. 20, 57 (2021) (quantum lattice Boltzmann method);
            C. Sanavio, S. Succi, AVS Quantum Sci. 6, 023802 (2024) (Carleman lattice Boltzmann)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import Permutation, X
from Qsun.Qencodes import load_vector
from Qsun.Qapplication.Qphysics.Qproduct_formulas import evolve_exact
from Qsun.Qapplication.Qphysics.Qpde.Qdiffusion import HeatEquation
from Qsun.Qapplication.Qphysics.Qpde.Qlchs import LCHS
from Qsun.Qapplication.Qphysics.Qpde.Qwave_equations import grid_registers, unload

class BurgersEquation:
    def __init__(self, n_qubits, viscosity, length=1.0, boundary='dirichlet'):
        """boundary: 'dirichlet' (u = 0 at both ends, 2^n interior points) or 'periodic'"""
        if boundary not in ('dirichlet', 'periodic') or viscosity <= 0:
            raise ValueError("boundary: 'dirichlet' or 'periodic'; the viscosity must be positive")
        self.n, self.N, self.nu = n_qubits, 2**n_qubits, float(viscosity)
        self.length, self.boundary = float(length), boundary
        periodic = boundary == 'periodic'
        self.dx = self.length/(self.N if periodic else self.N + 1)
        self.x = self.dx*(np.arange(self.N) + (0 if periodic else 1))
        up, down = np.eye(self.N, k=1), np.eye(self.N, k=-1)
        if periodic:
            up[-1, 0] += 1
            down[0, -1] += 1
        self.F1 = self.nu*(up + down - 2*np.eye(self.N))/self.dx**2
        self.D = -(up - down)/(4*self.dx)                    # F2 (u x u) = D u^2

    def _field(self, u0):
        u0 = np.array(np.broadcast_to(np.asarray(u0(self.x) if callable(u0) else u0, dtype=float), self.N))
        if not np.any(u0):
            raise ValueError("the initial velocity is zero")
        return u0

    def nonlinearity(self, u0):
        """R = ||u0|| ||F2||/|lambda_1|, lambda_1: slowest decay rate of the diffusion (infinite for 'periodic')"""
        slowest = -np.linalg.eigvalsh(self.F1)[-1]
        if self.boundary == 'periodic':
            return float('inf')
        return float(np.linalg.norm(self._field(u0))*np.linalg.norm(self.D, 2)/slowest)

    def classical(self, u0, t, tol=1e-3):
        """solution of the discretized nonlinear equation (Runge-Kutta 4, stable time step)"""
        u = self._field(u0)
        rate = 4*self.nu/self.dx**2 + np.max(np.abs(u))/self.dx
        steps = max(20, int(np.ceil(t*rate/min(1.0, tol**0.25*3))))
        f, dt = lambda v: self.F1 @ v + self.D @ v**2, t/steps
        for _ in range(steps):
            a = f(u)
            b = f(u + dt/2*a)
            c = f(u + dt/2*b)
            u = u + dt/6*(a + 2*b + 2*c + f(u + dt*c))
        return u

    def _carleman_apply(self, y, order, scale):
        """A y for y = concatenation of the tensors (u/scale)^{x j}, j = 1..order"""
        N, out, start = self.N, [], 0
        blocks = []
        for j in range(1, order + 1):
            blocks.append(y[start:start + N**j].reshape([N]*j))
            start += N**j
        for j in range(1, order + 1):
            total = 0
            for axis in range(j):
                total = total + np.moveaxis(np.tensordot(self.F1, blocks[j - 1], axes=(1, axis)), 0, axis)
                if j < order:                                # F2 acts on the diagonal of the factors axis, axis + 1
                    square = np.diagonal(blocks[j], axis1=axis, axis2=axis + 1)          # the index is moved to the end
                    total = total + scale*np.moveaxis(np.tensordot(self.D, square, axes=(1, j - 1)), 0, axis)
            out.append(np.asarray(total).ravel())
        return np.concatenate(out)

    def carleman_matrix(self, order, scale=1.0):
        size = sum(self.N**j for j in range(1, order + 1))
        if size > 5000:
            raise ValueError("the Carleman matrix is too large")
        return np.array([self._carleman_apply(e, order, scale) for e in np.eye(size)]).T

    def solve(self, u0, t, method='carleman', order=3, quantum=True, epsilon=1e-3, n_steps=None):
        """dict: u at time t, success_probability, qubits
        method : 'carleman' (order = K; the variables are divided by ||u0||), or 'cole_hopf' (periodic, mean of u0 = 0)
        quantum: True: LCHS for the linear system; False: classical solution of the same linear system (truncation error only)
        n_steps: 'cole_hopf' only: number of time steps of the circuit (default: exact unitaries)"""
        u0 = self._field(u0)
        if method == 'cole_hopf':
            return self._cole_hopf(u0, t, quantum, epsilon, n_steps)
        if method != 'carleman' or order < 1:
            raise ValueError("method must be 'carleman' or 'cole_hopf', order >= 1")
        scale = float(np.linalg.norm(u0))
        y, block = [], np.array([1.0])
        for _ in range(order):
            block = np.kron(block, u0/scale)
            y.append(block)
        y = np.concatenate(y)
        qubits = int(np.ceil(np.log2(len(y))))
        if not quantum:
            bound = order*(np.linalg.norm(self.F1, 2) + scale*np.linalg.norm(self.D, 2))
            y = evolve_exact(lambda v: 1j*self._carleman_apply(v, order, scale), y, t, bound).real
            return {'u': y[:self.N]*scale, 'success_probability': None, 'qubits': qubits}
        if len(y) > 600:
            raise ValueError("LCHS simulation: at most 600 variables; use fewer points, a smaller order or quantum=False")
        r = LCHS.from_generator(self.carleman_matrix(order, scale), epsilon=epsilon).solve(y, t)
        y = r['u'].real
        first = float(np.sum(y[:self.N]**2)/np.sum(y**2))    # the block u is also selected by a measurement
        return {'u': y[:self.N]*scale, 'success_probability': r['success_probability']*first, 'qubits': r['qubits']}

    def _cole_hopf(self, u0, t, quantum, epsilon, n_steps):
        if self.boundary != 'periodic' or abs(u0.mean()) > 1e-8*np.max(np.abs(u0)):
            raise ValueError("'cole_hopf' needs boundary='periodic' and an initial velocity with mean value 0")
        k = 2*np.pi*np.fft.fftfreq(self.N, d=self.dx)
        k[self.N//2] = 0
        safe = np.where(k == 0, 1.0, k)
        primitive = np.fft.ifft(np.where(k == 0, 0.0, np.fft.fft(u0)/(1j*safe))).real
        phi0 = np.exp(-(primitive - primitive.min())/(2*self.nu))
        heat = HeatEquation(self.n, self.nu, self.length, epsilon=epsilon)
        r = {'u': heat.classical(phi0, t), 'success_probability': None, 'qubits': self.n} if not quantum else \
            heat.solve(phi0, t, n_steps)
        phi = r['u']
        if np.min(phi) <= 0:
            raise ValueError("phi is not positive: use a smaller epsilon (or a larger viscosity)")
        u = -2*self.nu*np.fft.ifft(1j*k*np.fft.fft(phi)).real/phi
        return {'u': u, 'success_probability': r['success_probability'], 'qubits': r['qubits']}

class LatticeBoltzmann:
    def __init__(self, n_qubits, velocity=0.0):
        """n_qubits: one number (D1Q3) or two (D2Q5); velocity: in grid cells per step, one number per direction, |c| <= 1/3"""
        self.n, _, _, self.registers = grid_registers(n_qubits, 1.0)
        self.dim, self.shape = len(self.n), tuple(2**k for k in self.n)
        if self.dim > 2:
            raise ValueError("one or two directions")
        self.velocity = [float(c) for c in np.broadcast_to(velocity, self.dim)]
        if max(abs(c) for c in self.velocity) > 1/3:
            raise ValueError("the velocity must be at most 1/3 (positive weights)")
        self.steps = [(0, 0)] + [(k, s) for k in range(self.dim) for s in (1, -1)]      # (direction, displacement)
        self.weights = np.array([1 - self.dim/3] + [(1 + 3*s*self.velocity[k])/6 for k, s in self.steps[1:]])
        self.ancillas = int(np.ceil(np.log2(len(self.weights))))

    def diffusivity(self):
        """second cumulant of one jump, divided by 2 (matrix, units of the grid)"""
        c = np.array(self.velocity)
        return np.eye(self.dim)/6 - np.outer(c, c)/2

    def classical(self, density, n_steps):
        density = np.array(np.broadcast_to(np.asarray(density, dtype=float), self.shape))
        for _ in range(n_steps):
            density = sum(w*np.roll(density, s, axis=k) for w, (k, s) in zip(self.weights, self.steps))
        return density

    def solve(self, density, n_steps):
        """dict: density after n_steps, success_probability (of all the measurements), qubits, circuit (last step)"""
        density = np.array(np.broadcast_to(np.asarray(density, dtype=float), self.shape))
        m, n, norm = self.ancillas, sum(self.n), np.linalg.norm(density)
        if norm == 0:
            raise ValueError("the density is zero")
        amplitudes = np.zeros(2**m)
        amplitudes[:len(self.weights)] = np.sqrt(self.weights)
        system, success, circuit = density.ravel()/norm, 1.0, None
        for _ in range(n_steps):
            start = np.zeros(2**(m + n), dtype=complex)
            start[:2**n] = system
            circuit = Wavefunction(None, start)
            load_vector(circuit, range(m), amplitudes)
            for a, (k, s) in enumerate(self.steps):
                if s == 0:
                    continue
                zeros = [q for q in range(m) if not (a >> (m - 1 - q)) & 1]
                for q in zeros:
                    X(circuit, q)
                N = self.shape[k]
                Permutation(circuit, [q + m for q in self.registers[k]], (np.arange(N) + s) % N, controls=list(range(m)))
                for q in zeros:
                    X(circuit, q)
            unload(circuit, range(m), amplitudes)
            system = np.array(circuit.amplitude[:2**n])
            p = float(np.sum(np.abs(system)**2))
            success, system = success*p, system/np.sqrt(p)
        return {'u': (system*norm*np.sqrt(success)).real.reshape(self.shape), 'success_probability': success,
                'qubits': m + n, 'circuit': circuit}
