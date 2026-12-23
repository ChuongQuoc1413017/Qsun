# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Hyperbolic equations as Hamiltonian simulation (no post-selection, the norm of the state is a conserved quantity)
    AdvectionEquation : du/dt = -c . grad u, central differences:  H = -i c (S - S^dag)/(2 dx) in every direction
    WaveEquation      : d^2u/dt^2 = c^2 laplacian u as a first-order system for w = (du/dt, c D_1 u, ..., c D_d u):
                        dw/dt = -i H w,  H = i c sum_k |k><0| x D_k + h.c.,  D_k = (S_k - 1)/dx  (staggered grid)
                        ||w||^2 dx^d/2 is the energy; d + 1 fields need ceil(log2(d + 1)) more qubits
    MaxwellEquation   : TM mode in two dimensions (units with epsilon = mu = 1) on the Yee grid
                        dEz/dt = dHy/dx - dHx/dy,  dHx/dt = -dEz/dy,  dHy/dt = dEz/dx   (same H as the 2D wave equation)
    The space grid has N = 2^n points per direction (n qubits, error O(dx^2)); the circuits are product formulas made of n or
    n + 2 rotations per derivative, so a step costs O(n^2) CNOT instead of O(2^n) operations. Reading all the values of u
    from the state, or loading any initial condition, does not keep this advantage: measure a few quantities (energy
    in a region, overlaps)

References: P. C. S. Costa, S. Jordan, A. Ostrander, Phys. Rev. A 99, 012323 (2019) (wave equation);
            Y. Sato et al., Phys. Rev. Research 6, 033246 (2024) (circuits)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import CNOT, RY
from Qsun.Qsimulator import Circuit
from Qsun.Qencodes import encoding_cost, load_vector
from Qsun.Qapplication.Qphysics.Qpde.Qtransitions import TransitionHamiltonian

def grid_registers(n_qubits, length):
    """(numbers of qubits, lengths, grid steps, one register of qubits per direction)"""
    n = [int(n_qubits)] if np.ndim(n_qubits) == 0 else [int(k) for k in n_qubits]
    if min(n) < 1:
        raise ValueError("at least one qubit per direction is needed")
    L = [float(x) for x in np.broadcast_to(length, len(n))]
    if min(L) <= 0:
        raise ValueError("the length must be positive")
    start = np.concatenate([[0], np.cumsum(n)])
    return n, L, [x/2**k for x, k in zip(L, n)], [list(range(start[i], start[i + 1])) for i in range(len(n))]

def start_circuit(vector, load=False):
    """circuit in the normalized state; load=True: with gates from |0...0>, otherwise the amplitudes are given"""
    vector = np.asarray(vector, dtype=complex)
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("the initial state is zero")
    if not load:
        return Wavefunction(None, vector/norm), 1.0
    n = int(np.log2(len(vector)))
    zero = np.zeros(2**n, dtype=complex)
    zero[0] = 1.0
    circuit = Wavefunction(None, zero)
    load_vector(circuit, range(n), vector.real if np.all(vector.imag == 0) else vector)
    k = int(np.argmax(np.abs(vector)))                       # load_vector: up to a global phase
    phase = vector[k]/abs(vector[k])*abs(circuit.amplitude[k])/circuit.amplitude[k]
    return circuit, complex(phase)

def unload(circuit, qubits, sample):
    """inverse of load_vector for a real sample (the qubits end in |0> if they were in the state of the sample)"""
    qubits = list(qubits)
    forward = Circuit(len(qubits))
    load_vector(forward, range(len(qubits)), np.asarray(sample, dtype=float))        # RY and CNOT gates only
    for entry in reversed(forward.visual):
        if entry[-1] == 'CX':
            CNOT(circuit, qubits[entry[0]], qubits[entry[1]])
        else:
            RY(circuit, qubits[entry[0]], -entry[2])

class _GridEquation:
    """d-dimensional periodic grid; the sub-classes set self.hamiltonian"""
    def __init__(self, n_qubits, length=1.0):
        self.n, self.length, self.dx, self.registers = grid_registers(n_qubits, length)
        self.dim, self.shape, self.offset = len(self.n), tuple(2**k for k in self.n), 0.0

    def grid(self):
        """coordinates of the points (one array per direction, shape of the grid)"""
        axes = [(np.arange(N) + self.offset)*h for N, h in zip(self.shape, self.dx)]
        return axes[0] if self.dim == 1 else np.meshgrid(*axes, indexing='ij')

    def _field(self, values):
        values = np.asarray(values(*np.atleast_2d(self.grid()) if self.dim == 1 else self.grid())
                            if callable(values) else values)
        values = np.array(np.broadcast_to(values, self.shape))
        if not np.all(np.isfinite(values)):
            raise ValueError("the values on the grid must be finite")
        return values

    def _run(self, state, t, n_steps, order, load):
        """state at time t: exact evolution of the discretized equation (n_steps=None) or circuit"""
        if n_steps is None:
            return self.hamiltonian.evolve(state, t), None
        norm = np.linalg.norm(state)
        circuit, phase = start_circuit(state, load)
        self.hamiltonian.evolution_circuit(circuit, t, n_steps, order)
        return np.array(circuit.amplitude)*phase*norm, circuit

    def step_cost(self, order=2):
        """gates and CNOT of one time step (from the gate log: no state vector, many qubits are possible)"""
        circuit = Circuit(self.hamiltonian.qubit_num)
        self.hamiltonian.evolution_circuit(circuit, 0.1/self.hamiltonian.norm_bound(), 1, order)
        return encoding_cost(circuit)

class AdvectionEquation(_GridEquation):
    def __init__(self, n_qubits, speed=1.0, length=1.0):
        """n_qubits: number, or one number per direction; speed: number, or one per direction"""
        super().__init__(n_qubits, length)
        self.speed = [float(c) for c in np.broadcast_to(speed, self.dim)]
        self.hamiltonian = TransitionHamiltonian(sum(self.n))
        for c, h, register in zip(self.speed, self.dx, self.registers):
            self.hamiltonian.add_shift(-1j*c/(2*h), register)

    def solve(self, u0, t, n_steps=None, order=2, load=False):
        """dict: u at time t, circuit (None if n_steps=None: no time discretization), qubits"""
        u0 = self._field(u0)
        u, circuit = self._run(u0.ravel(), t, n_steps, order, load)
        u = u.reshape(self.shape)
        return {'u': u if np.iscomplexobj(u0) else u.real, 'circuit': circuit, 'qubits': sum(self.n)}

class WaveEquation(_GridEquation):
    def __init__(self, n_qubits, speed=1.0, length=1.0, boundary='periodic'):
        """boundary: 'periodic', or 'mixed': du/dx = 0 at x = 0 (free end) and u = 0 at x = L (fixed end)"""
        super().__init__(n_qubits, length)
        if boundary not in ('periodic', 'mixed'):
            raise ValueError("boundary must be 'periodic' or 'mixed'")
        if boundary == 'mixed':                              # the free end is halfway between two points: error O(dx^2)
            self.offset, self.dx = 0.5, [x/(N + 0.5) for x, N in zip(self.length, self.shape)]
        self.speed, self.boundary = float(speed), boundary
        if self.speed <= 0:
            raise ValueError("the speed must be positive")
        self.n_fields = int(np.ceil(np.log2(self.dim + 1)))
        m = self.n_fields
        self.hamiltonian = TransitionHamiltonian(m + sum(self.n))
        zero, fields = '0'*m, list(range(m))
        for k, (h, register) in enumerate(zip(self.dx, self.registers)):
            code, g = format(k + 1, f'0{m}b'), 1j*self.speed/h
            self.hamiltonian.add_shift(g, [q + m for q in register], boundary == 'periodic', (fields, code, zero))
            self.hamiltonian.add(-g, fields, code, zero)

    def _difference(self, u, k):
        """D_k u = (u(x + dx_k) - u(x))/dx_k"""
        shifted = np.roll(u, -1, axis=k)
        if self.boundary == 'mixed':
            np.moveaxis(shifted, k, 0)[-1] = 0
        return (shifted - u)/self.dx[k]

    def _integrate(self, gradient, mean):
        """u from D_k u and its mean value"""
        if self.boundary == 'mixed':                         # u = 0 at the fixed end
            return -np.flip(np.cumsum(np.flip(gradient[0], 0), 0), 0)*self.dx[0]
        symbols = [np.exp(2j*np.pi*np.fft.fftfreq(N)) - 1 for N in self.shape]
        symbols = [s.reshape([-1 if i == k else 1 for i in range(self.dim)])/self.dx[k] for k, s in enumerate(symbols)]
        total = sum(np.abs(s)**2 for s in symbols)
        total = np.where(total == 0, 1.0, total)
        u = sum(np.conj(s)*np.fft.fftn(g) for s, g in zip(symbols, gradient))/total
        u.flat[0] = mean*u.size
        u = np.fft.ifftn(u)
        return u if any(np.iscomplexobj(g) for g in gradient) else u.real

    def state(self, u0, v0=0.0):
        """w = (du/dt, c D_1 u, ..., c D_d u, 0, ...)"""
        u0, v0 = self._field(u0), self._field(v0)
        fields = [v0] + [self.speed*self._difference(u0, k) for k in range(self.dim)]
        return np.concatenate([f.ravel() for f in fields] + [np.zeros((2**self.n_fields - self.dim - 1)*u0.size)])

    def solve(self, u0, v0, t, n_steps=None, order=2, load=False):
        """dict: u and v = du/dt at time t, energy density, energy, circuit (None if n_steps=None), qubits"""
        w0 = self.state(u0, v0)
        w, circuit = self._run(w0, t, n_steps, order, load)
        w = (w if np.iscomplexobj(w0) else w.real).reshape((2**self.n_fields,) + self.shape)      # complex data are kept
        mean = np.mean(self._field(u0)) + t*np.mean(self._field(v0))
        density = np.sum(np.abs(w)**2, axis=0)/2
        return {'u': self._integrate(w[1:self.dim + 1]/self.speed, mean), 'v': w[0], 'energy_density': density,
                'energy': float(density.sum()*np.prod(self.dx)), 'circuit': circuit, 'qubits': self.hamiltonian.qubit_num}

class MaxwellEquation(WaveEquation):
    """TM mode on a periodic 2D domain: Ez on the points, Hy at x + dx/2, Hx at y + dy/2"""
    def __init__(self, n_qubits, length=1.0):
        super().__init__(n_qubits, 1.0, length)
        if self.dim != 2:
            raise ValueError("the TM mode needs two directions: n_qubits = (n_x, n_y)")

    def solve(self, Ez, Hx=0.0, Hy=0.0, t=1.0, n_steps=None, order=2, load=False):
        """dict: Ez, Hx, Hy at time t, energy density (Ez^2 + Hx^2 + Hy^2)/2, energy, circuit, qubits
        the discrete divergence of H is conserved"""
        Ez, Hx, Hy = self._field(Ez), self._field(Hx), self._field(Hy)
        w0 = np.concatenate([Ez.ravel(), Hy.ravel(), -Hx.ravel(), np.zeros(Ez.size)])
        w, circuit = self._run(w0, t, n_steps, order, load)
        w = (w if np.iscomplexobj(w0) else w.real).reshape((4,) + self.shape)
        density = np.sum(np.abs(w)**2, axis=0)/2
        return {'Ez': w[0], 'Hx': -w[2], 'Hy': w[1], 'energy_density': density,
                'energy': float(density.sum()*np.prod(self.dx)), 'circuit': circuit, 'qubits': self.hamiltonian.qubit_num}

    def divergence(self, Hx, Hy):
        """discrete dHx/dx + dHy/dy"""
        return self._difference(np.asarray(Hx), 0) + self._difference(np.asarray(Hy), 1)
