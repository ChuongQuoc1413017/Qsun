# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Schroedinger equation in real space (first quantization): i hbar dpsi/dt = [-hbar^2/(2m) laplacian + V(x)] psi
    Strang splitting: exp(-i V dt/2) QFT^dag exp(-i p^2 dt/(2m)) QFT exp(-i V dt/2)             error O(dt^2)
    momentum p = 2 pi hbar k/L with k in two's complement: k = -2^{n-1} b_0 + sum_{j>0} 2^{n-1-j} b_j, so p^2 is a quadratic
    form of the bits: n Phase gates and n(n - 1)/2 CPhase gates per direction, exact
    the potential is one diagonal gate (any V); a quadratic V would also need O(n^2) gates
    Applications: tunnelling, scattering, harmonic oscillator, interference; periodic box with 2^n points per direction

References: S. Wiesner, arXiv:quant-ph/9603028 (1996); C. Zalka, Proc. R. Soc. A 454, 313 (1998);
            G. Benenti, G. Strini, Am. J. Phys. 76, 657 (2008)
"""
import numpy as np
from Qsun.Qgates import CPhase, Diagonal, Phase
from Qsun.Qapplication.Qalgorithm.Qfourier import IQFT, QFT
from Qsun.Qapplication.Qphysics.Qpde.Qwave_equations import grid_registers, start_circuit

class SchrodingerEquation:
    def __init__(self, potential, n_qubits, length, mass=1.0, hbar=1.0):
        """potential: function of the coordinates (x, or x, y, ...) or array; the box is [-L/2, L/2) in every direction"""
        self.n, self.length, self.dx, self.registers = grid_registers(n_qubits, length)
        self.mass, self.hbar, self.dim = float(mass), float(hbar), len(self.n)
        self.shape = tuple(2**k for k in self.n)
        self.x = [h*(np.arange(N) - N//2) for h, N in zip(self.dx, self.shape)]
        self.mesh = np.meshgrid(*self.x, indexing='ij')
        V = potential(*self.mesh) if callable(potential) else potential
        self.potential = np.array(np.broadcast_to(np.asarray(V, dtype=float), self.shape))
        k = [2*np.pi*np.fft.fftfreq(N, d=h) for N, h in zip(self.shape, self.dx)]
        self.kinetic = sum(p**2 for p in np.meshgrid(*k, indexing='ij'))*self.hbar**2/(2*self.mass)

    def wave_packet(self, center, momentum, width):
        """normalized Gaussian packet, standard deviation `width` of |psi|^2; numbers or one value per direction"""
        psi = np.ones(self.shape, dtype=complex)
        for x, c, p, s in zip(self.mesh, *(np.broadcast_to(v, self.dim) for v in (center, momentum, width))):
            psi = psi*np.exp(-(x - c)**2/(4*s**2) + 1j*p*x/self.hbar)
        return psi/np.linalg.norm(psi)

    def _kinetic_gates(self, circuit, dt):
        """exp(-i p^2 dt/(2 m hbar)), exact"""
        for register, L in zip(self.registers, self.length):
            n = len(register)
            weight = [-2.0**(n - 1)] + [2.0**(n - 1 - j) for j in range(1, n)]
            c = -dt*self.hbar*(2*np.pi/L)**2/(2*self.mass)
            for i in range(n):
                Phase(circuit, register[i], c*weight[i]**2)
                for j in range(i + 1, n):
                    CPhase(circuit, register[i], register[j], 2*c*weight[i]*weight[j])

    def solve(self, psi0, t, n_steps=100, load=False):
        """dict: psi at time t (normalized), circuit, qubits; psi0: array or function of the coordinates"""
        psi0 = np.asarray(psi0(*self.mesh) if callable(psi0) else psi0, dtype=complex)
        if psi0.shape != self.shape:
            raise ValueError(f"the wave function must have the shape {self.shape}")
        circuit, phase = start_circuit(psi0.ravel(), load)
        dt = t/n_steps
        half = np.exp(-0.5j*dt/self.hbar*self.potential.ravel())
        for step in range(n_steps):
            Diagonal(circuit, half if step == 0 else half**2)
            for register in self.registers:                  # |x> -> |p>: exp(-i p x), the inverse QFT
                IQFT(circuit, register)
            self._kinetic_gates(circuit, dt)
            for register in self.registers:
                QFT(circuit, register)
        Diagonal(circuit, half)
        psi = np.array(circuit.amplitude)*phase
        return {'psi': psi.reshape(self.shape), 'circuit': circuit, 'qubits': sum(self.n)}

    def energy(self, psi):
        """<H> of a normalized wave function"""
        psi = np.asarray(psi)
        phi = np.fft.fftn(psi)/np.sqrt(psi.size)
        return float(np.sum(self.kinetic*np.abs(phi)**2) + np.sum(self.potential*np.abs(psi)**2))

    def probability(self, psi, region):
        """probability of the region: function of the coordinates that returns True or False"""
        return float(np.sum(np.abs(psi)**2*region(*self.mesh)))

def barrier_transmission(energy, height, width, mass=1.0, hbar=1.0):
    """exact transmission of a plane wave through a rectangular barrier (0 < E, any height)"""
    E = np.asarray(energy, dtype=float)
    q = np.sqrt((2*mass*(E - height)/hbar**2).astype(complex))
    k = np.sqrt(2*mass*E/hbar**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(np.abs(q*width) < 1e-8, width, np.sin(q*width)/q)
    return 1/(1 + ((k**2 - q**2)**2*ratio**2/(4*k**2)).real)
