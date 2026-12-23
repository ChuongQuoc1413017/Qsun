# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Advection-diffusion-reaction equation on a periodic grid with LCHS
    du/dt = -c . grad u + nu laplacian u - r u          (c = 0, r = 0: heat equation)
    L = nu sum_k (2 - S_k - S_k^dag)/dx_k^2 + r,   H = -i sum_k c_k (S_k - S_k^dag)/(2 dx_k)      (see Qtransitions, Qlchs)
    LCHS needs log2(M) more qubits, M ~ K (||L|| T + x0)/pi nodes, and a post-selection of probability (||u(T)||/||u(0)||)^2 at
    most: small when the solution has decayed

References: D. An, J.-P. Liu, L. Lin, Phys. Rev. Lett. 131, 150603 (2023) (LCHS);
            J. Hu, S. Jin, N. Liu, L. Zhang, Quantum 8, 1563 (2024) (heat and advection circuits, Schroedingerisation)
"""
import numpy as np
from Qsun.Qapplication.Qphysics.Qpde.Qlchs import LCHS
from Qsun.Qapplication.Qphysics.Qpde.Qtransitions import TransitionHamiltonian
from Qsun.Qapplication.Qphysics.Qpde.Qwave_equations import _GridEquation

class AdvectionDiffusionEquation(_GridEquation):
    def __init__(self, n_qubits, diffusivity=1.0, speed=0.0, reaction=0.0, length=1.0, epsilon=1e-3, beta=0.7):
        """n_qubits, speed, length: one number, or one per direction; epsilon: error of the LCHS quadrature"""
        super().__init__(n_qubits, length)
        self.diffusivity, self.reaction = float(diffusivity), float(reaction)
        self.speed = [float(c) for c in np.broadcast_to(speed, self.dim)]
        if self.diffusivity < 0:
            raise ValueError("the diffusivity must be >= 0")
        n = sum(self.n)
        self.L, self.H = TransitionHamiltonian(n), TransitionHamiltonian(n)
        for c, h, register in zip(self.speed, self.dx, self.registers):
            self.L.add_shift(-self.diffusivity/h**2, register)
            self.H.add_shift(-1j*c/(2*h), register)
        self.L.add(sum(2*self.diffusivity/h**2 for h in self.dx) + self.reaction)
        self.lchs = LCHS(self.L, self.H if any(self.speed) else None, epsilon=epsilon, beta=beta)

    def symbol(self):
        """eigenvalues of -(L + i H): plane waves are the eigenvectors"""
        out = -self.reaction*np.ones(self.shape, dtype=complex)
        for k, (N, h, c) in enumerate(zip(self.shape, self.dx, self.speed)):
            theta = (2*np.pi*np.fft.fftfreq(N)).reshape([-1 if i == k else 1 for i in range(self.dim)])
            out = out - 2*self.diffusivity/h**2*(1 - np.cos(theta)) - 1j*c*np.sin(theta)/h
        return out

    def classical(self, u0, t):
        """solution of the same discretized equation by a fast Fourier transform"""
        u0 = self._field(u0)
        u = np.fft.ifftn(np.exp(self.symbol()*t)*np.fft.fftn(u0))
        return u if np.iscomplexobj(u0) else u.real          # Updated on Wednesday Dec 23, 2026: complex data are kept

    def solve(self, u0, t, n_steps=None, order=2, load=False):
        """dict: u at time t, success_probability, qubits, nodes, circuit (None if n_steps=None: exact unitaries)"""
        u0 = self._field(u0)
        out = self.lchs.solve(u0.ravel(), t, n_steps, order, load)
        out['u'] = out['u'].reshape(self.shape)
        out['u'] = out['u'] if np.iscomplexobj(u0) else out['u'].real
        return out

class HeatEquation(AdvectionDiffusionEquation):
    def __init__(self, n_qubits, diffusivity=1.0, length=1.0, epsilon=1e-3, beta=0.7):
        super().__init__(n_qubits, diffusivity, 0.0, 0.0, length, epsilon, beta)
