# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026 (in Qwalk_optimization; separate module since Tuesday Dec 22, 2026)

Continuous-time quantum walks exp(-i t A) on the bitstrings: complete graph (Grover-like), hypercube, cycle

Reference: A. M. Childs, Phys. Rev. Lett. 102, 180501 (2009)
"""
import numpy as np
from Qsun.Qgates import RX, _amplitude
from Qsun.Qbackend import is_jax

def ctqw_complete(wavefunction, t, feasible=None):
    """exp(-i t |s_F><s_F|) with |s_F> the uniform superposition of the feasible states (all states if None)
    Updated on Wednesday Dec 09, 2026: a state listed twice in feasible was counted twice in the mean but updated
    once, so the walk was not unitary (the probabilities no longer summed to 1); the set is now made unique
    Updated on Wednesday Dec 23, 2026: also with JAX, and for a state given by a negative index and by a positive one"""
    amplitude = _amplitude(wavefunction)
    if feasible is not None:
        feasible, N = np.asarray(feasible, dtype=np.int64), len(amplitude)
        if np.any((feasible < -N) | (feasible >= N)):        # JAX does not check the indices
            raise IndexError(f"the feasible states must be between 0 and {N - 1}")
        feasible = np.unique(feasible % N)
    if is_jax(amplitude):                      # JAX arrays are immutable: store the new array
        import jax.numpy as jnp
        phase = jnp.exp(-1j*t) - 1                 # Updated on Wednesday Dec 09, 2026: t may be traced (jax.grad)
        if feasible is None:
            wavefunction.amplitude = amplitude + phase*amplitude.mean()
        else:
            wavefunction.amplitude = amplitude.at[feasible].add(phase*amplitude[feasible].mean())
    elif feasible is None:
        amplitude += (np.exp(-1j*t) - 1)*np.mean(amplitude)
    else:
        amplitude[feasible] += (np.exp(-1j*t) - 1)*np.mean(amplitude[feasible])

def ctqw_hypercube(wavefunction, t):
    """exp(-i t sum X_i): quantum walk on the hypercube of bitstrings"""
    for q in range(wavefunction.qubit_num):
        RX(wavefunction, q, 2*t)

def ctqw_cycle(wavefunction, t):
    """exp(-i t A_cycle), A_cycle = adjacency of the cycle 0-1-2-...-(N-1)-0, eigenvalues 2cos(2 pi k/N)"""
    amplitude = _amplitude(wavefunction)
    N = len(amplitude)
    eigenvalues = 2*np.cos(2*np.pi*np.arange(N)/N)
    if is_jax(amplitude):
        import jax.numpy as jnp
        wavefunction.amplitude = jnp.fft.ifft(jnp.exp(-1j*t*eigenvalues)*jnp.fft.fft(amplitude))
        return
    amplitude[...] = np.fft.ifft(np.exp(-1j*t*eigenvalues)*np.fft.fft(amplitude))
