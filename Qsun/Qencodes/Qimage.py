# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Quantum images: 2^k pixels (row by row, padded with zeros), position register |i> = the first k qubits
    QPIE_encode: sum_i p_i |i> / ||p||                               k qubits, the norm is lost
    FRQI_encode: 2^(-k/2) sum_i |i> (cos t_i |0> + sin t_i |1>)      k + 1 qubits, t_i = (pi/2) p_i, p in [0, 1]
                 one uniformly controlled RY: 2^k RY + 2^k CNOT; compression: the smallest rotations are dropped
    NEQR_encode: 2^(-k/2) sum_i |i> |p_i>                            k + bits qubits, exact gray levels 0 .. 2^bits - 1
    *_decode   : image from the probabilities of all the qubits (exact) or from counts / shots
    The number of shots for an error e per pixel grows as 2^k/e^2 (FRQI), and as 2^k k for every NEQR pixel to be seen: reading
    the full image back removes any advantage in memory

References: P. Q. Le, F. Dong, K. Hirota, Quantum Inf. Process. 10, 63 (2011) (FRQI); Y. Zhang et al., Quantum Inf. Process.
            12, 2833 (2013) (NEQR); X.-W. Yao et al., Phys. Rev. X 7, 031041 (2017) (QPIE); M. G. Amankwah et al., Sci. Rep.
            12, 7712 (2022) (compression of the FRQI circuit)
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H
from Qsun.Qbackend import is_jax, is_tracer
from Qsun.Qencodes.Qstandard import _xp
from Qsun.Qencodes.Qstate_loading import Mottonen_encode, uniformly_controlled_rotation

def _pixels(image):
    if is_jax(image):
        xp, p = _xp(image), image.reshape(-1)
        k = max(int(np.ceil(np.log2(len(p)))), 1)
        return xp.concatenate([p, xp.zeros(2**k - len(p), p.dtype)]), k
    p = np.asarray(image, dtype=float).reshape(-1)
    if len(p) == 0 or not np.all(np.isfinite(p)):
        raise ValueError("the image must have finite pixels")
    k = max(int(np.ceil(np.log2(len(p)))), 1)
    return np.concatenate([p, np.zeros(2**k - len(p))]), k

def _probabilities(probabilities, size):
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(p) % size or p.sum() <= 0:
        raise ValueError("probabilities (or counts) of all the basis states are needed")
    return p/p.sum()

def QPIE_encode(image):
    '''Encode the pixels into the amplitudes (exact circuit)'''
    return Mottonen_encode(_pixels(image)[0])

def QPIE_decode(probabilities, shape, norm=1.0):
    """non-negative image; norm: Euclidean norm of the original pixels"""
    p = _probabilities(probabilities, 2)
    return norm*np.sqrt(p[:int(np.prod(shape))]).reshape(shape)

def FRQI_encode(image, threshold=0.0):
    '''Encode the pixels, in [0, 1], into the angle of one color qubit; threshold: rotations below it are dropped'''
    p, k = _pixels(image)
    if not is_tracer(p) and (p.min() < 0 or p.max() > 1):
        raise ValueError("the pixels must be between 0 and 1")
    circuit = Qubit(k + 1)
    for q in range(k):
        H(circuit, q)
    uniformly_controlled_rotation(circuit, 'Y', list(range(k)), k, np.pi*p, threshold)
    return circuit

def FRQI_decode(probabilities, shape):
    """image from the probabilities or counts of the 2^(k + 1) basis states (NaN for a pixel never measured)"""
    p = _probabilities(probabilities, 2).reshape(-1, 2)[:int(np.prod(shape))]
    total = p.sum(axis=1)
    ones = np.divide(p[:, 1], total, out=np.full(len(p), np.nan), where=total > 0)
    return (2/np.pi*np.arcsin(np.sqrt(ones))).reshape(shape)

def NEQR_encode(image, bits=8):
    '''Encode the gray levels, integers in 0 .. 2^bits - 1, into the basis states of a color register'''
    p, k = _pixels(image)
    levels = p.astype(np.int64)
    if np.any(levels != p) or levels.min() < 0 or levels.max() >= 2**bits:
        raise ValueError(f"the pixels must be integers between 0 and {2**bits - 1}")
    circuit = Qubit(k + bits)
    for q in range(k):
        H(circuit, q)
    for b in range(bits):                                    # RY(pi)|0> = |1>: one uniformly controlled RY per bit plane
        plane = (levels >> (bits - 1 - b)) & 1
        if plane.any():
            uniformly_controlled_rotation(circuit, 'Y', list(range(k)), k + b, np.pi*plane, 1e-12)
    return circuit

def NEQR_decode(probabilities, shape, bits=8):
    """most probable gray level of every pixel (-1 for a pixel never measured)"""
    p = _probabilities(probabilities, 2**bits).reshape(-1, 2**bits)[:int(np.prod(shape))]
    return np.where(p.sum(axis=1) > 0, p.argmax(axis=1), -1).reshape(shape)
