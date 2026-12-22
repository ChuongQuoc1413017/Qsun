# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Quantum data encoding: from a classical sample to a quantum state
    Qstandard         : amplitude, qubit (angle), dense and unit encodings, feature maps with trainable parameters, ZZ map
                        (before: the module Qsun/Qencodes.py; the import path is the same)
    Qstate_loading    : amplitude encoding with gates: exact, sparse, matrix product states, Fourier series, trained circuits
    Qtensor_loading   : matrix product states for many qubits: smooth functions, tensors, loading circuits without 2^n numbers
    Qfeature_maps     : basis states, general Pauli feature maps, Heisenberg evolution
    Qimage            : quantum images (QPIE, FRQI with compression, NEQR)
    Qreuploading      : data re-uploading with fixed, exponential, ternary or trainable frequencies, Fourier spectrum
    Qencoding_metrics : cost and concentration of an encoding
"""
from Qsun.Qencodes.Qstandard import *
from Qsun.Qencodes.Qstandard import _array, _xp
from Qsun.Qencodes.Qstate_loading import (ClusterEncoder, Fourier_encode, MPS_encode, Mottonen_encode, Sparse_encode,
                                          Superposition_encode, Variational_encode, encoding_fidelity, load_vector,
                                          uniformly_controlled_rotation)
from Qsun.Qencodes.Qtensor_loading import MPSLoader, function_tensors, mps_overlap, vector_tensors
from Qsun.Qencodes.Qfeature_maps import Basis_encode, Heisenberg_encode, Pauli_encode, pauli_rotation
from Qsun.Qencodes.Qimage import FRQI_decode, FRQI_encode, NEQR_decode, NEQR_encode, QPIE_decode, QPIE_encode
from Qsun.Qencodes.Qreuploading import (ReuploadingRegressor, accessible_frequencies, encoding_scales,
                                        fourier_coefficients)
from Qsun.Qencodes.Qencoding_metrics import encoding_concentration, encoding_cost, encoding_states
