# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Qsun.Qapplications: applications of quantum algorithms
    Qalgorithms   : textbook and advanced algorithms (QFT, QPE, Grover, Shor, Quantum Monte Carlo, HHL, QSP, QSVT)
    Qoptimization : VQE, QAOA, QUBO, Grover Adaptive Search, quantum annealing, quantum walks
    Qml           : quantum kernels, QSVC, QNN, QPCA, quantum reservoir computing
    Qfinance      : option pricing, portfolio optimization, market risk, credit risk

    from Qsun.Qapplications.Qalgorithms import shor
    from Qsun.Qapplications import Qml             # a sub-package is loaded when it is first used
"""
from importlib import import_module

__all__ = ['Qalgorithms', 'Qoptimization', 'Qml', 'Qfinance']

def __getattr__(name):
    if name in __all__:
        return import_module(f'{__name__}.{name}')
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__():
    return sorted(set(globals()) | set(__all__))
