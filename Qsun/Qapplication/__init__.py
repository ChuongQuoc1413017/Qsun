# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Qsun.Qapplication: applications of quantum algorithms
    Qalgorithm    : textbook and advanced algorithms (QFT, QPE, Grover, Shor, Quantum Monte Carlo, HHL, QSP, QSVT)
    Qoptimization : VQE, QAOA, QUBO, Grover Adaptive Search, quantum annealing, quantum walks
    Qml           : quantum kernels, QSVC, QNN, QPCA, quantum reservoir computing
    Qfinance      : option pricing, portfolio optimization, market risk, credit risk
    Qphysics      : partial differential equations, many-body dynamics, open systems, gauge theories   [Dec 22, 2026]

    from Qsun.Qapplication.Qalgorithm import shor
    from Qsun.Qapplication import Qml             # a sub-package is loaded when it is first used
"""
from importlib import import_module

__all__ = ['Qalgorithm', 'Qoptimization', 'Qml', 'Qfinance', 'Qphysics']

def __getattr__(name):
    if name in __all__:
        return import_module(f'{__name__}.{name}')
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__():
    return sorted(set(globals()) | set(__all__))
