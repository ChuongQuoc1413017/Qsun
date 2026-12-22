# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Qsun.Qperformance: how good a circuit, an algorithm or a dataset is, and whether the result is correct
    Qanalysis : quantum resources (entanglement, coherence, magic), circuit cost, complexity, Lie algebras
    Qverify   : exact and statistical verification of states, circuits, channels and algorithms, benchmarking
    Qdata     : complexity of classical and quantum data

    from Qsun.Qperformance.Qverify import circuit_equivalence
    from Qsun.Qperformance import Qdata            # a sub-package is loaded when it is first used
"""
from importlib import import_module

__all__ = ['Qanalysis', 'Qverify', 'Qdata']

def __getattr__(name):
    if name in __all__:
        return import_module(f'{__name__}.{name}')
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__():
    return sorted(set(globals()) | set(__all__))
