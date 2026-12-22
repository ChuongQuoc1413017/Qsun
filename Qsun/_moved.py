# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Old import paths of the sub-packages that moved into Qsun.Qapplication and Qsun.Qperformance, or were renamed
    import Qsun.Qalgorithms.Qgrover   gives the module Qsun.Qapplication.Qalgorithm.Qgrover (the same object, so its
    classes and its global settings exist only once) and a DeprecationWarning
"""
import importlib
import importlib.util
import sys
import warnings
from importlib.machinery import ModuleSpec

# the last entry is the name Python asks for in: from Qsun.Qapplications import Qalgorithms
MOVED = {**{f'Qsun.{name}': f'Qsun.Qapplication.{name}' for name in ('Qoptimization', 'Qml', 'Qfinance')},
         **{f'Qsun.{name}': f'Qsun.Qperformance.{name}' for name in ('Qanalysis', 'Qverify', 'Qdata')},
         'Qsun.Qalgorithms': 'Qsun.Qapplication.Qalgorithm',
         'Qsun.Qapplications': 'Qsun.Qapplication',
         'Qsun.Qapplications.Qalgorithms': 'Qsun.Qapplication.Qalgorithm',
         'Qsun.Qapplication.Qalgorithms': 'Qsun.Qapplication.Qalgorithm'}

def new_name(fullname):
    """new name of a module, or None when it did not move (the longest old path that matches decides)"""
    parts = fullname.split('.')
    for k in range(min(len(parts), 3), 1, -1):
        new = MOVED.get('.'.join(parts[:k]))
        if new is not None:
            return '.'.join([new] + parts[k:])
    return None

class _MovedFinder:
    """meta path finder and loader: old name -> module with the new name"""
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        new = new_name(fullname)
        if new is None:
            return None
        try:
            if importlib.util.find_spec(new) is None:
                return None
        except ModuleNotFoundError:
            return None
        if fullname in MOVED:
            warnings.warn(f"{fullname} has moved to {new}", DeprecationWarning, stacklevel=2)
        return ModuleSpec(fullname, _MovedFinder, origin=new)

    @staticmethod
    def create_module(spec):
        module = importlib.import_module(spec.origin)
        spec.loader_state = module.__spec__                # the import system writes the old spec on the module
        return module

    @staticmethod
    def exec_module(module):
        module.__spec__ = module.__spec__.loader_state     # already executed under its new name

def install():
    if _MovedFinder not in sys.meta_path:
        # first: the file finder would load Qsun.Qalgorithms.Qgrover from the new folder as a second, different module
        sys.meta_path.insert(0, _MovedFinder)
