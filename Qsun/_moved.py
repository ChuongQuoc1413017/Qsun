# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Old import paths of the sub-packages that moved into Qsun.Qapplications and Qsun.Qperformance
    import Qsun.Qalgorithms.Qgrover   gives the module Qsun.Qapplications.Qalgorithms.Qgrover (the same object, so its
    classes and its global settings exist only once) and a DeprecationWarning
"""
import importlib
import importlib.util
import sys
import warnings
from importlib.machinery import ModuleSpec

MOVED = {**{name: f'Qsun.Qapplications.{name}' for name in ('Qalgorithms', 'Qoptimization', 'Qml', 'Qfinance')},
         **{name: f'Qsun.Qperformance.{name}' for name in ('Qanalysis', 'Qverify', 'Qdata')}}

class _MovedFinder:
    """meta path finder and loader: old name -> module with the new name"""
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        parts = fullname.split('.')
        if len(parts) < 2 or parts[0] != 'Qsun' or parts[1] not in MOVED:
            return None
        new = '.'.join([MOVED[parts[1]]] + parts[2:])
        try:
            if importlib.util.find_spec(new) is None:
                return None
        except ModuleNotFoundError:
            return None
        if len(parts) == 2:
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
