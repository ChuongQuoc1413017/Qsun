# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Structure of the package: Qsun.Qapplication, Qsun.Qperformance and the old import paths
"""
import importlib
import os
import pickle
import pkgutil
import subprocess
import sys
import pytest
from Qsun._moved import MOVED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _run(code, *options):
    """run code in a new interpreter"""
    return subprocess.run([sys.executable, *options, '-c', code], capture_output=True, text=True, cwd=ROOT)

def _modules(name):
    package = importlib.import_module(name)
    return [name] + [m.name for m in pkgutil.walk_packages(package.__path__, name + '.')]

def test_new_structure():
    from Qsun import Qapplication, Qperformance
    assert set(Qapplication.__all__) == {'Qalgorithm', 'Qoptimization', 'Qml', 'Qfinance', 'Qphysics'} <= set(dir(Qapplication))
    assert set(Qperformance.__all__) == {'Qanalysis', 'Qverify', 'Qdata'} <= set(dir(Qperformance))
    assert Qapplication.Qalgorithm.shor(15, seed=1) == (3, 5)
    for package in (Qapplication, Qperformance):
        with pytest.raises(AttributeError):
            package.Qnothing
    for old, new in MOVED.items():
        assert not os.path.exists(os.path.join(ROOT, *old.split('.'), '__init__.py'))
        assert importlib.import_module(new).__name__ == new

@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_every_old_path_is_the_same_module():
    count = 0
    for old, new in MOVED.items():
        for name in _modules(new):
            module = importlib.import_module(name)
            spec = module.__spec__
            alias = importlib.import_module(name.replace(new, old, 1))
            assert alias is module and module.__name__ == name
            assert module.__spec__ is spec and spec.name == name          # the old name leaves no trace
            count += 1
    assert count > 50
    from Qsun import Qdata, Qverify
    from Qsun.Qalgorithms import QFT
    import Qsun.Qml.Qsvm as svm
    assert QFT is importlib.import_module('Qsun.Qapplication.Qalgorithm').QFT
    from Qsun.Qapplications import Qalgorithms, Qml
    from Qsun.Qapplications.Qalgorithms.Qshor import shor
    assert Qalgorithms.__name__ == 'Qsun.Qapplication.Qalgorithm' and Qalgorithms.shor is shor
    assert Qml.__name__ == 'Qsun.Qapplication.Qml'
    assert Qdata.__name__ == 'Qsun.Qperformance.Qdata' and Qverify.circuit_equivalence and svm.QSVC

def test_old_paths_in_a_new_interpreter():
    code = "from Qsun.Qalgorithms.Qgrover import grover; from Qsun import Qdata; print(grover.__module__, Qdata.__name__)"
    result = _run(code, '-W', 'always')
    assert result.stdout.split() == ['Qsun.Qapplication.Qalgorithm.Qgrover', 'Qsun.Qperformance.Qdata'], result.stderr
    assert 'Qsun.Qalgorithms has moved to Qsun.Qapplication.Qalgorithm' in result.stderr
    assert 'Qsun.Qdata has moved to Qsun.Qperformance.Qdata' in result.stderr
    for missing in ('Qsun.Qalgorithms.Qnothing', 'Qsun.Qapplications.Qnothing', 'Qsun.Qnothing', 'Qsun.Qdata.Classical.Qnothing'):
        assert 'ModuleNotFoundError' in _run(f'import {missing}').stderr

def test_the_package_itself_uses_the_new_paths():
    code = ("import importlib, pkgutil, Qsun\n"
            "for m in pkgutil.walk_packages(Qsun.__path__, 'Qsun.'):\n"
            "    try: importlib.import_module(m.name)\n"
            "    except ModuleNotFoundError as error:\n"
            "        if error.name not in ('jax', 'numba', 'cupy'): raise\n"       # optional backends
            "from Qsun.Qsimulator import Circuit, simulate\n"
            "from Qsun.Qcompiler import compile_circuit\n"
            "c = Circuit(3).H(0).CNOT(0, 1).T(2)\n"
            "simulate(c, optimize=True); compile_circuit(c, level=3); c.to_wavefunction(); print('ok')")
    result = _run(code, '-W', 'error::DeprecationWarning')
    assert result.stdout.strip() == 'ok', result.stderr
    light = _run("import sys, Qsun, Qsun.Qapplication, Qsun.Qperformance; print(len([m for m in sys.modules if 'Q' in m]))")
    assert int(light.stdout) <= 4                           # the sub-packages are loaded only when they are used

@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_objects_pickled_with_the_old_paths():
    from Qsun.Qperformance.Qverify import VerificationResult
    data = pickle.dumps(VerificationResult(True, 'exact', 1.0), protocol=0)
    old = data.replace(b'Qsun.Qperformance.Qverify', b'Qsun.Qverify')
    assert old != data and isinstance(pickle.loads(old), VerificationResult)
