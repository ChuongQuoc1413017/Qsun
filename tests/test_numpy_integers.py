# -*- coding: utf-8 -*-
"""
Created on Friday Dec 25, 2026

Arguments given as NumPy integers: 2**n must not overflow (np.int32 is also the default integer in the browser, Qsun Online)
"""
import math
import numpy as np
import pytest
from Qsun.Qperformance.Qanalysis import query_complexity

@pytest.mark.parametrize('kind', [np.int32, np.int64])
@pytest.mark.parametrize('n', [5, 31, 40, 63, 70])
def test_query_complexity(kind, n):
    for name in ('grover', 'deutsch_jozsa', 'bernstein_vazirani'):
        assert query_complexity(name, n=kind(n)) == query_complexity(name, n=n)
    assert query_complexity('deutsch_jozsa', n=kind(n))['classical'] == 2**(n - 1) + 1

def test_grover_iterations():
    """the number of iterations is the best one of all the values up to the first maximum"""
    for N in list(range(1, 130)) + [1000, 4096, 10**5]:
        for marked in {1, 2, 3, N//4, N//2, N//2 + 1, 3*N//4, N - 1, N}:
            if 1 <= marked <= N:
                theta = math.asin(math.sqrt(marked/N))
                best = max(range(int(math.pi/(4*theta)) + 2), key=lambda k: (math.sin((2*k + 1)*theta)**2, -k))
                assert query_complexity('grover', N=N, marked=marked)['quantum'] == best
    assert query_complexity('grover', n=70)['quantum'] == pytest.approx(math.pi/4*2**35, rel=1e-9)
