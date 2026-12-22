# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tests of the data encodings of Qsun.Qencodes added on Dec 22, 2026 (exact references)
"""
import numpy as np
import pytest
import Qsun.Qencodes as Q
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, RY, Unitary
from Qsun.Qqasm import from_qasm

def _vector(n, seed, kind=float):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=2**n)
    return x + 1j*rng.normal(size=2**n) if kind is complex else x

def _replay(circuit):
    """the gate log prepares the state (nothing is written in the amplitudes)"""
    new = Qubit(circuit.qubit_num)
    for g in circuit.visual:
        k = next(i for i, v in enumerate(g) if isinstance(v, str))
        if g[k] == 'U':
            c = g[k + 1]['controls']
            Unitary(new, g[c:k], g[k + 1]['matrix'], controls=g[:c])
        else:
            from Qsun import Qgates
            getattr(Qgates, {'CX': 'CNOT', 'CP': 'CPhase'}.get(g[k], g[k]))(new, *g[:k], *g[k + 1:])
    return np.asarray(new.amplitude)

def test_old_import_path():
    from Qsun.Qencodes import amplitude_encode
    assert all(hasattr(Q, name) for name in ('qubit_encode', 'dense_encode', 'unit_encode', 'entangle', 'ZZFeatureMap_encode'))
    assert np.allclose(amplitude_encode([3, 4]).amplitude, [0.6, 0.8])

@pytest.mark.parametrize('kind', [float, complex])
@pytest.mark.parametrize('n', [1, 2, 3, 5])
def test_exact_loading(n, kind):
    x = _vector(n, n, kind)
    circuit = Q.Mottonen_encode(x)
    assert abs(Q.encoding_fidelity(circuit, x) - 1) < 1e-12
    assert np.allclose(_replay(circuit), circuit.amplitude)
    cnot = (2**n - 2)*(2 if kind is complex else 1)
    assert Q.encoding_cost(circuit)['cnot'] == cnot
    back = from_qasm(circuit.to_qasm())
    assert abs(Q.encoding_fidelity(back, x) - 1) < 1e-9
    rng = np.random.default_rng(n)
    for s in range(1, min(2**n, 9) + 1):
        y = np.zeros_like(x)
        index = rng.choice(2**n, s, replace=False)
        y[index] = x[index]
        circuit = Q.Sparse_encode(y)
        assert abs(Q.encoding_fidelity(circuit, y) - 1) < 1e-12
        assert np.allclose(_replay(circuit), circuit.amplitude)

def test_uniformly_controlled_rotation():
    angles = np.random.default_rng(0).uniform(-3, 3, 8)
    circuit = Qubit(4)
    for q in (3, 0, 2):
        H(circuit, q)
    assert Q.uniformly_controlled_rotation(circuit, 'Y', [3, 0, 2], 1, angles) == 8
    for i, a in enumerate(angles):
        ref = Qubit(1)
        RY(ref, 0, a)
        b3, b0, b2 = (i >> 2) & 1, (i >> 1) & 1, i & 1
        got = np.asarray(circuit.amplitude).reshape(2, 2, 2, 2)[b0, :, b2, b3]*np.sqrt(8)
        assert np.allclose(got, ref.amplitude)
    assert Q.uniformly_controlled_rotation(Qubit(4), 'Y', [0, 1, 2], 3, np.full(8, 0.3), 1e-9) == 0        # one rotation
    with pytest.raises(ValueError):
        Q.uniformly_controlled_rotation(Qubit(3), 'Y', [0, 1], 2, [0.1])

def test_sparse_and_superposition():
    words = ['000000', '111111', '010101', '001100']
    p = np.asarray(Q.Superposition_encode(words).probabilities())
    assert np.allclose(p[[int(w, 2) for w in words]], 0.25)
    y = np.zeros(2**12)
    y[[5, 900, 4000]] = [1, -2, 3]
    circuit = Q.Sparse_encode(y)
    assert abs(Q.encoding_fidelity(circuit, y) - 1) < 1e-12 and Q.encoding_cost(circuit)['cnot'] < 100
    assert Q.Sparse_encode({3: 1.0}, qubit_num=4).probabilities()[3] == 1
    for bad in (lambda: Q.Sparse_encode({}), lambda: Q.Sparse_encode({'01': 1, '001': 1}), lambda: Q.Sparse_encode({9: 1}, 3),
                lambda: Q.Superposition_encode(['01', '01']), lambda: Q.Mottonen_encode(np.zeros(4)),
                lambda: Q.Mottonen_encode([1, np.nan])):
        with pytest.raises(ValueError):
            bad()

def test_mps_encoding():
    t = np.arange(256)/256
    smooth = np.exp(-((t - 0.5)/0.15)**2/2)
    for x in (_vector(2, 0), _vector(3, 0, complex), np.kron(_vector(2, 1), _vector(3, 2))):  # bond dimension 2
        assert Q.encoding_fidelity(Q.MPS_encode(x, 1, 0), x) > 1 - 1e-10
    for x in (smooth, _vector(8, 0), _vector(6, 0, complex)):
        values = [Q.encoding_fidelity(Q.MPS_encode(x, 2, s), x) for s in (0, 1, 5, 20)]
        assert all(b >= a - 1e-10 for a, b in zip(values, values[1:]))   # every sweep improves the fidelity
    circuit = Q.MPS_encode(smooth, 4, 50)
    assert Q.encoding_fidelity(circuit, smooth) > 0.9999 and len(circuit.visual) == 28
    assert np.allclose(_replay(circuit), circuit.amplitude)
    # one layer without sweeps: product of the best rank-2 cuts, at least 1 - (sum of the discarded weights)
    x, lost = _vector(6, 3)/np.linalg.norm(_vector(6, 3)), 0
    for q in range(1, 6):
        lost += np.sum(np.linalg.svd(x.reshape(2**q, -1), compute_uv=False)[2:]**2)
    assert Q.encoding_fidelity(Q.MPS_encode(x, 1, 0), x) >= 1 - lost - 1e-12

def test_fourier_encoding():
    f = lambda t: 1 + np.cos(2*np.pi*t) + 0.5*np.sin(6*np.pi*t)
    values = [f(t) for t in np.arange(256)/256]
    circuit = Q.Fourier_encode(f, 4, qubit_num=8)
    assert abs(Q.encoding_fidelity(circuit, values) - 1) < 1e-12 and np.allclose(_replay(circuit), circuit.amplitude)
    x = _vector(7, 0, complex)                                          # fidelity = weight of the kept modes
    c = np.fft.fft(x)
    kept = np.sum(np.abs(c[np.arange(-7, 8)])**2)/np.sum(np.abs(c)**2)
    assert abs(Q.encoding_fidelity(Q.Fourier_encode(x, 8), x) - kept) < 1e-12
    for bad in (dict(n_modes=3), dict(n_modes=128)):
        with pytest.raises(ValueError):
            Q.Fourier_encode(x, **bad)

def test_trained_encodings():
    for x in (_vector(3, 0), _vector(2, 0, complex)):
        assert Q.encoding_fidelity(Q.Variational_encode(x, 3), x) > 1 - 1e-8
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 16))
    X = centers[np.arange(15) % 3] + 0.2*rng.normal(size=(15, 16))
    encoder = Q.ClusterEncoder(3, 3, fine_tuning=0).fit(X)
    assert min(encoder.center_fidelity_) > 0.999
    fixed = np.mean([Q.encoding_fidelity(encoder.encode(x), x) for x in X])
    encoder.fine_tuning = 10
    tuned = np.mean([Q.encoding_fidelity(encoder.encode(x), x) for x in X])
    assert 0.9 < fixed < tuned and tuned > 0.99
    with pytest.raises(ValueError):
        encoder.encode(np.ones(32))

def _pauli(word):
    P = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}
    M = np.eye(1)
    for c in word:
        M = np.kron(M, P[c])
    return M

def test_feature_maps():
    rng = np.random.default_rng(0)
    psi = rng.normal(size=8) + 1j*rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    for letters, qubits, word in (('X', [1], 'IXI'), ('YZ', [2, 0], 'ZIY'), ('XYX', [0, 1, 2], 'XYX')):
        circuit = Qubit(3)
        circuit.amplitude = psi.copy()
        Q.pauli_rotation(circuit, letters, qubits, 0.7)
        exact = np.cos(0.35)*psi - 1j*np.sin(0.35)*_pauli(word) @ psi
        assert np.allclose(circuit.amplitude, exact)
    x = rng.uniform(0, 2, 3)
    a, b = (np.asarray(c.amplitude) for c in (Q.Pauli_encode(x, ('Z', 'ZZ')), Q.ZZFeatureMap_encode(x)))
    assert abs(abs(np.vdot(a, b)) - 1) < 1e-12                           # the ZZ map is the case ('Z', 'ZZ')
    assert Q.Basis_encode('101').probabilities()[5] == 1
    # Trotter error of the evolution falls as 1/n_steps
    start = np.asarray(Q.Heisenberg_encode(np.zeros(3), 1, seed=1).amplitude)
    K = sum(x[j]*_pauli('I'*j + 2*c + 'I'*(2 - j)) for j in range(3) for c in 'XYZ')
    w, V = np.linalg.eigh(K)
    exact = V @ (np.exp(-1j*w)*(V.conj().T @ start))
    errors = [np.linalg.norm(np.asarray(Q.Heisenberg_encode(x, r, 1.0, seed=1).amplitude) - exact) for r in (20, 40)]
    assert errors[1] < 0.05 and 1.8 < errors[0]/errors[1] < 2.2
    for bad in (lambda: Q.Basis_encode('12'), lambda: Q.Pauli_encode(x, ('ZA',)), 
                lambda: Q.pauli_rotation(Qubit(2), 'XX', [0, 0], 1)):
        with pytest.raises(ValueError):
            bad()

def test_images():
    image = np.random.default_rng(0).integers(0, 256, (3, 5))
    frqi, neqr = Q.FRQI_encode(image/255), Q.NEQR_encode(image)
    assert np.allclose(Q.FRQI_decode(frqi.probabilities(), (3, 5)), image/255) and frqi.qubit_num == 5
    assert np.array_equal(Q.NEQR_decode(neqr.probabilities(), (3, 5)), image) and neqr.qubit_num == 12
    padded = np.concatenate([image.reshape(-1), [0]])
    exact = np.zeros((16, 256))
    exact[np.arange(16), padded] = 0.25                                  # definition of the NEQR state
    assert np.allclose(neqr.amplitude, exact.reshape(-1))
    qpie = Q.QPIE_encode(image)
    assert np.allclose(Q.QPIE_decode(qpie.probabilities(), (3, 5), np.linalg.norm(image)), image)
    ramp = np.add.outer(np.arange(16), np.arange(16))/30                 # compression of a smooth image
    full, small = Q.FRQI_encode(ramp), Q.FRQI_encode(ramp, 0.01)
    assert Q.encoding_cost(small)['cnot'] < 0.2*Q.encoding_cost(full)['cnot']
    assert np.abs(Q.FRQI_decode(small.probabilities(), (16, 16)) - ramp).max() < 0.05
    counts = np.zeros(32)
    counts[1] = 7                                                        # one pixel seen, always |1>
    decoded = Q.FRQI_decode(counts, (4, 4))
    assert decoded[0, 0] == 1 and np.isnan(decoded[0, 1:]).all()
    for bad in (lambda: Q.FRQI_encode([[2.0]]), lambda: Q.NEQR_encode([[0.5]]), lambda: Q.NEQR_encode([[16]], 4)):
        with pytest.raises(ValueError):
            bad()

@pytest.mark.parametrize('scaling, highest', [('constant', 3), ('exponential', 7), ('ternary', 13)])
def test_reuploading_spectrum(scaling, highest):
    scales = Q.encoding_scales(3, scaling)
    assert np.array_equal(Q.accessible_frequencies(scales), np.arange(highest + 1))
    x = np.random.default_rng(0).uniform(-3, 3, 10)
    model = Q.ReuploadingRegressor(1, 3, scaling, iterations=2, n_restarts=1).fit(x, np.sin(x))
    c = np.abs(Q.fourier_coefficients(model.predict, 20))
    assert c[highest + 1:].max() < 1e-12                                 # no other frequency

def test_reuploading_training():
    rng = np.random.default_rng(0)
    X, y = rng.uniform(-3, 3, (12, 2)), rng.normal(size=12)
    for scaling in ('constant', 'trainable'):
        model = Q.ReuploadingRegressor(3, 2, scaling, iterations=1, n_restarts=1).fit(X, y)
        p = rng.normal(size=model.n_weights + 2 + (6 if scaling == 'trainable' else 0))
        cost = lambda v: model.loss_and_gradient(v, X, y)[0]
        numeric = [(cost(p + d) - cost(p - d))/2e-5 for d in np.eye(len(p))*1e-5]
        assert np.allclose(model.loss_and_gradient(p, X, y)[1], numeric, atol=1e-6)
    x = np.linspace(-3, 3, 30)
    target = np.sin(1.7*x)
    trained, fixed = (Q.ReuploadingRegressor(1, 1, s, seed=0).fit(x, target) for s in ('trainable', 'constant'))
    assert trained.score(x, target) > 0.999 > fixed.score(x, target) and abs(abs(trained.scales_[0]) - 1.7) < 1e-3
    z = np.asarray(trained.encode(0.4).probabilities())
    assert abs(trained.scale_*(z[0] - z[1]) + trained.offset_ - trained.predict([0.4])[0]) < 1e-12
    with pytest.raises(ValueError):
        Q.ReuploadingRegressor(1).fit(X, y)

def test_concentration():
    assert abs(Q.encoding_concentration([[0.3, 0.1]]*4, Q.qubit_encode)['divergence'] - 2) < 1e-12              # one pure state
    rows = np.pi*np.array([[(i >> q) & 1 for q in range(3)] for i in range(8)])
    out = Q.encoding_concentration(rows, Q.qubit_encode, np.arange(8) < 4) # a basis
    assert abs(out['divergence']) < 1e-12 and abs(out['trace_distance'] - 1) < 1e-12
