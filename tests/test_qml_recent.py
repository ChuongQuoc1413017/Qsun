# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Tests of the QML models added on Dec 22, 2026: projected and trainable kernels, QCNN, graph network, IQP generative model
"""
import numpy as np
import pytest
from Qsun.Qmeas import pauli_expectation
from Qsun.Qencodes import ZZFeatureMap_encode
from Qsun.Qapplication.Qml import (QCNN, IQPGenerativeModel, QuantumGraphClassifier, TrainableKernel, cluster_ising_states,
                                   geometric_difference, graph_circuit, mmd_squared, projected_quantum_kernel,
                                   quantum_kernel_matrix)
from Qsun.Qapplication.Qml.Qprojected_kernel import bloch_vectors
from Qsun.Qapplication.Qoptimization import finite_difference_gradient

def test_projected_kernel_and_geometric_difference():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 2, (12, 3))
    circuits = [ZZFeatureMap_encode(x) for x in X]
    r = bloch_vectors([np.asarray(c.amplitude) for c in circuits])
    for q in range(3):
        for a, letter in enumerate('XYZ'):
            assert abs(r[4, q, a] - pauli_expectation(circuits[4], q, letter)) < 1e-10
    K = projected_quantum_kernel(X, gamma=0.7)
    I, P = np.eye(2), [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    rho = lambda v: (I + sum(x*p for x, p in zip(v, P)))/2                # definition with the reduced density matrices
    d = sum(np.linalg.norm(rho(r[0, q]) - rho(r[1, q]))**2 for q in range(3))
    assert abs(K[0, 1] - np.exp(-0.7*d)) < 1e-12 and np.allclose(np.diag(K), 1) and np.linalg.eigvalsh(K).min() > -1e-10
    assert np.allclose(projected_quantum_kernel(X[:3], X, gamma=0.7), K[:3])
    fidelity = quantum_kernel_matrix(X)
    assert abs(geometric_difference(K, K) - 1) < 1e-3 and geometric_difference(np.eye(12), fidelity) > 1

def test_trainable_kernel():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (40, 2))
    y = (X[:, 0]*X[:, 1] > 0).astype(int)
    kernel = TrainableKernel(2, 2, iterations=25)
    states = np.array([np.asarray(kernel.feature_map(x).amplitude) for x in X[:4]])
    assert np.allclose(np.abs(states.conj() @ states.T)**2, kernel.kernel(X[:4]))
    before = kernel.alignment(X, y)
    kernel.fit(X, y)
    assert kernel.alignment(X, y) > before + 0.2 and np.allclose(np.diag(kernel.kernel(X)), 1)
    with pytest.raises(ValueError):
        kernel.fit(np.zeros((4, 3)), [0, 1, 0, 1])

def test_qcnn():
    fields = np.array([0.1, 0.3, 0.5, 0.6, 1.4, 1.5, 1.7, 1.9])
    states = cluster_ising_states(4, fields)
    assert np.allclose(np.linalg.norm(states, axis=1), 1)
    labels = np.where(fields < 1, 'SPT', 'trivial')
    model = QCNN(4, iterations=40, seed=0)
    theta = np.random.default_rng(0).uniform(-1, 1, model.ansatz.n_params)
    targets = np.where(fields < 1, 1.0, -1.0)
    numeric = finite_difference_gradient(lambda t: model.loss_and_gradient(t, states, targets)[0], theta, 1e-5)
    assert np.allclose(model.loss_and_gradient(theta, states, targets)[1], numeric, atol=1e-7)
    assert model.ansatz.n_params == 26                                  # 13 per level: O(log n)
    model.fit(states, labels)
    assert model.score(states, labels) == 1 and model.predict(states)[0] == 'SPT'
    with pytest.raises(ValueError):
        QCNN(6)

def test_graph_network_is_invariant():
    rng = np.random.default_rng(0)
    A = np.triu(rng.random((5, 5)) < 0.5, 1).astype(float)
    A = A + A.T
    model = QuantumGraphClassifier(2, iterations=25, n_restarts=1)
    angles = rng.uniform(-1, 1, 8)
    p = rng.permutation(5)
    assert np.allclose(model.features([A], angles), model.features([A[np.ix_(p, p)]], angles))
    assert graph_circuit(A, 2).n_params == 8
    star = np.zeros((5, 5))
    star[0, 1:] = star[1:, 0] = 1
    ring = np.roll(np.eye(5), 1, axis=0) + np.roll(np.eye(5), -1, axis=0)
    small_star, small_ring = star[:4, :4], np.roll(np.eye(4), 1, axis=0) + np.roll(np.eye(4), -1, axis=0)
    graphs, labels = [star, ring, small_star, small_ring], np.array([0, 1, 0, 1])
    theta = rng.normal(size=13)
    circuits, targets = [graph_circuit(G, 2) for G in graphs], 2.0*labels - 1
    numeric = finite_difference_gradient(lambda t: model.loss_and_gradient(t, circuits, targets)[0], theta, 1e-5)
    assert np.allclose(model.loss_and_gradient(theta, circuits, targets)[1], numeric, atol=1e-6)
    assert model.fit(graphs, labels).score(graphs, labels) == 1         # graphs of different sizes
    with pytest.raises(ValueError):
        graph_circuit(np.ones((3, 3)), 1)

def test_iqp_expectation_values_and_gradient():
    rng = np.random.default_rng(0)
    model = IQPGenerativeModel(5, max_weight=3, seed=0)
    theta = rng.normal(size=len(model.generators))
    words = rng.integers(0, 2, (8, 5))
    bits = (np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1
    exact = np.asarray(model.circuit(theta).probabilities()) @ (1 - 2*((bits @ words.T) & 1))
    assert np.allclose(model.expectation(words, theta, n_samples=None)[0], exact)       # classical formula = state vector
    estimate, error = model.expectation(words, theta, n_samples=20000, seed=0)
    assert np.all(np.abs(estimate - exact) <= 5*error + 1e-12)
    data, z = rng.integers(0, 2, (30, 5)), rng.integers(0, 2, (20, 5))
    numeric = finite_difference_gradient(lambda t: model.loss_and_gradient(t, data, words, z)[0], theta, 1e-5)
    assert np.allclose(model.loss_and_gradient(theta, data, words, z)[1], numeric, atol=1e-7)

def test_iqp_training():
    rng = np.random.default_rng(1)
    centers = rng.integers(0, 2, (3, 6))
    data = centers[rng.integers(0, 3, 1000)] ^ (rng.random((1000, 6)) < 0.07)
    model = IQPGenerativeModel(6, iterations=150, seed=0).fit(data)
    independent = (rng.random((2000, 6)) < data.mean(axis=0)).astype(int)
    assert mmd_squared(data, model.sample(2000, seed=0), 1.0) < 0.4*mmd_squared(data, independent, 1.0)
    big = IQPGenerativeModel(60, iterations=5, n_words=50, n_samples=50)               # no state vector in the training
    assert len(big.fit(rng.integers(0, 2, (50, 60))).history_) == 5
    with pytest.raises(ValueError):
        big.sample(1)
    with pytest.raises(ValueError):
        model.fit(np.full((3, 6), 2))
