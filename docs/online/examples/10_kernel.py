# title: Quantum kernel classifier
# about: A support vector machine with a quantum kernel on circle data.
import matplotlib.pyplot as plt
import numpy as np
from Qsun.Qapplication.Qml import QSVC
from Qsun.Qencodes import ZZFeatureMap_encode

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (120, 2))
y = (np.sum(X**2, axis=1) < 0.5).astype(int)          # inside or outside a circle
feature_map = lambda x: ZZFeatureMap_encode((x + 1)/2, n_layers=1)      # features scaled to [0, 1]

model = QSVC(feature_map, C=10).fit(X[:80], y[:80])
print('training accuracy:', model.score(X[:80], y[:80]))
print('test accuracy:    ', model.score(X[80:], y[80:]))

prediction = np.asarray(model.predict(X[80:]))
plt.figure(figsize=(4, 4))
plt.scatter(*X[80:].T, c=prediction, cmap='PuOr_r', edgecolors='k')
plt.gca().add_patch(plt.Circle((0, 0), 0.5**0.5, fill=False, ls='--'))
plt.title('predictions on the test data')
plt.show()
