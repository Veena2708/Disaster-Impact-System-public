"""Optional comparison against Keras, using synthetic feature vectors (not accuracy data)."""
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.lite_inference import DenseInference

model = ROOT / "model" / "severity_model.h5"
reference = tf.keras.models.load_model(model, compile=False)
lightweight = DenseInference(model)
rng = np.random.default_rng(42)
samples = np.concatenate([
    np.zeros((1, 13), dtype=np.float32),
    rng.normal(size=(500, 13)).astype(np.float32),
    rng.uniform(-10, 10, size=(500, 13)).astype(np.float32),
    rng.uniform(-100, 100, size=(100, 13)).astype(np.float32),
])
expected = np.asarray(reference(samples, training=False))
actual = lightweight.predict(samples)
np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
print(f"Equivalent scores and classes for {len(samples)} synthetic vectors; max absolute error={np.max(np.abs(actual - expected)):.8g}")
