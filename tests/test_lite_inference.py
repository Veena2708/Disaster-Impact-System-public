import unittest
from pathlib import Path

import numpy as np

from backend.lite_inference import DenseInference


class LiteInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DenseInference(Path(__file__).resolve().parents[1] / "model" / "severity_model.h5")

    def test_batch_shape_and_normalization(self):
        output = self.model.predict(np.zeros((5, 13)))
        self.assertEqual(output.shape, (5, 3))
        np.testing.assert_allclose(output.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue(np.isfinite(output).all())

    def test_rejects_wrong_shape_or_nonfinite(self):
        for value in (np.zeros(13), np.zeros((1, 12)), np.full((1, 13), np.nan)):
            with self.assertRaises(ValueError):
                self.model.predict(value)

    def test_stable_repeated_prediction(self):
        x = np.arange(13, dtype=np.float32).reshape(1, -1)
        np.testing.assert_array_equal(self.model.predict(x), self.model.predict(x))
