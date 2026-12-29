"""Read the bundled fixed Dense model's weights; run inference without TensorFlow."""
import json
from pathlib import Path

import h5py
import numpy as np


class DenseInference:
    """TensorFlow-free inference for this exact supported architecture only."""

    def __init__(self, model_path: Path):
        expected = [(13, 32, "relu"), (32, 16, "relu"), (16, 8, "relu"), (8, 3, "softmax")]
        self.layers = []
        with h5py.File(model_path, "r") as file:
            config = json.loads(file.attrs["model_config"])
            if config["class_name"] != "Sequential":
                raise ValueError("Unsupported model type")
            layers = config["config"]["layers"]
            if len(layers) != 5 or layers[0]["class_name"] != "InputLayer":
                raise ValueError("Unsupported model layout")
            if layers[0]["config"].get("batch_shape") != [None, 13]:
                raise ValueError("Unexpected model input shape")
            for layer, (inputs, outputs, activation) in zip(layers[1:], expected, strict=True):
                cfg = layer["config"]
                if (layer["class_name"] != "Dense" or cfg["units"] != outputs
                        or cfg["activation"] != activation or cfg["use_bias"] is not True):
                    raise ValueError("Unsupported model layer")
                name = cfg["name"]
                group = file["model_weights"][name]["sequential"][name]
                kernel = np.asarray(group["kernel"], dtype=np.float32)
                bias = np.asarray(group["bias"], dtype=np.float32)
                if kernel.shape != (inputs, outputs) or bias.shape != (outputs,):
                    raise ValueError("Unexpected model weight shape")
                if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
                    raise ValueError("Invalid model weights")
                kernel.flags.writeable = False
                bias.flags.writeable = False
                self.layers.append((kernel, bias, activation))
        self.input_shape = (None, 13)
        self.output_shape = (None, 3)

    def predict(self, features):
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 13 or not np.isfinite(values).all():
            raise ValueError("Expected finite batch of 13 model features")
        for kernel, bias, activation in self.layers:
            values = values @ kernel + bias
            if activation == "relu":
                values = np.maximum(values, np.float32(0))
            else:
                # Stable softmax, equivalent to the final Keras activation.
                values = np.exp(values - values.max(axis=1, keepdims=True))
                values = values / values.sum(axis=1, keepdims=True)
        if not np.isfinite(values).all():
            raise ValueError("Invalid model result")
        return values
