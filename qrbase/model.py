"""The experiment model. Parameters and seed come from the frozen JSON."""
from importlib.resources import files
import json
from pathlib import Path

from lightgbm import LGBMRegressor, __version__ as lightgbm_version
import numpy as np

from qrbase.artifacts import digest


class FixedModel:
    def __init__(self, path=None):
        source = Path(path) if path else files("harness") / "model.json"
        self.params = json.loads(source.read_text())
        self.id = digest({"params": self.params, "lightgbm": lightgbm_version})

    def fit(self, features, target):
        eligible = np.isfinite(target)
        sums = np.where(eligible, target, 0).sum(axis=1)
        counts = eligible.sum(axis=1)
        mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts != 0)
        labels = (target - mean[:, None])[eligible]
        if not len(labels):
            raise ValueError("Training interval has no eligible labels")
        return LGBMRegressor(**self.params).fit(features[eligible], labels)

    @staticmethod
    def predict(model, features):
        flat = features.reshape(-1, features.shape[-1])
        return model.booster_.predict(flat, num_threads=1).reshape(features.shape[:2])
