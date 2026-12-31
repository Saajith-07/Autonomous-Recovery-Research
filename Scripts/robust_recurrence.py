
import joblib
import numpy as np


class RobustRecurrencePredictor:

    def __init__(self, model_path):

        self.artifact = joblib.load(model_path)

        self.threshold = self.artifact["threshold"]

    def predict_proba(self, X):

        X = np.asarray(X)

        if X.ndim != 2 or X.shape[1] != 160:

            raise ValueError(
                "Expected a matrix with 160 features"
            )

        positive = np.zeros(len(X), dtype=float)

        for name, weight in self.artifact["mixture"].items():

            component = self.artifact["components"][name]

            indices = component["feature_indices"]

            positive += (
                weight
                *
                component["model"].predict_proba(
                    X[:, indices]
                )[:, 1]
            )

        return np.column_stack(
            [1.0 - positive, positive]
        )

    def predict(self, X):

        return (
            self.predict_proba(X)[:, 1]
            >= self.threshold
        ).astype(np.int8)
