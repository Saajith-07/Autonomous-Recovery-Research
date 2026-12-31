import numpy as np

from scipy.special import log_expit


HORIZON = 20
INTERVALS = np.array([5, 10, 15, 20])
WIDTHS = np.array([5, 5, 5, 5])


def make_covariates(windows, sensor_indices):

    x = np.asarray(windows, dtype=np.float32)
    s = np.asarray(sensor_indices, dtype=np.int64)

    assert x.ndim == 3
    assert x.shape[1:] == (60, 15)
    assert len(x) == len(s)
    assert np.all((s >= 0) & (s < 3))

    n = len(x)

    sensors = x.reshape(n, 60, 3, 5)

    own = sensors[
        np.arange(n), :, s, :
    ]

    received = own[:, :, 0]

    missing = received < 0.5

    transitions = np.sum(
        missing[:, 1:] != missing[:, :-1],
        axis=1
    )

    age = np.where(
        missing.any(axis=1),
        np.argmax(missing[:, ::-1], axis=1),
        60
    )

    features = np.column_stack([
        own[:, -1, :],
        own.mean(axis=1),
        own.std(axis=1),
        own[:, -10:, :].mean(axis=1),
        x[:, -1, :],
        x.mean(axis=1),
        missing.sum(axis=1),
        transitions,
        age,
        s == 1,
        s == 2
    ]).astype(np.float64)

    assert np.isfinite(features).all()

    return features


def predict_risk(model, windows, sensor_indices):

    features = make_covariates(
        windows, sensor_indices
    )

    z = model["scaler"].transform(features)

    eta = (
        z @ model["coefficients"]
    )[:, None] + model["intercepts"][None, :]

    log_survival = (
        log_expit(-eta) * WIDTHS
    ).sum(axis=1)

    probabilities = -np.expm1(log_survival)

    return probabilities
