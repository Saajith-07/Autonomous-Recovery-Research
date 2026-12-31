import numpy as np

from scipy.special import expit


def apply_calibration(probabilities, configuration):

    p = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if configuration["method"] == "identity":
        return p.copy()

    assert configuration["method"] == "platt"

    p = np.clip(p, 1e-6, 1 - 1e-6)

    logits = np.log(p / (1 - p))

    return expit(
        configuration["coefficient"] * logits +
        configuration["intercept"]
    )
