import numpy as np

class RecoverySupervisor:

    def __init__(
        self,
        dwell_frames=5,
        risk_threshold=None
    ):

        assert dwell_frames >= 1

        if risk_threshold is not None:
            assert 0.0 <= risk_threshold <= 1.0

        self.dwell_frames = dwell_frames
        self.risk_threshold = risk_threshold

        self.quarantined = np.zeros(
            3, dtype=bool
        )

        self.healthy_streak = np.zeros(
            3, dtype=np.int64
        )

    def step(self, observed_faults, probabilities=None):

        observed_faults = np.asarray(
            observed_faults, dtype=bool
        )

        assert observed_faults.shape == (3,)

        if probabilities is None:

            probabilities = np.full(
                3, np.nan
            )

        probabilities = np.asarray(
            probabilities, dtype=float
        )

        assert probabilities.shape == (3,)

        restored = np.zeros(3, dtype=bool)

        for sensor in range(3):

            if observed_faults[sensor]:

                self.quarantined[sensor] = True
                self.healthy_streak[sensor] = 0

                continue

            if not self.quarantined[sensor]:

                continue

            self.healthy_streak[sensor] += 1

            if (
                self.healthy_streak[sensor]
                < self.dwell_frames
            ):

                continue

            risk = probabilities[sensor]

            if self.risk_threshold is not None:

                if not np.isfinite(risk):

                    continue

                if not 0.0 <= risk <= 1.0:

                    continue

                if risk > self.risk_threshold:

                    continue

            self.quarantined[sensor] = False
            restored[sensor] = True

        unavailable = int(
            self.quarantined.sum()
        )

        if unavailable == 0:

            mode = "normal"

        elif unavailable == 1:

            mode = "degraded"

        else:

            mode = "fallback"

        return {
            "quarantined": self.quarantined.copy(),
            "restored": restored,
            "mode": mode
        }
