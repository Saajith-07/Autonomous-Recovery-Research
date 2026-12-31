import numpy as np


class AdaptiveRecoverySupervisor:

    def __init__(
        self,
        dwell_frames=5,
        initial_threshold=0.20,
        maximum_threshold=0.40,
        ramp_frames=30,
        confirmation_frames=2
    ):

        assert dwell_frames >= 1
        assert ramp_frames >= 1
        assert confirmation_frames >= 1

        assert (
            0 <= initial_threshold
            <= maximum_threshold <= 1
        )

        self.dwell_frames = dwell_frames
        self.initial_threshold = initial_threshold
        self.maximum_threshold = maximum_threshold
        self.ramp_frames = ramp_frames
        self.confirmation_frames = confirmation_frames

        self.quarantined = np.zeros(3, dtype=bool)
        self.healthy_streak = np.zeros(3, dtype=int)
        self.confirmation_streak = np.zeros(3, dtype=int)

    def step(self, observed_faults, probabilities=None):

        faults = np.asarray(observed_faults, dtype=bool)

        if probabilities is None:
            probabilities = np.full(3, np.nan)

        probabilities = np.asarray(
            probabilities, dtype=float
        )

        assert faults.shape == (3,)
        assert probabilities.shape == (3,)

        restored = np.zeros(3, dtype=bool)
        thresholds = np.full(3, self.initial_threshold)

        for j in range(3):

            if faults[j]:
                self.quarantined[j] = True
                self.healthy_streak[j] = 0
                self.confirmation_streak[j] = 0
                continue

            if not self.quarantined[j]:
                continue

            self.healthy_streak[j] += 1

            stable = self.healthy_streak[j]

            if stable < self.dwell_frames:
                continue

            fraction = min(
                (stable - self.dwell_frames)
                / self.ramp_frames,
                1.0
            )

            threshold = (
                self.initial_threshold
                + fraction * (
                    self.maximum_threshold
                    - self.initial_threshold
                )
            )

            thresholds[j] = threshold

            risk = probabilities[j]

            acceptable = (
                np.isfinite(risk)
                and 0 <= risk <= threshold
            )

            if acceptable:
                self.confirmation_streak[j] += 1
            else:
                self.confirmation_streak[j] = 0

            if (
                self.confirmation_streak[j]
                >= self.confirmation_frames
            ):
                self.quarantined[j] = False
                restored[j] = True
                self.confirmation_streak[j] = 0

        unavailable = int(self.quarantined.sum())

        mode = (
            "normal" if unavailable == 0
            else "degraded" if unavailable == 1
            else "fallback"
        )

        return {
            "quarantined": self.quarantined.copy(),
            "restored": restored,
            "mode": mode,
            "thresholds": thresholds
        }
