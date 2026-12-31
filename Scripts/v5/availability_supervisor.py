import numpy as np


class AvailabilitySupervisor:

    def __init__(
        self,
        dwell_frames=5,
        risk_threshold=0.20,
        confirmation_frames=1,
        fallback_dwell_frames=20,
        fallback_threshold=0.30,
        fallback_confirmation_frames=3
    ):

        assert dwell_frames >= 5
        assert confirmation_frames >= 1

        assert 0 <= risk_threshold <= fallback_threshold <= 1

        assert fallback_dwell_frames >= dwell_frames

        assert fallback_confirmation_frames >= 3

        self.dwell_frames = dwell_frames
        self.risk_threshold = risk_threshold
        self.confirmation_frames = confirmation_frames

        self.fallback_dwell_frames = fallback_dwell_frames
        self.fallback_threshold = fallback_threshold

        self.fallback_confirmation_frames = (
            fallback_confirmation_frames
        )

        self.quarantined = np.zeros(3, dtype=bool)

        self.healthy_streak = np.zeros(3, dtype=np.int64)

        self.low_risk_streak = np.zeros(3, dtype=np.int64)

        self.fallback_risk_streak = np.zeros(
            3, dtype=np.int64
        )

    def step(self, observed_faults, probabilities=None):

        observed = np.asarray(
            observed_faults, dtype=bool
        )

        if probabilities is None:
            probabilities = np.full(3, np.nan)

        risk = np.asarray(probabilities, dtype=float)

        assert observed.shape == risk.shape == (3,)

        valid = (
            np.isfinite(risk)
            & (risk >= 0)
            & (risk <= 1)
        )

        self.quarantined |= observed

        healthy_quarantine = (
            self.quarantined & ~observed
        )

        self.healthy_streak = np.where(
            healthy_quarantine,
            self.healthy_streak + 1,
            0
        )

        low = (
            healthy_quarantine
            & valid
            & (risk <= self.risk_threshold)
        )

        self.low_risk_streak = np.where(
            low, self.low_risk_streak + 1, 0
        )

        fallback_context = self.quarantined.sum() >= 2

        fallback_low = (
            healthy_quarantine
            & valid
            & (risk <= self.fallback_threshold)
            & fallback_context
        )

        self.fallback_risk_streak = np.where(
            fallback_low,
            self.fallback_risk_streak + 1,
            0
        )

        restored = (
            low
            & (self.healthy_streak >= self.dwell_frames)
            & (
                self.low_risk_streak
                >= self.confirmation_frames
            )
        )

        self.quarantined[restored] = False

        fallback_restored = np.zeros(3, dtype=bool)

        if self.quarantined.sum() >= 2:

            eligible = (
                self.quarantined
                & fallback_low
                & (
                    self.healthy_streak
                    >= self.fallback_dwell_frames
                )
                & (
                    self.fallback_risk_streak
                    >= self.fallback_confirmation_frames
                )
            )

            indices = np.flatnonzero(eligible)

            if len(indices):

                # Restore only one candidate.
                # Prefer the lowest predicted recurrence risk.

                selected = indices[
                    np.argmin(risk[indices])
                ]

                fallback_restored[selected] = True

                self.quarantined[selected] = False

                restored[selected] = True

        released = ~self.quarantined

        self.healthy_streak[released] = 0
        self.low_risk_streak[released] = 0
        self.fallback_risk_streak[released] = 0

        assert not np.any(
            observed & ~self.quarantined
        )

        assert not np.any(
            restored & (~valid | observed)
        )

        count = int(self.quarantined.sum())

        mode = (
            "normal" if count == 0
            else "degraded" if count == 1
            else "fallback"
        )

        return {
            "quarantined": self.quarantined.copy(),
            "restored": restored,
            "fallback_restored": fallback_restored,
            "mode": mode
        }
