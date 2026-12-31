import numpy as np


class FallbackAwareSupervisor:

    def __init__(
        self,
        dwell_frames=5,
        risk_threshold=0.15,
        fallback_threshold=0.25,
        fallback_dwell_frames=15,
        confirmation_frames=3
    ):

        assert dwell_frames >= 1

        assert (
            0 <= risk_threshold <=
            fallback_threshold <= 1
        )

        assert fallback_dwell_frames >= dwell_frames

        assert confirmation_frames >= 1

        self.dwell_frames = dwell_frames
        self.risk_threshold = risk_threshold

        self.fallback_threshold = fallback_threshold

        self.fallback_dwell_frames = (
            fallback_dwell_frames
        )

        self.confirmation_frames = confirmation_frames

        self.quarantined = np.zeros(
            3, dtype=bool
        )

        self.healthy_streak = np.zeros(
            3, dtype=np.int64
        )

        self.low_risk_streak = np.zeros(
            3, dtype=np.int64
        )

    def step(self, observed_faults, probabilities=None):

        faults = np.asarray(
            observed_faults, dtype=bool
        )

        if probabilities is None:

            probabilities = np.full(
                3, np.nan
            )

        risks = np.asarray(
            probabilities, dtype=float
        )

        assert faults.shape == (3,)
        assert risks.shape == (3,)

        restored = np.zeros(3, dtype=bool)

        self.quarantined[faults] = True

        self.healthy_streak[faults] = 0
        self.low_risk_streak[faults] = 0

        eligible = (
            self.quarantined & ~faults
        )

        self.healthy_streak[eligible] += 1

        valid_risk = (
            np.isfinite(risks) &
            (risks >= 0) &
            (risks <= 1)
        )

        low_risk = (
            eligible &
            valid_risk &
            (risks <= self.fallback_threshold)
        )

        self.low_risk_streak[~low_risk] = 0
        self.low_risk_streak[low_risk] += 1

        normal_restore = (
            eligible &
            valid_risk &
            (risks <= self.risk_threshold) &
            (
                self.healthy_streak >=
                self.dwell_frames
            ) &
            (
                self.low_risk_streak >=
                self.confirmation_frames
            )
        )

        self.quarantined[normal_restore] = False

        restored[normal_restore] = True

        rescued = np.zeros(3, dtype=bool)

        # Controlled fallback exit:
        # restore at most one additional sensor,
        # and only when normal restoration has failed.

        if (
            self.quarantined.sum() >= 2
            and not restored.any()
        ):

            candidates = np.flatnonzero(
                self.quarantined &
                ~faults &
                low_risk &
                (
                    self.healthy_streak >=
                    self.fallback_dwell_frames
                ) &
                (
                    self.low_risk_streak >=
                    self.confirmation_frames
                )
            )

            if len(candidates):

                selected = candidates[
                    np.argmin(risks[candidates])
                ]

                self.quarantined[selected] = False

                restored[selected] = True

                rescued[selected] = True

        assert not np.any(
            faults & ~self.quarantined
        )

        unavailable = int(
            self.quarantined.sum()
        )

        mode = (
            "normal" if unavailable == 0
            else "degraded" if unavailable == 1
            else "fallback"
        )

        return {
            "quarantined": self.quarantined.copy(),
            "restored": restored,
            "fallback_restored": rescued,
            "mode": mode
        }
