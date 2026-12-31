from collections import deque

import numpy as np


SENSORS = ("camera", "lidar", "radar")


class AdaptiveRecoverySupervisor:

    """
    Experimental dual-model recovery supervisor.

    Decisions use current observable faults,
    causal sensor history and calibrated predictions.

    Ground truth, fault schedules and future actual
    observations are never accepted by this interface.

    This policy requires development validation and
    independent simulation before any superiority claim.
    """

    def __init__(
        self,
        standard_dwell=5,
        v4_standard_threshold=0.20,
        v5_standard_cap=0.35,
        rescue_enabled=True,
        rescue_dwell=8,
        rescue_v4_cap=0.40,
        rescue_v5_threshold=0.15,
        rescue_confirmations=3,
        recurrence_window=60,
        recurrence_trigger=2,
        recurrence_extra_dwell=5
    ):

        self.standard_dwell = int(standard_dwell)

        self.v4_standard_threshold = float(
            v4_standard_threshold
        )

        self.v5_standard_cap = float(
            v5_standard_cap
        )

        self.rescue_enabled = bool(
            rescue_enabled
        )

        self.rescue_dwell = int(rescue_dwell)

        self.rescue_v4_cap = float(rescue_v4_cap)

        self.rescue_v5_threshold = float(
            rescue_v5_threshold
        )

        self.rescue_confirmations = int(
            rescue_confirmations
        )

        self.recurrence_window = int(
            recurrence_window
        )

        self.recurrence_trigger = int(
            recurrence_trigger
        )

        self.recurrence_extra_dwell = int(
            recurrence_extra_dwell
        )

        assert self.standard_dwell >= 1

        assert self.rescue_dwell >= self.standard_dwell

        assert self.rescue_confirmations >= 1

        assert self.recurrence_window >= 1

        assert self.recurrence_trigger >= 1

        assert self.recurrence_extra_dwell >= 0

        for value in (

            self.v4_standard_threshold,

            self.v5_standard_cap,

            self.rescue_v4_cap,

            self.rescue_v5_threshold

        ):

            assert np.isfinite(value)

            assert 0 <= value <= 1

        assert (

            self.rescue_v4_cap

            >= self.v4_standard_threshold
        )

        assert (

            self.rescue_v5_threshold

            <= self.v5_standard_cap
        )

        self.quarantined = np.zeros(
            3, dtype=bool
        )

        self.healthy_streak = np.zeros(
            3, dtype=np.int64
        )

        self.low_risk_streak = np.zeros(
            3, dtype=np.int64
        )

        self.recent_onsets = np.zeros(
            3, dtype=np.int64
        )

        self.previous_observed = np.zeros(
            3, dtype=bool
        )

        self.onset_history = deque()

        self.processed_steps = 0


    def normalize_risk(self, risk):

        if risk is None:

            return np.full(
                3, np.nan, dtype=float
            )

        values = np.asarray(
            risk, dtype=float
        )

        if values.shape != (3,):

            raise ValueError(
                "Expected three sensor risk scores"
            )

        return values


    def step(
        self,
        observed_faults,
        risk_v4=None,
        risk_v5=None
    ):

        observed = np.asarray(
            observed_faults, dtype=bool
        )

        if observed.shape != (3,):

            raise ValueError(
                "Expected three observable fault flags"
            )

        p4 = self.normalize_risk(risk_v4)

        p5 = self.normalize_risk(risk_v5)

        known = (

            np.isfinite(p4)

            & np.isfinite(p5)

            & (p4 >= 0)

            & (p4 <= 1)

            & (p5 >= 0)

            & (p5 <= 1)
        )


        # Maintain causal recurrence history.

        onset = (

            observed

            & ~self.previous_observed
        )

        if len(
            self.onset_history
        ) >= self.recurrence_window:

            self.recent_onsets -= (
                self.onset_history.popleft()
            )

        self.onset_history.append(
            onset.astype(np.int64)
        )

        self.recent_onsets += onset.astype(
            np.int64
        )

        recurrent = (

            self.recent_onsets

            >= self.recurrence_trigger
        )

        extra = (

            recurrent.astype(np.int64)

            * self.recurrence_extra_dwell
        )

        standard_required = (

            self.standard_dwell + extra
        )

        rescue_required = (

            self.rescue_dwell + extra
        )


        # Immediate mandatory quarantine.

        previous = self.quarantined.copy()

        self.quarantined |= observed

        eligible_health = (

            self.quarantined

            & ~observed
        )

        self.healthy_streak = np.where(

            eligible_health,

            self.healthy_streak + 1,

            0
        )

        rescue_risk_eligible = (

            eligible_health

            & known

            & (p4 <= self.rescue_v4_cap)

            & (p5 <= self.rescue_v5_threshold)
        )

        self.low_risk_streak = np.where(

            rescue_risk_eligible,

            self.low_risk_streak + 1,

            0
        )


        # Standard restoration requires V4 low risk
        # and V5 corroborating evidence.

        standard_restored = (

            eligible_health

            & known

            & (
                self.healthy_streak

                >= standard_required
            )

            & (
                p4

                <= self.v4_standard_threshold
            )

            & (
                p5

                <= self.v5_standard_cap
            )
        )

        self.quarantined[
            standard_restored
        ] = False


        # Controlled fallback rescue.
        # Restore at most one eligible sensor
        # through the relaxed V4 risk bound.

        rescue_restored = np.zeros(
            3, dtype=bool
        )

        if (

            self.rescue_enabled

            and self.quarantined.sum() >= 2
        ):

            rescue_eligible = (

                self.quarantined

                & ~observed

                & known

                & (
                    self.healthy_streak

                    >= rescue_required
                )

                & (
                    self.low_risk_streak

                    >= self.rescue_confirmations
                )

                & (
                    p4 <= self.rescue_v4_cap
                )

                & (
                    p5 <= self.rescue_v5_threshold
                )
            )

            candidates = np.flatnonzero(
                rescue_eligible
            )

            if len(candidates):

                selected = min(

                    candidates,

                    key=lambda j: (

                        float(p5[j]),

                        float(p4[j]),

                        -int(self.healthy_streak[j]),

                        int(j)
                    )
                )

                self.quarantined[selected] = False

                rescue_restored[selected] = True


        restored = (

            standard_restored

            | rescue_restored
        )

        blocked_unknown = (

            self.quarantined

            & ~observed

            & ~known
        )

        blocked_standard_dwell = (

            self.quarantined

            & ~observed

            & (
                self.healthy_streak

                < standard_required
            )
        )

        blocked_ordinary_risk = (

            self.quarantined

            & ~observed

            & known

            & (
                self.healthy_streak

                >= standard_required
            )

            & (

                (p4 > self.v4_standard_threshold)

                | (p5 > self.v5_standard_cap)
            )
        )


        # Safety and eligibility invariants.

        assert not np.any(

            observed & ~self.quarantined
        )

        assert not np.any(
            restored & observed
        )

        assert not np.any(
            restored & ~known
        )

        assert not np.any(
            restored & ~previous
        )

        assert rescue_restored.sum() <= 1

        assert not np.any(

            restored

            & self.quarantined
        )

        if standard_restored.any():

            assert np.all(

                self.healthy_streak[
                    standard_restored
                ]

                >= standard_required[
                    standard_restored
                ]
            )

        if rescue_restored.any():

            assert np.all(

                self.low_risk_streak[
                    rescue_restored
                ]

                >= self.rescue_confirmations
            )

            assert np.all(

                self.healthy_streak[
                    rescue_restored
                ]

                >= rescue_required[
                    rescue_restored
                ]
            )


        unavailable = int(
            self.quarantined.sum()
        )

        if unavailable == 0:

            mode = "normal"

        elif unavailable == 1:

            mode = "degraded"

        else:

            mode = "fallback"


        diagnostics = {

            "standard_restored":
                standard_restored.copy(),

            "rescue_restored":
                rescue_restored.copy(),

            "blocked_unknown_risk":
                blocked_unknown.copy(),

            "blocked_standard_dwell":
                blocked_standard_dwell.copy(),

            "blocked_ordinary_risk":
                blocked_ordinary_risk.copy(),

            "recurrent_sensor":
                recurrent.copy(),

            "recent_onsets":
                self.recent_onsets.copy(),

            "healthy_streak":
                self.healthy_streak.copy(),

            "low_risk_streak":
                self.low_risk_streak.copy(),

            "standard_required_dwell":
                standard_required.copy(),

            "rescue_required_dwell":
                rescue_required.copy()
        }

        # Trusted sensors no longer accumulate
        # restoration eligibility.

        self.healthy_streak[
            ~self.quarantined
        ] = 0

        self.low_risk_streak[
            ~self.quarantined
        ] = 0

        self.previous_observed = observed.copy()

        self.processed_steps += 1

        return {

            "mode": mode,

            "quarantined":
                self.quarantined.copy(),

            "restored":
                restored.copy(),

            "fallback_restored":
                rescue_restored.copy(),

            "diagnostics":
                diagnostics
        }

