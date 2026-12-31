import numpy as np

from adaptive_recovery_supervisor import (
    AdaptiveRecoverySupervisor
)


class SelectiveRecoverySupervisor:

    """
    Experimental extension of the frozen
    adaptive diagnostic anchor.

    Only current observable faults, causal
    history and calibrated risk scores
    are accepted by this interface.

    No oracle labels or future observations
    are used in recovery decisions.
    """

    def __init__(
        self,
        base_parameters,
        selective_rescue_enabled=True,
        selective_v5_risk_threshold=0.15,
        selective_v4_risk_ceiling=0.30,
        minimum_fallback_frames=15,
        selective_low_risk_confirmations=5,
        minimum_selective_healthy_dwell=15,
        require_exactly_two_quarantined_sensors=True,
        maximum_selective_restorations_per_frame=1,
        require_finite_dual_model_risks=True,
        preserve_recurrence_extra_dwell=True
    ):

        self.base = AdaptiveRecoverySupervisor(
            **base_parameters
        )

        self.enabled = bool(
            selective_rescue_enabled
        )

        self.v5_threshold = float(
            selective_v5_risk_threshold
        )

        self.v4_ceiling = float(
            selective_v4_risk_ceiling
        )

        self.minimum_fallback = int(
            minimum_fallback_frames
        )

        self.confirmations = int(
            selective_low_risk_confirmations
        )

        self.minimum_dwell = int(
            minimum_selective_healthy_dwell
        )

        assert require_exactly_two_quarantined_sensors

        assert maximum_selective_restorations_per_frame == 1

        assert require_finite_dual_model_risks

        assert preserve_recurrence_extra_dwell

        assert 0 <= self.v5_threshold <= 1

        assert 0 <= self.v4_ceiling <= 1

        assert np.isfinite(self.v5_threshold)

        assert np.isfinite(self.v4_ceiling)

        assert self.minimum_fallback >= 1

        assert self.confirmations >= 1

        assert self.minimum_dwell >= self.base.rescue_dwell

        self.fallback_streak = 0

        self.selective_streak = np.zeros(
            3, dtype=np.int64
        )

        self.selective_restorations = 0

        self.processed_steps = 0


    def step(
        self,
        observed_faults,
        risk_v4=None,
        risk_v5=None
    ):

        observed = np.asarray(
            observed_faults,
            dtype=bool
        )

        if observed.shape != (3,):
            raise ValueError(
                "Expected three observable fault flags"
            )

        p4 = self.base.normalize_risk(risk_v4)

        p5 = self.base.normalize_risk(risk_v5)

        known = (

            np.isfinite(p4)

            & np.isfinite(p5)

            & (p4 >= 0)

            & (p4 <= 1)

            & (p5 >= 0)

            & (p5 <= 1)
        )

        previous = self.base.quarantined.copy()


        # Execute the original adaptive supervisor first.

        original = self.base.step(
            observed,
            p4,
            p5
        )

        diagnostics = original["diagnostics"]

        q = original["quarantined"].copy()

        standard = diagnostics[
            "standard_restored"
        ].copy()

        base_rescue = diagnostics[
            "rescue_restored"
        ].copy()


        # Count uninterrupted fallback frames.
        # The current unresolved fallback frame
        # contributes to the duration.

        if original["mode"] == "fallback":

            self.fallback_streak += 1

        else:

            self.fallback_streak = 0


        # Selective evidence must remain uninterrupted.
        # A missing, invalid or high-risk prediction
        # resets the corresponding sensor confirmation.

        eligible_risk = (

            q

            & ~observed

            & known

            & (p4 <= self.v4_ceiling)

            & (p5 <= self.v5_threshold)
        )

        self.selective_streak = np.where(

            eligible_risk,

            self.selective_streak + 1,

            0
        )


        # Retain the original recurrence memory
        # and extra dwell requirement.

        extra_dwell = (

            diagnostics["recurrent_sensor"]
            .astype(np.int64)

            * self.base.recurrence_extra_dwell
        )

        required_dwell = (

            self.minimum_dwell

            + extra_dwell
        )

        healthy_streak = diagnostics[
            "healthy_streak"
        ].copy()

        selective_eligible = (

            eligible_risk

            & (
                healthy_streak

                >= required_dwell
            )

            & (
                self.selective_streak

                >= self.confirmations
            )
        )

        selective = np.zeros(
            3, dtype=bool
        )

        evaluated_fallback_duration = (
            self.fallback_streak
        )


        # Additional recovery is considered only
        # when it can directly exit fallback.
        #
        # Do not combine a base fallback rescue
        # with an additional selective rescue
        # in the same control frame.

        if (

            self.enabled

            and original["mode"] == "fallback"

            and int(q.sum()) == 2

            and not base_rescue.any()

            and self.fallback_streak
                >= self.minimum_fallback
        ):

            candidates = np.flatnonzero(
                selective_eligible
            )

            if len(candidates):

                selected = min(

                    candidates,

                    key=lambda sensor: (

                        float(p5[sensor]),

                        float(p4[sensor]),

                        -int(
                            healthy_streak[sensor]
                        ),

                        int(sensor)
                    )
                )

                selective[selected] = True

                q[selected] = False

                # Update the underlying supervisor
                # state consistently for the next frame.

                self.base.quarantined[selected] = False

                self.base.healthy_streak[selected] = 0

                self.base.low_risk_streak[selected] = 0

                self.selective_restorations += 1


        restored = (

            standard

            | base_rescue

            | selective
        )

        all_rescue = (

            base_rescue

            | selective
        )


        # Enforce mandatory recovery invariants.

        assert not np.any(
            observed & ~q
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

        assert not np.any(
            restored & q
        )

        assert selective.sum() <= 1

        assert all_rescue.sum() <= 1

        assert np.array_equal(

            q,

            self.base.quarantined
        )

        if selective.any():

            assert original["mode"] == "fallback"

            assert original["quarantined"].sum() == 2

            assert q.sum() == 1

            assert not base_rescue.any()

            assert np.all(

                p4[selective]

                <= self.v4_ceiling
            )

            assert np.all(

                p5[selective]

                <= self.v5_threshold
            )

            assert np.all(

                healthy_streak[selective]

                >= required_dwell[selective]
            )

            assert np.all(

                self.selective_streak[selective]

                >= self.confirmations
            )

            assert (

                evaluated_fallback_duration

                >= self.minimum_fallback
            )


        unavailable = int(q.sum())

        if unavailable == 0:

            mode = "normal"

        elif unavailable == 1:

            mode = "degraded"

        else:

            mode = "fallback"


        # Preserve the original replay interface.
        # Expose the additional restoration category.

        diagnostics["base_rescue_restored"] = (
            base_rescue.copy()
        )

        diagnostics["selective_restored"] = (
            selective.copy()
        )

        diagnostics["rescue_restored"] = (
            all_rescue.copy()
        )

        diagnostics["selective_eligible"] = (
            selective_eligible.copy()
        )

        diagnostics["selective_confirmation_streak"] = (
            self.selective_streak.copy()
        )

        diagnostics["selective_required_dwell"] = (
            required_dwell.copy()
        )

        diagnostics["fallback_duration_before_rescue"] = (
            evaluated_fallback_duration
        )

        for name in (

            "blocked_unknown_risk",

            "blocked_standard_dwell",

            "blocked_ordinary_risk"
        ):

            diagnostics[name] &= q

        self.selective_streak[~q] = 0

        if mode != "fallback":

            self.fallback_streak = 0

        self.processed_steps += 1

        return {

            "mode": mode,

            "quarantined": q.copy(),

            "restored": restored.copy(),

            "fallback_restored":
                all_rescue.copy(),

            "selective_restored":
                selective.copy(),

            "diagnostics": diagnostics
        }

