from collections import deque

import numpy as np

from recurrence_memory import (
    observable_faults,
    build_features
)

HISTORY = 60
HORIZON = 20

WINDOWS = (10, 30, 60, 120, 300, 600)

STATE_FIELDS = [
    "observed_fault",
    "has_fault_history",
    "healthy_age_log",
    "fault_age_log",
    "age_since_onset_log",
    "completed_gap_count_log",
    "median_gap_log",
    "mean_gap_log",
    "gap_std_log",
    "minimum_gap_log",
    "maximum_gap_log",
    "last_gap_log",
    "age_to_median_gap",
    "empirical_risk_20",
    "hazard_support_log",
    "hazard_support_fraction"
]

STATE_FIELDS += [
    f"fault_fraction_{w}"
    for w in WINDOWS
]

STATE_FIELDS += [
    f"onset_rate_{w}"
    for w in WINDOWS
]

CROSS_FIELDS = [
    "observed_fault",
    "has_fault_history",
    "age_since_onset_log",
    "empirical_risk_20",
    "hazard_support_log",
    "fault_fraction_60",
    "onset_rate_60"
]


def causal_sensor_state(x):

    x = np.asarray(x)

    assert x.ndim == 3
    assert x.shape[1:] == (3, 5)
    assert np.isfinite(x).all()

    n = len(x)

    faults = observable_faults(x)

    previous = np.vstack([
        np.zeros((1, 3), dtype=bool),
        faults[:-1]
    ])

    onsets = faults & ~previous

    state = np.zeros(
        (n, 3, len(STATE_FIELDS)),
        dtype=np.float32
    )

    for sensor in range(3):

        gaps = deque(maxlen=12)

        seen_fault = False

        healthy_age = 0
        fault_age = 0

        last_onset = None

        fault_prefix = np.concatenate([
            [0],
            np.cumsum(faults[:, sensor])
        ])

        onset_prefix = np.concatenate([
            [0],
            np.cumsum(onsets[:, sensor])
        ])

        for t in range(n):

            current_fault = bool(
                faults[t, sensor]
            )

            if onsets[t, sensor]:

                # Record only completed, previously
                # observed healthy intervals.

                if seen_fault and healthy_age > 0:

                    gaps.append(healthy_age)

                seen_fault = True

                last_onset = t

            if current_fault:

                fault_age += 1

                healthy_age = 0

            else:

                healthy_age += 1

                fault_age = 0

            history = np.asarray(
                gaps,
                dtype=np.float64
            )

            if len(history):

                median_gap = float(
                    np.median(history)
                )

                mean_gap = float(
                    history.mean()
                )

                std_gap = float(
                    history.std()
                )

                minimum_gap = float(
                    history.min()
                )

                maximum_gap = float(
                    history.max()
                )

                last_gap = float(
                    history[-1]
                )

            else:

                median_gap = 0.0
                mean_gap = 0.0
                std_gap = 0.0
                minimum_gap = 0.0
                maximum_gap = 0.0
                last_gap = 0.0

            if (
                seen_fault
                and not current_fault
                and len(history)
            ):

                # Condition on historical gaps that
                # survived to the current healthy age.

                at_risk = (
                    history >= healthy_age
                )

                events = (
                    at_risk
                    & (
                        history <
                        healthy_age + HORIZON
                    )
                )

                support = int(
                    at_risk.sum()
                )

                # Fixed smoothing avoids unsupported
                # extreme empirical estimates.

                empirical_risk = (
                    int(events.sum()) + 1
                ) / (
                    support + 2
                )

                support_fraction = (
                    support / len(history)
                )

            else:

                empirical_risk = 0.5
                support = 0
                support_fraction = 0.0

            onset_age = (
                -1
                if last_onset is None
                else np.log1p(
                    t - last_onset
                )
            )

            values = [
                float(current_fault),

                float(seen_fault),

                np.log1p(healthy_age),

                np.log1p(fault_age),

                onset_age,

                np.log1p(len(history)),

                np.log1p(median_gap),

                np.log1p(mean_gap),

                np.log1p(std_gap),

                np.log1p(minimum_gap),

                np.log1p(maximum_gap),

                np.log1p(last_gap),

                min(
                    healthy_age /
                    max(median_gap, 1),
                    25.0
                ),

                empirical_risk,

                np.log1p(support),

                support_fraction
            ]

            for w in WINDOWS:

                start = max(
                    0,
                    t - w + 1
                )

                observations = (
                    t - start + 1
                )

                count = (
                    fault_prefix[t + 1]
                    - fault_prefix[start]
                )

                values.append(
                    count / observations
                )

            for w in WINDOWS:

                start = max(
                    0,
                    t - w + 1
                )

                observations = (
                    t - start + 1
                )

                count = (
                    onset_prefix[t + 1]
                    - onset_prefix[start]
                )

                values.append(
                    60 * count / observations
                )

            state[t, sensor] = values

    assert np.isfinite(state).all()

    return state


def feature_names(variant):

    local = (
        ["camera_id", "lidar_id", "radar_id"]
        + [
            f"current_channel_{i}"
            for i in range(4)
        ]
        + [
            f"history_{stat}_channel_{i}"
            for stat in [
                "mean", "std", "min",
                "max", "recent_mean"
            ]
            for i in range(4)
        ]
        + STATE_FIELDS
    )

    cross = [
        f"other_{stat}_{field}"
        for stat in ["mean", "max"]
        for field in CROSS_FIELDS
    ]

    if variant == "target_local":

        return local

    if variant == "target_cross":

        return local + cross

    if variant == "hybrid":

        return (
            local + cross
            + [
                f"legacy_short_{i}"
                for i in range(102)
            ]
        )

    if variant == "legacy_full":

        return [
            f"legacy_full_{i}"
            for i in range(160)
        ]

    if variant == "legacy_short":

        return [
            f"legacy_short_{i}"
            for i in range(102)
        ]

    raise ValueError(variant)


def encode_features(x, t, s, variant):

    x = np.asarray(x)

    t = np.asarray(t, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)

    assert t.ndim == s.ndim == 1
    assert len(t) == len(s)
    assert len(t) > 0
    assert (t >= HISTORY - 1).all()
    assert (t < len(x)).all()
    assert ((s >= 0) & (s < 3)).all()

    if variant == "legacy_full":

        return build_features(
            x, t, s,
            include_memory=True
        )

    if variant == "legacy_short":

        return build_features(
            x, t, s,
            include_memory=False
        )

    state = causal_sensor_state(x)

    frames = (
        t[:, None]
        + np.arange(-HISTORY + 1, 1)[None, :]
    )

    history = x[
        frames,
        s[:, None],
        :4
    ]

    recent = history[:, -10:]

    local = np.concatenate([
        np.eye(
            3,
            dtype=np.float32
        )[s],

        x[t, s, :4],

        history.mean(axis=1),

        history.std(axis=1),

        history.min(axis=1),

        history.max(axis=1),

        recent.mean(axis=1),

        state[t, s]
    ], axis=1)

    if variant == "target_local":

        result = local

    else:

        indices = np.asarray([
            STATE_FIELDS.index(field)
            for field in CROSS_FIELDS
        ])

        other_sensors = (
            np.arange(3)[None, :]
            != s[:, None]
        )

        other_state = state[t][
            other_sensors
        ].reshape(
            len(t), 2, len(STATE_FIELDS)
        )

        selected = other_state[:, :, indices]

        cross = np.concatenate([
            selected.mean(axis=1),
            selected.max(axis=1)
        ], axis=1)

        result = np.concatenate([
            local,
            cross
        ], axis=1)

        if variant == "hybrid":

            short = build_features(
                x, t, s,
                include_memory=False
            )

            result = np.concatenate([
                result,
                short
            ], axis=1)

        elif variant != "target_cross":

            raise ValueError(variant)

    result = result.astype(np.float32)

    assert result.shape[1] == len(
        feature_names(variant)
    )

    assert np.isfinite(result).all()

    return result
