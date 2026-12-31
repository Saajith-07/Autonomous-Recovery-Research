import numpy as np

HISTORY = 60
QUALITY_THRESHOLD = -3.0

MEMORY_FIELDS = [
    "observable_fault",
    "fault_count",
    "recovery_count",
    "age_since_fault",
    "age_since_recovery",
    "current_fault_duration",
    "current_healthy_duration",
    "previous_fault_duration",
    "previous_inter_onset_gap",
    "mean_recent_inter_onset_gap",
    "std_recent_inter_onset_gap",
    "mean_recent_fault_duration",
    "fault_fraction_60",
    "fault_fraction_300",
    "fault_fraction_600",
    "onset_count_60",
    "onset_count_300",
    "onset_count_600"
]

def observable_faults(x):

    received = x[:, :, 0] >= 0.5
    valid = x[:, :, 3] >= 0.5

    fault = (~received) | (~valid)

    # Conservative quality-based detection.
    # Radar zero detections alone are not failures.

    fault[:, :2] |= (
        valid[:, :2]
        & (x[:, :2, 2] < QUALITY_THRESHOLD)
    )

    return fault

def recurrence_memory(x):

    n = len(x)

    fault = observable_faults(x)

    previous = np.vstack([
        np.zeros((1, 3), dtype=bool),
        fault[:-1]
    ])

    onsets = fault & ~previous
    recoveries = ~fault & previous

    result = np.zeros(
        (n, 3, len(MEMORY_FIELDS)),
        dtype=np.float32
    )

    for s in range(3):

        last_onset = None
        last_recovery = None

        fault_count = 0
        recovery_count = 0

        fault_run = 0
        healthy_run = 0

        gaps = []
        durations = []

        fault_prefix = np.concatenate([
            [0],
            np.cumsum(fault[:, s])
        ])

        onset_prefix = np.concatenate([
            [0],
            np.cumsum(onsets[:, s])
        ])

        for t in range(n):

            if onsets[t, s]:

                if last_onset is not None:

                    gaps.append(
                        t - last_onset
                    )

                last_onset = t
                fault_count += 1

            if recoveries[t, s]:

                durations.append(fault_run)

                last_recovery = t
                recovery_count += 1

            if fault[t, s]:

                fault_run += 1
                healthy_run = 0

            else:

                healthy_run += 1
                fault_run = 0

            recent_gaps = gaps[-5:]
            recent_durations = durations[-5:]

            values = [
                float(fault[t, s]),
                fault_count,
                recovery_count,
                -1 if last_onset is None
                else t - last_onset,
                -1 if last_recovery is None
                else t - last_recovery,
                fault_run,
                healthy_run,
                durations[-1] if durations else -1,
                gaps[-1] if gaps else -1,
                np.mean(recent_gaps)
                if recent_gaps else -1,
                np.std(recent_gaps)
                if recent_gaps else -1,
                np.mean(recent_durations)
                if recent_durations else -1
            ]

            for window in [60, 300, 600]:

                start = max(0, t - window + 1)

                count = (
                    fault_prefix[t + 1]
                    - fault_prefix[start]
                )

                values.append(
                    count / (t - start + 1)
                )

            for window in [60, 300, 600]:

                start = max(0, t - window + 1)

                count = (
                    onset_prefix[t + 1]
                    - onset_prefix[start]
                )

                values.append(count)

            result[t, s] = values

    joint_fault = fault.sum(axis=1)

    simultaneous = (
        joint_fault >= 2
    ).astype(np.float32)

    cross_sensor = np.column_stack([
        joint_fault,
        simultaneous,
        onsets.sum(axis=1),
        recoveries.sum(axis=1)
    ]).astype(np.float32)

    return np.concatenate([
        result.reshape(n, -1),
        cross_sensor
    ], axis=1)

def build_features(x, time_index, sensor_index,
                   include_memory=True):

    flat = x.reshape(len(x), 15)

    time_index = np.asarray(
        time_index, dtype=np.int64
    )

    sensor_index = np.asarray(
        sensor_index, dtype=np.int64
    )

    assert (time_index >= HISTORY - 1).all()

    frame_index = (
        time_index[:, None]
        + np.arange(-HISTORY + 1, 1)[None, :]
    )

    historical = flat[frame_index]

    current = flat[time_index]

    recent = historical[:, -10:, :]

    received_history = historical[
        :, :, [0, 5, 10]
    ]

    missing = received_history < 0.5

    transitions = np.sum(
        received_history[:, 1:]
        != received_history[:, :-1],
        axis=1
    )

    age = np.where(
        missing.any(axis=1),
        np.argmax(
            missing[:, ::-1, :],
            axis=1
        ),
        HISTORY
    )

    identity = np.eye(
        3, dtype=np.float32
    )[sensor_index]

    features = [
        current,
        identity,
        historical.mean(axis=1),
        historical.std(axis=1),
        historical.min(axis=1),
        historical.max(axis=1),
        recent.mean(axis=1),
        missing.mean(axis=1),
        transitions,
        age
    ]

    if include_memory:

        memory = recurrence_memory(x)

        features.append(
            memory[time_index]
        )

    result = np.concatenate(
        features, axis=1
    ).astype(np.float32)

    assert np.isfinite(result).all()

    return result
