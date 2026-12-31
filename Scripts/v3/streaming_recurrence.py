from collections import deque

import numpy as np

from recurrence_memory import (
    observable_faults,
    build_features
)


class StreamingRecurrence:

    def __init__(self):

        self.t = -1

        self.frames = deque(maxlen=60)

        self.fault_history = deque(maxlen=600)
        self.onset_history = deque(maxlen=600)

        self.windows = (60, 300, 600)

        self.fault_totals = np.zeros(
            (3, 3), dtype=np.int64
        )

        self.onset_totals = np.zeros(
            (3, 3), dtype=np.int64
        )

        self.previous = np.zeros(3, dtype=bool)

        self.last_onset = [-1] * 3
        self.last_recovery = [-1] * 3

        self.fault_count = [0] * 3
        self.recovery_count = [0] * 3

        self.fault_run = [0] * 3
        self.healthy_run = [0] * 3

        self.gaps = [
            deque(maxlen=5) for _ in range(3)
        ]

        self.durations = [
            deque(maxlen=5) for _ in range(3)
        ]

    def update(self, observation):

        observation = np.asarray(observation)

        assert observation.shape == (3, 5)
        assert np.isfinite(observation).all()

        self.t += 1

        t = self.t

        self.frames.append(observation.copy())

        fault = observable_faults(
            observation[None, :, :]
        )[0]

        onsets = fault & ~self.previous

        recoveries = ~fault & self.previous

        for i, window in enumerate(self.windows):

            self.fault_totals[i] += fault

            self.onset_totals[i] += onsets

            if len(self.fault_history) >= window:

                self.fault_totals[i] -= (
                    self.fault_history[-window]
                )

                self.onset_totals[i] -= (
                    self.onset_history[-window]
                )

        self.fault_history.append(fault.copy())

        self.onset_history.append(onsets.copy())

        memory = np.zeros(
            (3, 18), dtype=np.float32
        )

        for s in range(3):

            if onsets[s]:

                if self.last_onset[s] >= 0:

                    self.gaps[s].append(
                        t - self.last_onset[s]
                    )

                self.last_onset[s] = t

                self.fault_count[s] += 1

            if recoveries[s]:

                self.durations[s].append(
                    self.fault_run[s]
                )

                self.last_recovery[s] = t

                self.recovery_count[s] += 1

            if fault[s]:

                self.fault_run[s] += 1
                self.healthy_run[s] = 0

            else:

                self.healthy_run[s] += 1
                self.fault_run[s] = 0

            gaps = self.gaps[s]

            durations = self.durations[s]

            values = [
                float(fault[s]),
                self.fault_count[s],
                self.recovery_count[s],
                -1 if self.last_onset[s] < 0
                else t - self.last_onset[s],
                -1 if self.last_recovery[s] < 0
                else t - self.last_recovery[s],
                self.fault_run[s],
                self.healthy_run[s],
                durations[-1] if durations else -1,
                gaps[-1] if gaps else -1,
                np.mean(gaps) if gaps else -1,
                np.std(gaps) if gaps else -1,
                np.mean(durations) if durations else -1
            ]

            for i, window in enumerate(self.windows):

                values.append(
                    self.fault_totals[i, s] /
                    min(t + 1, window)
                )

            for i in range(3):

                values.append(
                    self.onset_totals[i, s]
                )

            memory[s] = values

        joint_fault = int(fault.sum())

        cross_sensor = np.array([
            joint_fault,
            int(joint_fault >= 2),
            int(onsets.sum()),
            int(recoveries.sum())
        ], dtype=np.float32)

        self.previous = fault.copy()

        if len(self.frames) < 60:

            return None

        history = np.stack(self.frames)

        short_features = build_features(
            history,
            np.array([59, 59, 59]),
            np.array([0, 1, 2]),
            include_memory=False
        )

        full_memory = np.concatenate([
            memory.reshape(-1),
            cross_sensor
        ])

        features = np.concatenate([
            short_features,
            np.repeat(
                full_memory[None, :],
                3,
                axis=0
            )
        ], axis=1).astype(np.float32)

        assert features.shape == (3, 160)

        return features
