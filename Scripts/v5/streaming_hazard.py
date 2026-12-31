from collections import deque

import numpy as np

from recurrence_memory import observable_faults

from recurrence_hazard_features import (
    HISTORY,
    HORIZON,
    WINDOWS,
    STATE_FIELDS,
    CROSS_FIELDS,
    feature_names
)


class StreamingHazard:

    def __init__(self):

        self.t = -1

        self.frames = deque(maxlen=HISTORY)

        self.previous = np.zeros(3, dtype=bool)

        self.seen = np.zeros(3, dtype=bool)

        self.healthy_age = np.zeros(3, dtype=int)

        self.fault_age = np.zeros(3, dtype=int)

        self.last_onset = [None] * 3

        self.gaps = [
            deque(maxlen=12)
            for _ in range(3)
        ]

        self.fault_prefix = [
            np.zeros(3, dtype=np.int64)
        ]

        self.onset_prefix = [
            np.zeros(3, dtype=np.int64)
        ]

        self.cross_indices = np.asarray([
            STATE_FIELDS.index(field)
            for field in CROSS_FIELDS
        ])


    def update(self, observation):

        observation = np.asarray(
            observation,
            dtype=np.float32
        )

        assert observation.shape == (3, 5)
        assert np.isfinite(observation).all()

        self.t += 1

        t = self.t

        self.frames.append(observation.copy())

        faults = observable_faults(
            observation[None, :, :]
        )[0]

        onsets = faults & ~self.previous

        self.fault_prefix.append(
            self.fault_prefix[-1] + faults
        )

        self.onset_prefix.append(
            self.onset_prefix[-1] + onsets
        )

        state = np.zeros(
            (3, len(STATE_FIELDS)),
            dtype=np.float32
        )

        for s in range(3):

            if onsets[s]:

                if (
                    self.seen[s]
                    and self.healthy_age[s] > 0
                ):
                    self.gaps[s].append(
                        int(self.healthy_age[s])
                    )

                self.seen[s] = True
                self.last_onset[s] = t

            if faults[s]:

                self.fault_age[s] += 1
                self.healthy_age[s] = 0

            else:

                self.healthy_age[s] += 1
                self.fault_age[s] = 0

            gaps = np.asarray(
                self.gaps[s],
                dtype=np.float64
            )

            if len(gaps):

                median = float(np.median(gaps))
                mean = float(gaps.mean())
                std = float(gaps.std())
                minimum = float(gaps.min())
                maximum = float(gaps.max())
                last = float(gaps[-1])

            else:

                median = mean = std = 0.0
                minimum = maximum = last = 0.0

            age = int(self.healthy_age[s])

            if (
                self.seen[s]
                and not faults[s]
                and len(gaps)
            ):

                at_risk = gaps >= age

                events = (
                    at_risk
                    & (gaps < age + HORIZON)
                )

                support = int(at_risk.sum())

                risk = (
                    int(events.sum()) + 1
                ) / (support + 2)

                support_fraction = (
                    support / len(gaps)
                )

            else:

                risk = 0.5
                support = 0
                support_fraction = 0.0

            onset_age = (
                -1
                if self.last_onset[s] is None
                else np.log1p(
                    t - self.last_onset[s]
                )
            )

            values = [
                float(faults[s]),
                float(self.seen[s]),
                np.log1p(age),
                np.log1p(self.fault_age[s]),
                onset_age,
                np.log1p(len(gaps)),
                np.log1p(median),
                np.log1p(mean),
                np.log1p(std),
                np.log1p(minimum),
                np.log1p(maximum),
                np.log1p(last),
                min(age / max(median, 1), 25.0),
                risk,
                np.log1p(support),
                support_fraction
            ]

            for w in WINDOWS:

                start = max(0, t - w + 1)

                count = (
                    self.fault_prefix[t + 1][s]
                    - self.fault_prefix[start][s]
                )

                values.append(
                    count / (t - start + 1)
                )

            for w in WINDOWS:

                start = max(0, t - w + 1)

                count = (
                    self.onset_prefix[t + 1][s]
                    - self.onset_prefix[start][s]
                )

                values.append(
                    60 * count / (t - start + 1)
                )

            state[s] = values

        self.previous = faults.copy()

        if len(self.frames) < HISTORY:
            return None

        history = np.stack(
            self.frames
        ).transpose(1, 0, 2)[:, :, :4].copy()

        local = np.concatenate([
            np.eye(3, dtype=np.float32),
            observation[:, :4],
            history.mean(axis=1),
            history.std(axis=1),
            history.min(axis=1),
            history.max(axis=1),
            history[:, -10:].mean(axis=1),
            state
        ], axis=1)

        cross = []

        for s in range(3):

            other = state[
                np.arange(3) != s
            ][:, self.cross_indices]

            cross.append(
                np.concatenate([
                    other.mean(axis=0),
                    other.max(axis=0)
                ])
            )

        features = np.concatenate([
            local,
            np.stack(cross)
        ], axis=1).astype(np.float32)

        assert features.shape == (
            3,
            len(feature_names("target_cross"))
        )

        assert np.isfinite(features).all()

        return features

