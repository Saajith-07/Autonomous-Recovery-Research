import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import observable_faults

DATA = ROOT / "Datasets/processed/research_dataset"

OUT = ROOT / "Datasets/processed/v4/diverse_faults"

RESULTS = ROOT / "Results/v4/development_data"

SENSORS = ["camera", "lidar", "radar"]

TRAIN_FAMILIES = [
    "renewal_exponential",
    "renewal_lognormal",
    "jittered_periodic",
    "persistent_bursts",
    "shared_shocks",
    "gradual_cycles"
]

HOLDOUT_FAMILIES = [
    "holdout_weibull",
    "holdout_cross_sensor_cascade"
]

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

development = manifest[
    manifest["split"].isin([
        "train", "validation"
    ])
    & (manifest["scenario"] == "healthy")
].copy()

train_parents = set(
    development.loc[
        development["split"] == "train",
        "parent_episode_id"
    ]
)

validation_parents = set(
    development.loc[
        development["split"] == "validation",
        "parent_episode_id"
    ]
)

assert len(train_parents) == 12

assert len(validation_parents) == 8

assert train_parents.isdisjoint(
    validation_parents
)

scaler = json.loads(
    (DATA / "training_scaler.json").read_text()
)

assert set(
    scaler["fit_episode_ids"]
) == train_parents

print("[PASS] Independent development parents")
print("[PASS] Original training-only scaler")
print("[PASS] Previous held-out tests excluded")


def seed_for(name):

    digest = hashlib.sha256(
        name.encode()
    ).digest()

    return int.from_bytes(
        digest[:8],
        "little"
    )


def schedule(n, family, rng):

    severity = np.zeros(
        (n, 3),
        dtype=np.float32
    )

    mode = np.zeros(
        (n, 3),
        dtype=np.int8
    )

    def event(sensor, start, duration, kind):

        start = max(0, int(start))

        end = min(n, start + int(duration))

        length = end - start

        if length <= 0:
            return

        if kind == 1:

            values = np.ones(
                length,
                dtype=np.float32
            )

        elif kind == 2:

            peak = float(
                rng.uniform(0.65, 0.99)
            )

            rise = max(
                1, length // 2
            )

            values = np.concatenate([
                np.linspace(
                    0.05, peak, rise
                ),
                np.linspace(
                    peak,
                    0.05,
                    length - rise
                )
            ]).astype(np.float32)

        else:

            raise ValueError(kind)

        current = severity[
            start:end, sensor
        ]

        update = values > current

        severity[start:end, sensor] = np.maximum(
            current,
            values
        )

        mode[start:end, sensor][update] = kind

    selected = rng.choice(
        3,
        size=int(rng.integers(1, 4)),
        replace=False
    )

    if family == "shared_shocks":

        t = int(rng.integers(65, 170))

        scale = float(
            rng.uniform(20, 170)
        )

        while t < n - 30:

            affected = rng.choice(
                3,
                size=int(rng.integers(2, 4)),
                replace=False
            )

            duration = int(
                rng.integers(4, 40)
            )

            for sensor in affected:

                event(
                    int(sensor),
                    t + int(rng.integers(-4, 5)),
                    duration,
                    1 if rng.random() < 0.8 else 2
                )

            gap = int(
                np.clip(
                    rng.exponential(scale),
                    3, 360
                )
            )

            t += duration + gap

    elif family == "holdout_cross_sensor_cascade":

        t = int(rng.integers(65, 160))

        scale = float(
            rng.uniform(25, 160)
        )

        while t < n - 30:

            first = int(rng.integers(0, 3))

            duration = int(
                rng.integers(5, 30)
            )

            event(
                first, t, duration, 1
            )

            if rng.random() < 0.7:

                second = (
                    first + int(rng.integers(1, 3))
                ) % 3

                event(
                    second,
                    t + int(rng.integers(3, 30)),
                    int(rng.integers(4, 35)),
                    1 if rng.random() < 0.7 else 2
                )

            gap = int(
                np.clip(
                    rng.lognormal(
                        np.log(scale), 0.9
                    ),
                    5, 360
                )
            )

            t += duration + gap

    else:

        for sensor in selected:

            t = int(
                rng.integers(65, 190)
            )

            scale = float(
                rng.uniform(15, 150)
            )

            period = float(
                rng.uniform(20, 220)
            )

            regime = bool(
                rng.integers(0, 2)
            )

            weibull_shape = float(
                rng.uniform(0.6, 2.2)
            )

            while t < n - 30:

                duration = int(
                    rng.integers(3, 40)
                )

                kind = (
                    1
                    if rng.random() < 0.8
                    else 2
                )

                if family == "renewal_exponential":

                    gap = rng.exponential(scale)

                elif family == "renewal_lognormal":

                    gap = rng.lognormal(
                        np.log(scale),
                        rng.uniform(0.5, 1.3)
                    )

                elif family == "jittered_periodic":

                    gap = rng.normal(
                        period,
                        period * 0.25
                    )

                elif family == "persistent_bursts":

                    if rng.random() < 0.25:

                        regime = not regime

                    gap = (
                        rng.integers(3, 35)
                        if regime
                        else rng.integers(50, 310)
                    )

                elif family == "gradual_cycles":

                    duration = int(
                        rng.integers(25, 100)
                    )

                    kind = 2

                    gap = rng.uniform(10, 330)

                elif family == "holdout_weibull":

                    gap = (
                        scale
                        * rng.weibull(weibull_shape)
                    )

                else:

                    raise ValueError(family)

                gap = int(
                    np.clip(gap, 3, 400)
                )

                event(
                    int(sensor),
                    t,
                    duration,
                    kind
                )

                t += duration + gap

    return severity, mode


def apply_faults(original, severity, mode):

    x = original.copy()

    for j, sensor in enumerate(SENSORS):

        dropout = mode[:, j] == 1

        x[dropout, j, :4] = 0

        degraded = (
            (mode[:, j] == 2)
            & (original[:, j, 3] >= 0.5)
        )

        params = scaler["sensor_parameters"][sensor]

        qp = params["quality"]
        bp = params["bytes"]

        quality = np.maximum(
            np.expm1(
                original[degraded, j, 2]
                * qp["scale"]
                + qp["median"]
            ),
            0
        )

        quality *= (
            1 - 0.8 * severity[degraded, j]
        )

        if sensor != "camera":

            quality = np.floor(quality)

            raw_bytes = quality * 16

            x[degraded, j, 1] = (
                np.log1p(raw_bytes)
                - bp["median"]
            ) / bp["scale"]

        x[degraded, j, 2] = (
            np.log1p(quality)
            - qp["median"]
        ) / qp["scale"]

    assert np.isfinite(x).all()

    assert np.array_equal(
        original[:, :, 4],
        x[:, :, 4]
    )

    return x


def labels(severity, x):

    active = severity >= 0.5

    observed = observable_faults(x)

    onset = active & ~np.vstack([
        np.zeros((1, 3), dtype=bool),
        active[:-1]
    ])

    target = np.full(
        active.shape,
        -1,
        dtype=np.int8
    )

    observed_eligible = np.zeros(
        active.shape,
        dtype=bool
    )

    healthy_age = np.zeros(
        active.shape,
        dtype=np.int32
    )

    for sensor in range(3):

        seen = False

        seen_observed = False

        true_streak = 0

        observed_streak = 0

        for t in range(len(active)):

            if active[t, sensor]:

                seen = True

                true_streak = 0

            else:

                true_streak += 1

            if observed[t, sensor]:

                seen_observed = True

                observed_streak = 0

            else:

                observed_streak += 1

            healthy_age[t, sensor] = observed_streak

            valid_horizon = (
                t >= 59
                and t + 20 < len(active)
            )

            if (
                valid_horizon
                and seen
                and not active[t, sensor]
                and true_streak >= 5
            ):

                target[t, sensor] = int(
                    onset[
                        t + 1:t + 21,
                        sensor
                    ].any()
                )

            observed_eligible[t, sensor] = (
                valid_horizon
                and seen_observed
                and not observed[t, sensor]
                and observed_streak >= 5
            )

    aligned = (
        observed_eligible
        & (target >= 0)
    )

    assert not np.any(
        active & (target >= 0)
    )

    late = (
        aligned
        & (healthy_age > 160)
    )

    return (
        active,
        onset,
        target,
        observed_eligible,
        aligned,
        late
    )


print("===== GENERATING DIVERSE FAULT FAMILIES =====")

records = []

for entry in development.to_dict("records"):

    with np.load(
        ROOT / entry["observation_path"],
        allow_pickle=False
    ) as file:

        original = file["x"]

    families = TRAIN_FAMILIES.copy()

    if entry["split"] == "validation":

        families += HOLDOUT_FAMILIES

    for family in families:

        name = (
            entry["parent_episode_id"]
            + "__v4_"
            + family
        )

        seed = seed_for(name)

        rng = np.random.default_rng(seed)

        severity, mode = schedule(
            len(original),
            family,
            rng
        )

        x = apply_faults(
            original,
            severity,
            mode
        )

        (
            active,
            onset,
            target,
            observable_eligible,
            aligned,
            late
        ) = labels(severity, x)

        folder = (
            OUT /
            entry["split"] /
            name
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        observation_path = (
            folder / "observations.npz"
        )

        label_path = folder / "labels.npz"

        np.savez_compressed(
            observation_path,
            x=x
        )

        np.savez_compressed(
            label_path,
            severity=severity,
            fault_mode=mode,
            failure_active=active,
            failure_onset=onset,
            recurrence_target=target,
            recovery_eligible=target >= 0,
            observable_eligible=observable_eligible,
            aligned_eligible=aligned
        )

        records.append({
            "episode_id": name,
            "parent_episode_id":
                entry["parent_episode_id"],

            "split": entry["split"],
            "scenario": family,
            "fault_seed": str(seed),

            "observation_path":
                str(observation_path.relative_to(ROOT)),

            "label_path":
                str(label_path.relative_to(ROOT)),

            "eligible_targets":
                int((target >= 0).sum()),

            "positive_targets":
                int((target == 1).sum()),

            "observable_aligned_targets":
                int(aligned.sum()),

            "late_age_targets":
                int(late.sum()),

            "late_age_positive_targets":
                int((late & (target == 1)).sum()),

            "observation_sha256":
                hashlib.sha256(
                    observation_path.read_bytes()
                ).hexdigest(),

            "label_sha256":
                hashlib.sha256(
                    label_path.read_bytes()
                ).hexdigest()
        })

        print(
            "[PASS]", name,
            "| targets:",
            int((target >= 0).sum()),
            flush=True
        )

dataset = pd.DataFrame(records)

assert len(dataset) == 136

assert dataset["episode_id"].is_unique

assert len(
    dataset[dataset["split"] == "train"]
) == 72

assert len(
    dataset[dataset["split"] == "validation"]
) == 64

assert not (
    (dataset["split"] == "train")
    & dataset["scenario"].isin(
        HOLDOUT_FAMILIES
    )
).any()

dataset.to_csv(
    OUT / "dataset_manifest.csv",
    index=False
)

print("===== FAULT FAMILY DISTRIBUTION =====")

summary = dataset.groupby([
    "split",
    "scenario"
]).agg(
    episodes=("episode_id", "size"),
    targets=("eligible_targets", "sum"),
    positives=("positive_targets", "sum"),
    aligned_targets=(
        "observable_aligned_targets", "sum"
    ),
    late_targets=(
        "late_age_targets", "sum"
    ),
    late_positives=(
        "late_age_positive_targets", "sum"
    )
).reset_index()

summary["positive_rate"] = (
    summary["positives"]
    / summary["targets"].replace(0, np.nan)
)

summary["late_age_positive_rate"] = (
    summary["late_positives"]
    / summary["late_targets"].replace(0, np.nan)
)

assert (summary["positives"] > 0).all()

assert (
    summary["targets"] > summary["positives"]
).all()

summary.to_csv(
    RESULTS / "fault_family_distribution.csv",
    index=False
)

print(
    summary.round(4).to_string(
        index=False
    )
)

report = {
    "completed_implementation_step": 68,
    "training_parent_episodes": 12,
    "validation_parent_episodes": 8,
    "training_derived_episodes": 72,
    "validation_derived_episodes": 64,
    "total_new_derived_episodes": len(dataset),
    "training_fault_families": TRAIN_FAMILIES,
    "heldout_validation_families": HOLDOUT_FAMILIES,
    "training_targets": int(
        dataset.loc[
            dataset["split"] == "train",
            "eligible_targets"
        ].sum()
    ),
    "validation_targets": int(
        dataset.loc[
            dataset["split"] == "validation",
            "eligible_targets"
        ].sum()
    ),
    "ground_truth_separated_from_observations": True,
    "original_target_definition_preserved": True,
    "observable_eligibility_recorded": True,
    "vehicle_speed_features_unchanged": True,
    "previous_test_observations_loaded": False,
    "new_independent_test_required": True,
    "all_implementation_checks_passed": True
}

(RESULTS / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("STEP 68 COMPLETED SUCCESSFULLY")
