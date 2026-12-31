import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

ROOT = Path.cwd()

EVAL = ROOT / "Results/v5/independent_prediction_evaluation"

DATA = ROOT / "Results/v5/independent_prediction_dataset"

PROTOCOL = ROOT / "Results/v5/independent_prediction_protocol"

OUT = ROOT / "Results/v5/independent_prediction_statistics"

OUT.mkdir(parents=True, exist_ok=True)

REPLICATES = 5000

SEED = 2027

MODELS = [
    "short_history",
    "frozen_v4",
    "v5_combined"
]

started = time.perf_counter()


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def save_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
            indent=4,
            allow_nan=False
        )
    )


def verify_hashes(hashes):

    for name, expected in hashes.items():

        path = ROOT / name

        assert path.is_file(), name

        assert sha(path) == expected, (
            "Changed artifact: " + name
        )


print("=" * 65)
print("V5 INDEPENDENT PAIRED STATISTICAL ANALYSIS")
print("=" * 65)

print("\n===== VERIFYING FROZEN EVIDENCE =====")

verification = read_json(
    EVAL / "verification.json"
)

assert verification[
    "completed_implementation_step"
] == "89D"

assert verification[
    "all_implementation_checks_passed"
]

assert verification["matched_prediction_targets"] == 270433

assert not verification[
    "model_retraining_performed"
]

assert not verification[
    "test_based_model_selection_performed"
]

prediction_path = EVAL / "matched_predictions.csv.gz"

assert sha(prediction_path) == verification[
    "matched_predictions_sha256"
]

assert sha(prediction_path) == (
    "8e21f2e4dda2073cf763f9be75ece3ee453009e2f1cfb127418628d74ea828b4"
)

protected = read_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = read_json(
    PROTOCOL / "frozen_artifacts.json"
)

dataset_hashes = read_json(
    DATA / "generated_artifact_hashes.json"
)

evaluation_hashes = read_json(
    EVAL / "source_hashes.json"
)

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(dataset_hashes)
verify_hashes(evaluation_hashes)

source_files = [
    prediction_path,
    EVAL / "verification.json",
    EVAL / "prediction_comparison.csv",
    EVAL / "primary_prediction_comparison.csv",
    EVAL / "source_hashes.json",
    DATA / "verification.json",
    PROTOCOL / "frozen_artifacts.json",
    ROOT / "Configs/v5/final_prediction_protocol.json",
    Path(__file__).resolve()
]

source_hashes = {
    str(path.relative_to(ROOT)): sha(path)
    for path in source_files
}

print("[PASS] Frozen predictions verified")
print("[PASS] Previous research artifacts preserved")
print("[PASS] Model and dataset integrity verified")

print("\n===== LOADING MATCHED PREDICTIONS =====")

df = pd.read_csv(prediction_path)

assert len(df) == 270433

assert int(df["target"].sum()) == 92459

assert df["parent_episode_id"].nunique() == 30

assert df["episode_id"].nunique() == 120

assert not df.duplicated([
    "episode_id",
    "frame_index",
    "sensor_index"
]).any()

assert df[MODELS].notna().all().all()

assert (
    (df[MODELS] >= 0)
    & (df[MODELS] <= 1)
).all().all()


def parse_boolean(value):

    if isinstance(value, (bool, np.bool_)):

        return bool(value)

    value = str(value).strip().lower()

    assert value in [
        "true", "false", "1", "0"
    ]

    return value in [
        "true", "1"
    ]


df["motion_qualified"] = (
    df["motion_qualified"].map(parse_boolean)
)

df["observable_aligned"] = (
    df["observable_aligned"].map(parse_boolean)
)

assert df.loc[
    df["motion_qualified"],
    "parent_episode_id"
].nunique() == 29

assert df["observable_aligned"].sum() == 263636

for model, key in [
    ("short_history", "short_history_ap"),
    ("frozen_v4", "v4_average_precision"),
    ("v5_combined", "v5_average_precision")
]:

    score = average_precision_score(
        df["target"],
        df[model]
    )

    assert abs(
        score - verification[key]
    ) < 1e-10

    print(
        "[PASS] AP reproduced:",
        model,
        round(score, 8)
    )


class WeightedAP:

    def __init__(
        self,
        targets,
        scores,
        parent_codes
    ):

        order = np.argsort(
            -scores,
            kind="mergesort"
        )

        sorted_scores = scores[order]

        self.targets = targets[order].astype(
            np.float64
        )

        self.parent_codes = parent_codes[order]

        self.ends = np.r_[
            np.flatnonzero(
                sorted_scores[1:]
                != sorted_scores[:-1]
            ),
            len(order) - 1
        ]

    def calculate(self, parent_counts):

        weights = parent_counts[
            self.parent_codes
        ].astype(np.float64)

        tp = np.cumsum(
            weights * self.targets
        )[self.ends]

        total = np.cumsum(
            weights
        )[self.ends]

        positives = tp[-1]

        if positives <= 0:

            return np.nan

        precision = np.divide(
            tp,
            total,
            out=np.zeros_like(tp),
            where=total > 0
        )

        increments = np.diff(
            tp,
            prepend=0.0
        )

        return float(
            np.dot(
                increments,
                precision
            ) / positives
        )


print("\n===== WEIGHTED AP IMPLEMENTATION AUDIT =====")

parents = sorted(
    df["parent_episode_id"].unique()
)

codes = pd.Categorical(
    df["parent_episode_id"],
    categories=parents
).codes

y = df["target"].to_numpy()

rng = np.random.default_rng(SEED)

for name in MODELS:

    engine = WeightedAP(
        y,
        df[name].to_numpy(),
        codes
    )

    for index in range(5):

        counts = (
            np.ones(len(parents), dtype=int)
            if index == 0
            else rng.multinomial(
                len(parents),
                np.full(
                    len(parents),
                    1 / len(parents)
                )
            )
        )

        expected = average_precision_score(
            y,
            df[name],
            sample_weight=counts[codes]
        )

        actual = engine.calculate(counts)

        assert abs(
            expected - actual
        ) < 1e-10

    print(
        "[PASS] Weighted AP matches sklearn:",
        name
    )

statistics_rows = []

distribution_frames = []


def paired_bootstrap(
    subset,
    population,
    models
):

    print(
        "\n===== BOOTSTRAP:",
        population,
        "====="
    )

    parent_ids = sorted(
        subset["parent_episode_id"].unique()
    )

    n_parents = len(parent_ids)

    parent_codes = pd.Categorical(
        subset["parent_episode_id"],
        categories=parent_ids
    ).codes

    targets = subset["target"].to_numpy()

    engines = {
        name: WeightedAP(
            targets,
            subset[name].to_numpy(),
            parent_codes
        )
        for name in models
    }

    observed = {
        name: float(
            average_precision_score(
                targets,
                subset[name]
            )
        )
        for name in models
    }

    local_rng = np.random.default_rng(SEED)

    counts = local_rng.multinomial(
        n_parents,
        np.full(
            n_parents,
            1 / n_parents
        ),
        size=REPLICATES
    )

    assert (
        counts.sum(axis=1) == n_parents
    ).all()

    np.save(
        OUT / (
            population + "_bootstrap_counts.npy"
        ),
        counts
    )

    save_json(
        OUT / (
            population + "_parent_order.json"
        ),
        parent_ids
    )

    distributions = {
        name: np.empty(
            REPLICATES,
            dtype=np.float64
        )
        for name in models
    }

    for index, weights in enumerate(counts):

        for name, engine in engines.items():

            distributions[name][index] = (
                engine.calculate(weights)
            )

        if (
            (index + 1) % 250 == 0
            or index + 1 == REPLICATES
        ):

            print(
                population,
                "| Replicates:",
                index + 1,
                "/",
                REPLICATES,
                "| Elapsed seconds:",
                round(
                    time.perf_counter() - started,
                    1
                ),
                flush=True
            )

    result = pd.DataFrame(
        distributions
    )

    result["replicate"] = np.arange(
        REPLICATES
    )

    result["population"] = population

    for comparator in models:

        if comparator == "v5_combined":

            continue

        difference = (
            distributions["v5_combined"]
            - distributions[comparator]
        )

        valid = difference[
            np.isfinite(difference)
        ]

        assert len(valid) == REPLICATES

        lower, upper = np.percentile(
            valid,
            [2.5, 97.5]
        )

        observed_difference = (
            observed["v5_combined"]
            - observed[comparator]
        )

        is_primary = (
            population == "all_parents"
            and comparator == "frozen_v4"
        )

        record = {
            "population": population,
            "scope": (
                "primary"
                if is_primary
                else "exploratory_sensitivity_or_secondary"
            ),
            "proposed_model": "v5_combined",
            "comparator": comparator,
            "independent_parents": n_parents,
            "prediction_targets": len(subset),
            "replicates": REPLICATES,
            "proposed_ap": observed[
                "v5_combined"
            ],
            "comparator_ap": observed[
                comparator
            ],
            "difference": float(
                observed_difference
            ),
            "difference_pp": float(
                100 * observed_difference
            ),
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "ci_lower_pp": float(
                100 * lower
            ),
            "ci_upper_pp": float(
                100 * upper
            ),
            "positive_interval": bool(
                lower > 0
            )
        }

        statistics_rows.append(record)

        result[
            "difference_vs_" + comparator
        ] = difference

    distribution_frames.append(result)


paired_bootstrap(
    df,
    "all_parents",
    MODELS
)

paired_bootstrap(
    df[df["motion_qualified"]].copy(),
    "motion_qualified",
    [
        "frozen_v4",
        "v5_combined"
    ]
)

statistics = pd.DataFrame(
    statistics_rows
)

statistics.to_csv(
    OUT / "paired_prediction_statistics.csv",
    index=False
)

pd.concat(
    distribution_frames,
    ignore_index=True
).to_csv(
    OUT / "bootstrap_distributions.csv.gz",
    index=False,
    compression="gzip"
)

print("\n===== PAIRED STATISTICAL RESULTS =====")

print(
    statistics[[
        "population",
        "comparator",
        "difference_pp",
        "ci_lower_pp",
        "ci_upper_pp",
        "positive_interval"
    ]].round(6).to_string(index=False)
)

print("\n===== DOMAIN GENERALIZATION =====")

domain_rows = []

for domain in [
    "fault_family",
    "sensor",
    "motion_condition",
    "map",
    "weather",
    "observable_aligned"
]:

    for group, subset in df.groupby(domain):

        y = subset["target"].to_numpy()

        if len(np.unique(y)) != 2:

            continue

        v4_ap = average_precision_score(
            y,
            subset["frozen_v4"]
        )

        v5_ap = average_precision_score(
            y,
            subset["v5_combined"]
        )

        short_ap = average_precision_score(
            y,
            subset["short_history"]
        )

        domain_rows.append({
            "domain": domain,
            "group": str(group),
            "targets": len(subset),
            "parents": int(
                subset[
                    "parent_episode_id"
                ].nunique()
            ),
            "short_history_ap": short_ap,
            "v4_ap": v4_ap,
            "v5_ap": v5_ap,
            "v5_gain_vs_v4_pp": (
                100 * (v5_ap - v4_ap)
            ),
            "v5_gain_vs_short_pp": (
                100 * (v5_ap - short_ap)
            ),
            "scope": "descriptive"
        })

domains = pd.DataFrame(
    domain_rows
)

domains.to_csv(
    OUT / "domain_generalization.csv",
    index=False
)

print(
    domains[
        domains["domain"] == "fault_family"
    ].round(6).to_string(index=False)
)

primary = statistics[
    (statistics["population"] == "all_parents")
    & (statistics["comparator"] == "frozen_v4")
].iloc[0]

secondary = statistics[
    (statistics["population"] == "all_parents")
    & (statistics["comparator"] == "short_history")
].iloc[0]

sensitivity = statistics[
    statistics["population"] == "motion_qualified"
].iloc[0]

superiority = bool(
    primary["ci_lower"] > 0
)

if superiority:

    conclusion = (
        "Independent predictive improvement "
        "supported by paired 95% bootstrap interval"
    )

elif primary["ci_upper"] < 0:

    conclusion = (
        "Independent predictive inferiority "
        "supported by paired 95% bootstrap interval"
    )

else:

    conclusion = (
        "Independent predictive superiority "
        "not statistically established"
    )

print("\n===== FINAL INTEGRITY VERIFICATION =====")

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(dataset_hashes)
verify_hashes(evaluation_hashes)
verify_hashes(source_hashes)

print("[PASS] Previous research unchanged")
print("[PASS] Independent prediction evidence unchanged")
print("[PASS] No model retraining or selection performed")

save_json(
    OUT / "source_hashes.json",
    source_hashes
)

final = {
    "completed_implementation_step": "89E",
    "independent_parents": 30,
    "motion_qualified_parents": 29,
    "derived_fault_episodes": 120,
    "matched_prediction_targets": len(df),
    "bootstrap_replicates": REPLICATES,
    "bootstrap_seed": SEED,
    "bootstrap_unit": "independent_parent_episode",
    "interval_method": "paired_percentile_bootstrap",
    "confidence_level": 0.95,
    "primary_metric": "raw_average_precision",
    "primary_model": "v5_combined",
    "primary_comparator": "frozen_v4",
    "v5_average_precision": float(
        primary["proposed_ap"]
    ),
    "v4_average_precision": float(
        primary["comparator_ap"]
    ),
    "improvement_percentage_points": float(
        primary["difference_pp"]
    ),
    "primary_ci_lower": float(
        primary["ci_lower"]
    ),
    "primary_ci_upper": float(
        primary["ci_upper"]
    ),
    "independent_predictive_superiority_supported":
        superiority,
    "primary_conclusion": conclusion,
    "short_history_comparison_exploratory": True,
    "v5_vs_short_difference_pp": float(
        secondary["difference_pp"]
    ),
    "v5_vs_short_ci_lower": float(
        secondary["ci_lower"]
    ),
    "v5_vs_short_ci_upper": float(
        secondary["ci_upper"]
    ),
    "motion_sensitivity_difference_pp": float(
        sensitivity["difference_pp"]
    ),
    "motion_sensitivity_ci_lower": float(
        sensitivity["ci_lower"]
    ),
    "motion_sensitivity_ci_upper": float(
        sensitivity["ci_upper"]
    ),
    "motion_sensitivity_positive_interval": bool(
        sensitivity["positive_interval"]
    ),
    "fault_family_analysis_scope": "descriptive",
    "secondary_intervals": "pointwise_exploratory",
    "model_retraining_performed": False,
    "test_based_model_selection_performed": False,
    "test_calibration_fitting_performed": False,
    "original_artifacts_unchanged": True,
    "recovery_availability_resolved": False,
    "live_v5_recovery_verified": False,
    "real_world_safety_certified": False,
    "execution_seconds": round(
        time.perf_counter() - started,
        3
    ),
    "all_statistical_checks_passed": True
}

save_json(
    OUT / "verification.json",
    final
)

print(json.dumps(final, indent=4))

print("=" * 65)
print("STEP 89E COMPLETED SUCCESSFULLY")
print("=" * 65)
