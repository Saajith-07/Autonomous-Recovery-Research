import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts/v5"))

from availability_supervisor import AvailabilitySupervisor

SOURCE = ROOT / "Results/v5/recovery_optimization"

OUT = ROOT / "Results/v5/recovery_validation"

OUT.mkdir(parents=True, exist_ok=True)


def digest(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


print("=" * 65)
print("V5 RECOVERY SUPERVISOR VALIDATION")
print("=" * 65)

protected = json.loads(
    (
        ROOT /
        "Results/v5/availability_diagnostics/source_hashes.json"
    ).read_text()
)

protected.update(
    json.loads(
        (
            ROOT /
            "Results/v5/v4_vehicle_trials/live_artifacts.json"
        ).read_text()
    )
)

for path, expected in protected.items():

    assert digest(ROOT / path) == expected, path

for path in [
    SOURCE / "verification.json",
    SOURCE / "optimization_protocol.json",
    SOURCE / "selected_candidate.json",
    SOURCE / "episode_policy_results.csv",
    SOURCE / "policy_comparison.csv",
    ROOT / "Scripts/v5/availability_supervisor.py",
    ROOT / "Scripts/v5/optimize_availability.py"
]:

    protected[str(path.relative_to(ROOT))] = digest(path)

print("[PASS] Protected research artifacts verified")

protocol = json.loads(
    (SOURCE / "optimization_protocol.json").read_text()
)

verification = json.loads(
    (SOURCE / "verification.json").read_text()
)

selection = json.loads(
    (SOURCE / "selected_candidate.json").read_text()
)

assert verification["all_implementation_checks_passed"]

assert verification["feasible_candidates"] == 0

assert selection["selected_candidate"] == "frozen_v4"

assert not selection["development_gate_passed"]

candidates = protocol["candidates"]

assert len(candidates) == 12

df = pd.read_csv(
    SOURCE / "episode_policy_results.csv"
)

assert len(df) == 1872

assert df.episode_id.nunique() == 144

assert df.parent_episode_id.nunique() == 8

assert df.groupby("episode_id").policy.nunique().eq(13).all()

summary = df.groupby("policy")[[
    "frames",
    "unsafe",
    "withheld",
    "premature",
    "evaluable",
    "normal_frames",
    "fallback_frames"
]].sum()

summary["normal_rate"] = (
    summary.normal_frames / summary.frames
)

summary["fallback_rate"] = (
    summary.fallback_frames / summary.frames
)

summary["premature_rate"] = (
    summary.premature
    / summary.evaluable.replace(0, np.nan)
)

reference = summary.loc["frozen_v4"]

parents = df.groupby([
    "parent_episode_id", "policy"
]).unsafe.sum().unstack()

domains = df.groupby([
    "domain", "policy"
]).unsafe.sum().unstack()

print("\n===== INDEPENDENT GATE RECONSTRUCTION =====")

gate_rows = []

for name in candidates:

    candidate = summary.loc[name]

    gates = {
        "aggregate_unsafe":
            bool(candidate.unsafe <= reference.unsafe),

        "parent_unsafe":
            bool((parents[name] <= parents["frozen_v4"]).all()),

        "domain_unsafe":
            bool((domains[name] <= domains["frozen_v4"]).all()),

        "healthy_withholding":
            bool(candidate.withheld <= reference.withheld),

        "premature_count":
            bool(candidate.premature <= reference.premature),

        "premature_rate":
            bool(
                candidate.premature_rate
                <= reference.premature_rate
            ),

        "normal_availability":
            bool(
                candidate.normal_rate
                >= reference.normal_rate
            ),

        "fallback_improvement":
            bool(
                candidate.fallback_rate
                <= reference.fallback_rate
                - protocol["minimum_fallback_improvement"]
            )
    }

    failed = [
        key for key, passed in gates.items()
        if not passed
    ]

    gate_rows.append({
        "policy": name,
        **gates,
        "failed_constraints": len(failed),
        "failed_constraint_names": ", ".join(failed),
        "feasible": all(gates.values())
    })

gates = pd.DataFrame(gate_rows)

assert not gates.feasible.any()

gates.to_csv(
    OUT / "constraint_failure_matrix.csv",
    index=False
)

print(gates[[
    "policy",
    "failed_constraints",
    "failed_constraint_names",
    "feasible"
]].to_string(index=False))

print("[PASS] All 12 candidate rejections reproduced")

parents.subtract(
    parents["frozen_v4"],
    axis=0
).to_csv(
    OUT / "parent_unsafe_differences.csv"
)

domains.subtract(
    domains["frozen_v4"],
    axis=0
).to_csv(
    OUT / "domain_unsafe_differences.csv"
)

print("\n===== SYNTHETIC SUPERVISOR STRESS TESTS =====")

rng = np.random.default_rng(8701)

random_steps = 3000

faults = rng.random((random_steps, 3)) < 0.08

risks = rng.random((random_steps, 3))

risks[::23, 0] = np.nan
risks[::31, 1] = np.inf
risks[::47, 2] = -0.10
risks[::59, 2] = 1.10

# Directed sequences ensure that every configuration
# exercises its extended fallback restoration path.

directed_faults = np.zeros((100, 3), dtype=bool)

directed_faults[0, :2] = True

directed_risks = np.full((100, 3), 0.225)

directed_risks[65:] = 0.10

faults = np.concatenate([
    directed_faults, faults
])

risks = np.concatenate([
    directed_risks, risks
])

test_rows = []

for name, parameters in candidates.items():

    supervisor = AvailabilitySupervisor(**parameters)

    repeat = AvailabilitySupervisor(**parameters)

    fallback_restorations = 0
    standard_restorations = 0

    healthy_streak = np.zeros(3, dtype=int)

    for observed, risk in zip(faults, risks):

        previous = supervisor.quarantined.copy()

        eligible_quarantine = (
            (previous | observed) & ~observed
        )

        healthy_streak = np.where(
            eligible_quarantine,
            healthy_streak + 1,
            0
        )

        decision = supervisor.step(observed, risk)

        duplicated = repeat.step(observed, risk)

        q = decision["quarantined"]

        restored = decision["restored"]

        fallback_restored = decision["fallback_restored"]

        standard = restored & ~fallback_restored

        valid = (
            np.isfinite(risk)
            & (risk >= 0)
            & (risk <= 1)
        )

        assert not np.any(observed & ~q)

        assert not np.any(restored & observed)

        assert not np.any(restored & ~valid)

        assert not np.any(restored & ~previous)

        assert not np.any(fallback_restored & ~restored)

        assert fallback_restored.sum() <= 1

        assert not np.any(
            standard
            & (risk > parameters["risk_threshold"])
        )

        assert not np.any(
            fallback_restored
            & (risk > parameters["fallback_threshold"])
        )

        assert not np.any(
            standard
            & (
                healthy_streak < parameters["dwell_frames"]
            )
        )

        assert not np.any(
            fallback_restored
            & (
                healthy_streak
                < parameters["fallback_dwell_frames"]
            )
        )

        count = int(q.sum())

        expected_mode = (
            "normal" if count == 0
            else "degraded" if count == 1
            else "fallback"
        )

        assert decision["mode"] == expected_mode

        assert decision["mode"] == duplicated["mode"]

        for key in [
            "quarantined", "restored", "fallback_restored"
        ]:

            assert np.array_equal(
                decision[key], duplicated[key]
            )

        healthy_streak[~q] = 0

        fallback_restorations += int(
            fallback_restored.sum()
        )

        standard_restorations += int(
            standard.sum()
        )

    assert fallback_restorations > 0

    test_rows.append({
        "policy": name,
        "control_steps": len(faults),
        "fallback_restorations": fallback_restorations,
        "standard_restorations": standard_restorations,
        "observable_fault_override_passed": True,
        "invalid_risk_restoration_blocked": True,
        "dwell_constraints_passed": True,
        "deterministic_execution_passed": True,
        "all_invariant_checks_passed": True
    })

    print("[PASS]", name, flush=True)

stress = pd.DataFrame(test_rows)

stress.to_csv(
    OUT / "supervisor_stress_tests.csv",
    index=False
)

print("\n===== FINAL RESEARCH VERIFICATION =====")

for path, expected in protected.items():

    assert digest(ROOT / path) == expected, path

report = {
    "completed_implementation_step": 87,
    "evaluated_policy_configurations": 12,
    "development_replays_verified": len(df),
    "reconstructed_feasible_candidates": int(
        gates.feasible.sum()
    ),
    "synthetic_control_steps": int(
        stress.control_steps.sum()
    ),
    "all_supervisor_invariant_checks_passed": True,
    "all_rejected_candidates_preserved": True,
    "selected_policy": "frozen_v4",
    "improved_policy_selected": False,
    "recovery_availability_resolved": False,
    "predictive_generalization_improvement_required": True,
    "independent_test_loaded": False,
    "original_artifacts_unchanged": True,
    "real_world_safety_certified": False,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

(OUT / "source_hashes.json").write_text(
    json.dumps(protected, indent=4)
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 87 COMPLETED SUCCESSFULLY")
print("=" * 65)
