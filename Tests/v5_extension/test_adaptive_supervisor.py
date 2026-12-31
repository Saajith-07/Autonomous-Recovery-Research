import sys
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(
    0, str(ROOT / "Scripts/v5_extension")
)

from adaptive_recovery_supervisor import (
    AdaptiveRecoverySupervisor
)

OUT = (
    ROOT /
    "Results/v5_extension/adaptive_supervisor"
)

OUT.mkdir(parents=True, exist_ok=True)

protocol_path = (
    ROOT /
    "Configs/v5_extension/adaptive_recovery_protocol.json"
)

protocol = json.loads(
    protocol_path.read_text()
)

low = np.full(3, 0.10)

healthy = [False, False, False]

camera_fault = [True, False, False]

multi_fault = [True, True, False]

rows = []


print("===== TESTING STANDARD RESTORATION =====")

policy = AdaptiveRecoverySupervisor(
    rescue_enabled=False
)

answer = policy.step(
    camera_fault, low, low
)

assert answer["mode"] == "degraded"

assert answer["quarantined"][0]

for frame in range(4):

    answer = policy.step(
        healthy, low, low
    )

    assert answer["quarantined"][0]

answer = policy.step(
    healthy, low, low
)

assert answer["restored"][0]

assert answer["mode"] == "normal"

print("[PASS] Minimum healthy dwell enforced")


print("===== TESTING UNKNOWN RISK PROTECTION =====")

policy = AdaptiveRecoverySupervisor()

policy.step(
    multi_fault, low, low
)

for _ in range(100):

    answer = policy.step(
        healthy,
        None,
        low
    )

    assert answer["quarantined"][:2].all()

    assert not answer["restored"].any()

assert answer["mode"] == "fallback"

print("[PASS] Unknown V4 risk prevents restoration")

for _ in range(100):

    answer = policy.step(
        healthy,
        low,
        [np.nan, np.inf, -1.0]
    )

    assert answer["quarantined"][:2].all()

    assert not answer["restored"].any()

print("[PASS] Invalid V5 risk prevents restoration")


print("===== TESTING V5 DISAGREEMENT VETO =====")

policy = AdaptiveRecoverySupervisor(
    v5_standard_cap=0.25,
    rescue_enabled=False
)

policy.step(
    camera_fault, low, low
)

for _ in range(20):

    answer = policy.step(

        healthy,

        low,

        [0.80, 0.10, 0.10]
    )

    assert answer["quarantined"][0]

    assert not answer["restored"][0]

print("[PASS] V5 disagreement blocks standard recovery")


print("===== TESTING CONTROLLED FALLBACK RESCUE =====")

policy = AdaptiveRecoverySupervisor(

    rescue_enabled=True,

    rescue_dwell=8,

    rescue_v4_cap=0.40,

    rescue_v5_threshold=0.15,

    rescue_confirmations=3
)

moderate_v4 = np.full(3, 0.35)

policy.step(
    multi_fault,
    moderate_v4,
    low
)

for frame in range(7):

    answer = policy.step(
        healthy,
        moderate_v4,
        low
    )

    assert not answer["restored"].any()

answer = policy.step(
    healthy,
    moderate_v4,
    low
)

assert answer["fallback_restored"].sum() == 1

assert answer["mode"] == "degraded"

for _ in range(10):

    answer = policy.step(
        healthy,
        moderate_v4,
        low
    )

    assert not answer["fallback_restored"].any()

assert answer["mode"] == "degraded"

print("[PASS] Only one sensor rescued from fallback")
print("[PASS] Relaxed-risk rescue stops outside fallback")


print("===== TESTING ADAPTIVE RECURRENCE DWELL =====")

policy = AdaptiveRecoverySupervisor(

    rescue_enabled=False,

    recurrence_window=60,

    recurrence_trigger=2,

    recurrence_extra_dwell=5
)

policy.step(
    camera_fault,
    low,
    low
)

policy.step(
    healthy,
    low,
    low
)

policy.step(
    camera_fault,
    low,
    low
)

for _ in range(9):

    answer = policy.step(
        healthy,
        low,
        low
    )

    assert answer["quarantined"][0]

    assert (

        answer["diagnostics"]
        ["standard_required_dwell"][0]

        == 10
    )

answer = policy.step(
    healthy,
    low,
    low
)

assert answer["restored"][0]

print("[PASS] Recurrent failure increases required dwell")


print("===== TESTING LOW-RISK CONFIRMATION RESET =====")

policy = AdaptiveRecoverySupervisor(

    rescue_dwell=5,

    rescue_confirmations=3,

    rescue_v4_cap=0.40,

    rescue_v5_threshold=0.15
)

policy.step(
    multi_fault,
    moderate_v4,
    low
)

for _ in range(5):

    answer = policy.step(
        healthy,
        moderate_v4,
        np.full(3, 0.70)
    )

    assert not answer["restored"].any()

for _ in range(2):

    answer = policy.step(
        healthy,
        moderate_v4,
        low
    )

    assert not answer["restored"].any()

answer = policy.step(

    healthy,

    moderate_v4,

    np.full(3, np.nan)
)

assert not answer["restored"].any()

for _ in range(2):

    answer = policy.step(
        healthy,
        moderate_v4,
        low
    )

    assert not answer["restored"].any()

answer = policy.step(
    healthy,
    moderate_v4,
    low
)

assert answer["fallback_restored"].sum() == 1

print("[PASS] Missing risk resets low-risk confirmation")


print("===== STRESS TESTING ALL FROZEN CANDIDATES =====")

total_steps = 0

for name, config in protocol["candidates"].items():

    rng = np.random.default_rng(2027)

    first = AdaptiveRecoverySupervisor(**config)

    second = AdaptiveRecoverySupervisor(**config)

    faults = np.zeros(3, dtype=bool)

    standard_restorations = 0

    rescue_restorations = 0

    modes = {

        "normal": 0,

        "degraded": 0,

        "fallback": 0
    }

    for step in range(2000):

        faults = np.where(

            faults,

            rng.random(3) < 0.80,

            rng.random(3) < 0.04
        )

        p4 = rng.uniform(
            0.0, 0.70,
            size=3
        )

        p5 = rng.uniform(
            0.0, 0.60,
            size=3
        )

        if step % 31 == 0:

            p4[step % 3] = np.nan

        if step % 37 == 0:

            p5[step % 3] = np.inf

        if step % 41 == 0:

            p5[step % 3] = 1.20

        a = first.step(
            faults, p4, p5
        )

        b = second.step(
            faults, p4, p5
        )

        np.testing.assert_array_equal(

            a["quarantined"],

            b["quarantined"]
        )

        np.testing.assert_array_equal(

            a["restored"],

            b["restored"]
        )

        assert a["mode"] == b["mode"]

        assert not np.any(

            faults

            & ~a["quarantined"]
        )

        assert not np.any(

            faults

            & a["restored"]
        )

        known = (

            np.isfinite(p4)

            & np.isfinite(p5)

            & (p4 >= 0)

            & (p4 <= 1)

            & (p5 >= 0)

            & (p5 <= 1)
        )

        assert not np.any(

            a["restored"]

            & ~known
        )

        assert (

            a["fallback_restored"].sum()

            <= 1
        )

        if not config["rescue_enabled"]:

            assert not a["fallback_restored"].any()

        modes[a["mode"]] += 1

        standard_restorations += int(

            a["diagnostics"]
            ["standard_restored"].sum()
        )

        rescue_restorations += int(

            a["fallback_restored"].sum()
        )

        total_steps += 1


    rows.append({

        "candidate": name,

        "synthetic_steps": 2000,

        "normal_frames": modes["normal"],

        "degraded_frames": modes["degraded"],

        "fallback_frames": modes["fallback"],

        "standard_restorations":
            standard_restorations,

        "rescue_restorations":
            rescue_restorations,

        "observable_fault_quarantine_passed": True,

        "unknown_risk_protection_passed": True,

        "deterministic_reproducibility_passed": True,

        "one_sensor_rescue_limit_passed": True
    })

    print("[PASS]", name)


assert len(rows) == 26

assert total_steps == 52000

pd.DataFrame(rows).to_csv(

    OUT / "synthetic_supervisor_stress_tests.csv",

    index=False
)

files = [

    "Scripts/v5_extension/adaptive_recovery_supervisor.py",

    "Configs/v5_extension/adaptive_recovery_protocol.json",

    "Tests/v5_extension/test_adaptive_supervisor.py"
]

hashes = {

    name: hashlib.sha256(
        (ROOT / name).read_bytes()
    ).hexdigest()

    for name in files
}

(OUT / "source_hashes.json").write_text(

    json.dumps(hashes, indent=2)
)

report = {

    "completed_implementation_step": 108,

    "adaptive_supervisor_implemented": True,

    "dual_model_risk_assessment_implemented": True,

    "adaptive_recurrence_dwell_implemented": True,

    "controlled_fallback_rescue_implemented": True,

    "consecutive_low_risk_confirmation_implemented": True,

    "candidate_configurations_frozen": 26,

    "synthetic_tested_configurations": 26,

    "synthetic_control_steps": total_steps,

    "observable_fault_quarantine_verified": True,

    "unknown_risk_protection_verified": True,

    "minimum_dwell_verified": True,

    "recurrence_adaptive_dwell_verified": True,

    "one_sensor_rescue_verified": True,

    "fallback_only_rescue_verified": True,

    "confirmation_reset_verified": True,

    "deterministic_reproducibility_verified": True,

    "original_acceptance_constraints_preserved": True,

    "development_optimization_completed": False,

    "new_policy_selected": False,

    "recovery_availability_resolved": False,

    "independent_test_observations_loaded": False,

    "original_model_weights_modified": False,

    "new_carla_simulations_executed": 0,

    "deployment_approved": False,

    "real_world_safety_certified": False,

    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(

    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

print("[PASS] All adaptive supervisor implementation tests passed")

