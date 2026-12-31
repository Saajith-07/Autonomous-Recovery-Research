import sys
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "Scripts/v5_extension")
)

from adaptive_recovery_supervisor import (
    AdaptiveRecoverySupervisor
)

from selective_recovery_supervisor import (
    SelectiveRecoverySupervisor
)

OUT = (
    ROOT /
    "Results/v5_extension/selective_supervisor"
)

protocol_path = (
    ROOT /
    "Configs/v5_extension/refined_recovery_protocol.json"
)

protocol = json.loads(
    protocol_path.read_text()
)

configs = protocol["candidates"]

assert len(configs) == 8

healthy = np.zeros(3, dtype=bool)

two_faults = np.array(
    [True, True, False]
)

three_faults = np.ones(3, dtype=bool)

p4 = np.full(3, 0.25)

p5 = np.full(3, 0.14)

default = configs[
    "selective_r0.15_f15_c5"
]


print("===== TESTING ALL EIGHT SELECTIVE CONFIGURATIONS =====")

directed_cases = 0

for name, parameters in configs.items():

    policy = SelectiveRecoverySupervisor(
        **parameters
    )

    answer = policy.step(
        two_faults, p4, p5
    )

    assert answer["mode"] == "fallback"

    assert not answer["restored"].any()

    expected = max(

        parameters["minimum_fallback_frames"] - 1,

        parameters["minimum_selective_healthy_dwell"],

        parameters["selective_low_risk_confirmations"]
    )

    for frame in range(1, expected):

        answer = policy.step(
            healthy, p4, p5
        )

        assert answer["mode"] == "fallback"

        assert not answer["selective_restored"].any()

        directed_cases += 1

    answer = policy.step(
        healthy, p4, p5
    )

    assert answer["selective_restored"].sum() == 1

    assert answer["mode"] == "degraded"

    assert answer["quarantined"].sum() == 1

    assert policy.fallback_streak == 0

    for _ in range(10):

        answer = policy.step(
            healthy, p4, p5
        )

        assert not answer["selective_restored"].any()

        directed_cases += 1

    print("[PASS]", name)


print("===== TESTING THREE-SENSOR QUARANTINE =====")

policy = SelectiveRecoverySupervisor(
    **default
)

policy.step(
    three_faults, p4, p5
)

for _ in range(100):

    answer = policy.step(
        healthy, p4, p5
    )

    assert answer["quarantined"].sum() == 3

    assert not answer["selective_restored"].any()

print("[PASS] Selective rescue requires direct exit from fallback")


print("===== TESTING CURRENT FAULT PROTECTION =====")

policy = SelectiveRecoverySupervisor(
    **default
)

policy.step(
    two_faults, p4, p5
)

for _ in range(100):

    answer = policy.step(
        two_faults, p4, p5
    )

    assert answer["quarantined"][:2].all()

    assert not answer["restored"].any()

print("[PASS] Observably faulty sensors cannot be restored")


print("===== TESTING UNKNOWN RISK RESET =====")

policy = SelectiveRecoverySupervisor(
    **default
)

policy.step(
    two_faults, p4, p5
)

for _ in range(15):

    answer = policy.step(

        healthy,

        p4,

        np.full(3, 0.50)
    )

    assert not answer["restored"].any()

for _ in range(4):

    answer = policy.step(
        healthy, p4, p5
    )

    assert not answer["restored"].any()

answer = policy.step(

    healthy,

    p4,

    np.full(3, np.nan)
)

assert not answer["restored"].any()

assert (

    answer["diagnostics"]
    ["selective_confirmation_streak"] == 0

).all()

for _ in range(4):

    answer = policy.step(
        healthy, p4, p5
    )

    assert not answer["restored"].any()

answer = policy.step(
    healthy, p4, p5
)

assert answer["selective_restored"].sum() == 1

print("[PASS] Unknown risk resets selective confirmation")


print("===== TESTING DUAL-MODEL RISK CEILING =====")

policy = SelectiveRecoverySupervisor(
    **default
)

policy.step(
    two_faults, p4, p5
)

for _ in range(100):

    answer = policy.step(

        healthy,

        np.full(3, 0.31),

        p5
    )

    assert not answer["restored"].any()

print("[PASS] V4 selective risk ceiling enforced")


print("===== TESTING RECURRENCE-DEPENDENT DWELL =====")

policy = SelectiveRecoverySupervisor(
    **default
)

policy.step(
    two_faults, p4, p5
)

policy.step(
    [False, True, False], p4, p5
)

policy.step(
    two_faults, p4, p5
)

required = (

    default["minimum_selective_healthy_dwell"]

    + default["base_parameters"]
        ["recurrence_extra_dwell"]
)

for _ in range(required - 1):

    answer = policy.step(

        [False, True, False],

        p4,

        p5
    )

    assert answer["quarantined"][0]

    assert (

        answer["diagnostics"]
        ["selective_required_dwell"][0]

        == required
    )

answer = policy.step(

    [False, True, False],

    p4,

    p5
)

assert answer["selective_restored"][0]

assert answer["quarantined"][1]

assert answer["mode"] == "degraded"

print("[PASS] Additional recurrence dwell preserved")


print("===== TESTING ORIGINAL POLICY EQUIVALENCE =====")

disabled = dict(default)

disabled["selective_rescue_enabled"] = False

wrapper = SelectiveRecoverySupervisor(
    **disabled
)

original = AdaptiveRecoverySupervisor(
    **default["base_parameters"]
)

rng = np.random.default_rng(2027)

equivalent_steps = 5000

fault = np.zeros(3, dtype=bool)

for step in range(equivalent_steps):

    fault = np.where(

        fault,

        rng.random(3) < 0.80,

        rng.random(3) < 0.04
    )

    a4 = rng.uniform(0, 0.6, 3)

    a5 = rng.uniform(0, 0.5, 3)

    if step % 23 == 0:

        a4[0] = np.nan

    x = wrapper.step(
        fault, a4, a5
    )

    y = original.step(
        fault, a4, a5
    )

    assert x["mode"] == y["mode"]

    for key in (

        "quarantined",

        "restored",

        "fallback_restored"
    ):

        np.testing.assert_array_equal(

            x[key],

            y[key]
        )

    assert not x["selective_restored"].any()

    np.testing.assert_array_equal(

        wrapper.base.healthy_streak,

        original.healthy_streak
    )

    np.testing.assert_array_equal(

        wrapper.base.low_risk_streak,

        original.low_risk_streak
    )

print("[PASS] Original policy equivalence verified for 5000 steps")


print("===== RANDOMIZED STRESS TESTING =====")

results = []

synthetic_frames = 0

for name, parameters in configs.items():

    rng = np.random.default_rng(2027)

    first = SelectiveRecoverySupervisor(
        **parameters
    )

    second = SelectiveRecoverySupervisor(
        **parameters
    )

    fault = np.zeros(3, dtype=bool)

    selected_count = 0

    unsafe_observed = 0

    modes = {

        "normal": 0,

        "degraded": 0,

        "fallback": 0
    }

    for step in range(3000):

        fault = np.where(

            fault,

            rng.random(3) < 0.85,

            rng.random(3) < 0.03
        )

        a4 = rng.uniform(0, 0.55, 3)

        a5 = rng.uniform(0, 0.45, 3)

        if step % 31 == 0:

            a4[step % 3] = np.nan

        if step % 37 == 0:

            a5[step % 3] = np.inf

        if step % 43 == 0:

            a5[step % 3] = 1.5

        x = first.step(
            fault, a4, a5
        )

        y = second.step(
            fault, a4, a5
        )

        for key in (

            "quarantined",

            "restored",

            "fallback_restored",

            "selective_restored"
        ):

            np.testing.assert_array_equal(

                x[key],

                y[key]
            )

        assert x["mode"] == y["mode"]

        trusted_faults = int(

            (
                fault & ~x["quarantined"]
            ).sum()
        )

        assert trusted_faults == 0

        assert x["fallback_restored"].sum() <= 1

        assert x["selective_restored"].sum() <= 1

        if x["selective_restored"].any():

            assert x["mode"] == "degraded"

        unsafe_observed += trusted_faults

        selected_count += int(

            x["selective_restored"].sum()
        )

        modes[x["mode"]] += 1

        synthetic_frames += 1

    results.append({

        "policy": name,

        "synthetic_frames": 3000,

        "observable_faults_trusted":
            unsafe_observed,

        "selective_restorations":
            selected_count,

        "normal_frames":
            modes["normal"],

        "degraded_frames":
            modes["degraded"],

        "fallback_frames":
            modes["fallback"],

        "deterministic_reproducibility":
            True,

        "all_invariants_passed":
            True
    })

    print("[PASS]", name)


assert synthetic_frames == 24000

assert len(results) == 8

pd.DataFrame(results).to_csv(

    OUT / "selective_supervisor_stress_tests.csv",

    index=False
)

paths = [

    ROOT /
    "Scripts/v5_extension/selective_recovery_supervisor.py",

    ROOT /
    "Scripts/v5_extension/adaptive_recovery_supervisor.py",

    ROOT /
    "Tests/v5_extension/test_selective_supervisor.py",

    protocol_path
]

hashes = {

    str(path.relative_to(ROOT)):

        hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    for path in paths
}

(OUT / "source_hashes.json").write_text(

    json.dumps(hashes, indent=2)
)

report = {

    "completed_implementation_step": 112,

    "selective_supervisor_implemented": True,

    "frozen_candidate_configurations": 8,

    "tested_candidate_configurations": 8,

    "randomized_synthetic_control_steps": 24000,

    "original_policy_equivalence_steps": 5000,

    "original_policy_equivalence_verified": True,

    "directed_candidate_tests_passed": 8,

    "prolonged_fallback_gate_verified": True,

    "dual_model_risk_ceiling_verified": True,

    "additional_recurrence_dwell_verified": True,

    "unknown_risk_confirmation_reset_verified": True,

    "mandatory_observable_quarantine_verified":
        True,

    "one_sensor_rescue_limit_verified": True,

    "direct_fallback_exit_requirement_verified":
        True,

    "deterministic_reproducibility_verified":
        True,

    "previous_supervisor_modified": False,

    "candidate_parameters_changed": False,

    "acceptance_constraints_relaxed": False,

    "development_optimization_completed": False,

    "fresh_development_confirmation_completed":
        False,

    "new_policy_selected": False,

    "recovery_availability_resolved": False,

    "independent_test_observations_loaded": False,

    "new_models_trained": False,

    "new_carla_simulations_executed": 0,

    "deployment_approved": False,

    "real_world_safety_certified": False,

    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(

    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

print("[PASS] Selective recovery implementation verified")

