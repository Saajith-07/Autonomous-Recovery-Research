import ast
import sys
import json
import hashlib
import base64

from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Scripts/v3"))

from recurrence_memory import observable_faults

from recovery_supervisor import RecoverySupervisor

from fallback_aware_supervisor import FallbackAwareSupervisor

OUT = ROOT / "Results/v4/component_comparison"

SOURCE = ROOT / "Results/v4/independent_evaluation"

DATA = ROOT / "Datasets/processed/v4/final_independent"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_json(path):
    return json.loads(path.read_text())

def verify(inventory):
    for name, digest in inventory.items():
        assert sha(ROOT / name) == digest, name

def api(url):

    try:

        request = Request(
            url,
            headers={
                "User-Agent": "Academic-Reproduction-Audit",
                "Accept": "application/vnd.github+json"
            }
        )

        with urlopen(request, timeout=20) as response:

            return {
                "status": response.status,
                "data": json.load(response)
            }

    except Exception as exc:

        return {
            "status": getattr(exc, "code", None),
            "error": str(exc)
        }

print("===== VERIFYING PRIOR RESEARCH =====")

protected = load_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

freeze = load_json(
    SOURCE / "evaluation_freeze.json"
)

verify(protected)
verify(freeze["model_artifacts"])
verify(freeze["input_hashes"])

print("[PASS] Protected evidence and models unchanged")

source_paths = [
    SOURCE / "episode_recovery_results.csv",
    SOURCE / "recovery_comparison.csv",
    SOURCE / "prediction_comparison.csv",
    SOURCE / "verification.json",
    DATA / "dataset_manifest.csv"
]

original_hashes = {
    str(p.relative_to(ROOT)): sha(p)
    for p in source_paths
}

print("===== OFFICIAL UPSTREAM CONTROLLER INVESTIGATION =====")

base = (
    "https://api.github.com/repos/"
    "bradyz/2020_CARLA_challenge"
)

upstream = {
    "repository": api(base),
    "readme": api(base + "/readme"),
    "releases": api(base + "/releases?per_page=100")
}

readme_data = upstream["readme"].get("data", {})

readme = ""

if readme_data.get("encoding") == "base64":

    readme = base64.b64decode(
        readme_data["content"]
    ).decode(errors="replace")

checkpoint_lines = [
    line for line in readme.splitlines()

    if any(
        word in line.lower()

        for word in [
            "checkpoint",
            "weight",
            ".ckpt",
            "pretrained",
            "download",
            "drive.google",
            "dropbox"
        ]
    )
]

for name, result in upstream.items():

    print(name, "| HTTP:", result.get("status"))

for line in checkpoint_lines:
    print(line)

(OUT / "upstream_controller_readme.md").write_text(
    readme
)

(OUT / "upstream_controller_audit.json").write_text(
    json.dumps({
        "responses": upstream,
        "checkpoint_references": checkpoint_lines,
        "checkpoint_downloaded": False,
        "checkpoint_compatibility_verified": False,
        "original_system_reproduced": False
    }, indent=4)
)

print("===== EXTRACTING VERIFIED REPLAY FUNCTION =====")

path = ROOT / "Scripts/v4/calibrate_recovery.py"

tree = ast.parse(path.read_text())

definitions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "replay"
]

assert len(definitions) == 1

module = ast.Module(
    body=definitions,
    type_ignores=[]
)

ast.fix_missing_locations(module)

namespace = {
    "np": np,
    "RecoverySupervisor": RecoverySupervisor,
    "FallbackAwareSupervisor": FallbackAwareSupervisor
}

exec(
    compile(module, str(path), "exec"),
    namespace
)

replay = namespace["replay"]

print("[PASS] Existing recovery metric contract reused")

print("===== DEFINING COMPONENT BASELINES =====")

policies = {

    "detection_only_immediate": {
        "risk": "no_prediction",
        "type": "fixed",
        "parameters": {
            "dwell_frames": 1,
            "risk_threshold": None
        }
    },

    "detection_only_dwell5": {
        "risk": "no_prediction",
        "type": "fixed",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": None
        }
    }
}

(OUT / "component_protocol.json").write_text(
    json.dumps({
        "policies": policies,
        "scope": "Exploratory component-level comparison",
        "original_dynamic_simplex_reproduction": False,
        "post_hoc_additional_baselines": True,
        "threshold_search_performed": False,
        "model_selection_performed": False,
        "test_based_retraining": False,
        "existing_test_results_already_observed": True
    }, indent=4)
)

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

assert len(manifest) == 120

assert manifest["parent_episode_id"].nunique() == 30

assert manifest["episode_id"].is_unique

rows = []

print("===== MATCHED COMPONENT REPLAY =====")

for index, entry in enumerate(
    manifest.to_dict("records"), 1
):

    obs_path = ROOT / entry["observation_path"]

    label_path = ROOT / entry["label_path"]

    assert sha(obs_path) == entry["observation_sha256"]

    assert sha(label_path) == entry["label_sha256"]

    with np.load(
        obs_path,
        allow_pickle=False
    ) as data:

        x = data["x"]

    with np.load(
        label_path,
        allow_pickle=False
    ) as data:

        active = data["failure_active"]

        onset = data["failure_onset"]

    assert x.shape == (1200, 3, 5)

    episode = {
        "episode_id": entry["episode_id"],
        "parent_episode_id": entry["parent_episode_id"],
        "scenario": entry["scenario"],
        "active": active.astype(bool),
        "onset": onset.astype(bool),
        "observed": observable_faults(x),
        "no_prediction": np.full(
            (1200, 3),
            np.nan
        )
    }

    for name, policy in policies.items():

        result = replay(episode, policy)

        result["policy"] = name

        rows.append(result)

    if index % 10 == 0:

        print(
            "[PASS]",
            index,
            "/ 120 episodes",
            flush=True
        )

new = pd.DataFrame(rows)

assert len(new) == 240

existing = pd.read_csv(
    SOURCE / "episode_recovery_results.csv"
)

assert len(existing) == 480

combined = pd.concat(
    [existing, new],
    ignore_index=True
)

assert len(combined) == 720

assert not combined.duplicated([
    "policy",
    "episode_id"
]).any()

assert combined.groupby(
    "policy"
)["episode_id"].nunique().eq(120).all()

combined.to_csv(
    OUT / "matched_component_replays.csv",
    index=False
)

print("===== COMBINED RECOVERY COMPARISON =====")

table = combined.groupby(
    "policy",
    as_index=False
)[[
    "frames",
    "unsafe",
    "withheld",
    "premature",
    "evaluable",
    "normal_frames",
    "fallback_frames"
]].sum()

table["normal_rate"] = (
    table["normal_frames"] / table["frames"]
)

table["fallback_rate"] = (
    table["fallback_frames"] / table["frames"]
)

table["premature_rate"] = (
    table["premature"] /
    table["evaluable"].replace(0, np.nan)
)

table["cost"] = (
    5 * table["unsafe"]
    + 20 * table["premature"]
    + 0.1 * table["withheld"]
)

table = table.sort_values("cost")

table.to_csv(
    OUT / "component_comparison.csv",
    index=False
)

print(table.round(6).to_string(index=False))

print("===== RECOVERY COST SENSITIVITY =====")

weights = {
    "original_weights": [5, 20, 0.1],
    "high_unsafe_penalty": [10, 20, 0.1],
    "high_recurrence_penalty": [5, 40, 0.1],
    "low_recurrence_penalty": [5, 10, 0.1],
    "high_availability_penalty": [5, 20, 0.2],
    "low_availability_penalty": [5, 20, 0.05],
    "availability_priority": [1, 5, 0.3]
}

sensitivity = []

for setting, (a, b, c) in weights.items():

    costs = table.copy()

    costs["weighted_cost"] = (
        a * costs["unsafe"]
        + b * costs["premature"]
        + c * costs["withheld"]
    )

    costs["rank"] = costs[
        "weighted_cost"
    ].rank(method="min")

    for entry in costs.to_dict("records"):

        sensitivity.append({
            "weight_setting": setting,
            "policy": entry["policy"],
            "unsafe_weight": a,
            "premature_weight": b,
            "withholding_weight": c,
            "weighted_cost": entry["weighted_cost"],
            "rank": entry["rank"]
        })

sensitivity = pd.DataFrame(sensitivity)

sensitivity.to_csv(
    OUT / "cost_sensitivity.csv",
    index=False
)

pivot = sensitivity.pivot(
    index="policy",
    columns="weight_setting",
    values="weighted_cost"
)

print(pivot.round(2).to_string())

print("===== FINAL EVIDENCE VERIFICATION =====")

verify(protected)
verify(original_hashes)
verify(freeze["model_artifacts"])
verify(freeze["input_hashes"])

v4 = table.set_index("policy").loc["proposed_v4"]

dwell = table.set_index("policy").loc[
    "detection_only_dwell5"
]

report = {
    "completed_implementation_step": 75,
    "independent_parent_episodes": 30,
    "matched_fault_episodes": 120,
    "total_compared_policies": 6,
    "new_component_replays": 240,
    "total_matched_replays": 720,
    "weight_settings": 7,
    "v4_weighted_cost": float(v4["cost"]),
    "dwell_only_weighted_cost": float(dwell["cost"]),
    "v4_cost_reduction_vs_dwell_percent":
        float(
            100 * (1 - v4["cost"] / dwell["cost"])
        ) if dwell["cost"] > 0 else None,
    "v4_best_cost_weight_settings": int(
        (
            (sensitivity["policy"] == "proposed_v4")
            & (sensitivity["rank"] == 1)
        ).sum()
    ),
    "comparison_scope":
        "Exploratory matched offline component replay",
    "original_dynamic_simplex_reproduced": False,
    "original_research_preserved": True,
    "model_retraining_performed": False,
    "model_selection_performed": False,
    "real_world_safety_certified": False,
    "all_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("STEP 75 COMPONENT COMPARISON COMPLETED")
