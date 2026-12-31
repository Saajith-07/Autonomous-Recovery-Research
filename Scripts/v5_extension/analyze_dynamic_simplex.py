import re
import csv
import ast
import json
import hashlib
import subprocess

from pathlib import Path

ROOT = Path.cwd()

BASELINE = ROOT / "Baselines/Dynamic_Simplex"

OUT = ROOT / "Results/v5_extension/reference_architecture"

DOC = ROOT / "Documentation/v5_extension"

CONFIG = ROOT / "Configs/v5_extension"

WINDOWS = Path(
    "/mnt/a/Autonomous_Recovery_Research"
)

PROTOCOL = ROOT / "Results/v5_extension/protocol"

OUT.mkdir(parents=True, exist_ok=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def write_csv(path, rows):

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def git(*arguments):

    return subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(BASELINE),
            *arguments
        ]
    )


print("=" * 65)
print("ORIGINAL DYNAMIC SIMPLEX ARCHITECTURE ANALYSIS")
print("=" * 65)


print("\n===== VERIFYING EXTENDED RESEARCH APPROVAL =====")

verification103 = read_json(
    PROTOCOL / "verification.json"
)

assert verification103["completed_implementation_step"] == 103

assert verification103["selected_option"] == 3

assert verification103["all_implementation_checks_passed"]

print("[PASS] Extended research protocol verified")


print("\n===== VERIFYING ORIGINAL PAPER =====")

paper = (
    WINDOWS
    / "Literature_Review"
    / "Full_Text"
    / "LR-063.pdf"
)

expected_paper_hash = (
    "469886abb0f81d0dc51be85102c4c88b3"
    "dfe9f0e2bab5a42a3dab47842705c08"
)

assert paper.is_file(), paper

assert sha(paper) == expected_paper_hash

print("[PASS] Original reviewed paper verified")
print("DOI: 10.1145/3576841.3585934")


print("\n===== AUDITING ORIGINAL REPOSITORY =====")

commit = git(
    "rev-parse", "HEAD"
).decode().strip()

assert commit == (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

assert not git(
    "status",
    "--porcelain",
    "--untracked-files=no"
).decode().strip()

tracked = set(
    git("ls-files", "-z")
    .decode(errors="replace")
    .split("\0")
)

original_files = {
    "repository_documentation": (
        "README.md"
    ),
    "controller_integration": (
        "ANTI-CARLA/leaderboard/team_code/image_agent.py"
    ),
    "mcts_planner": (
        "ANTI-CARLA/leaderboard/team_code/MCTS_random.py"
    ),
    "evaluation_framework": (
        "ANTI-CARLA/leaderboard/leaderboard/"
        "leaderboard_evaluator.py"
    ),
    "evaluation_launcher": (
        "ANTI-CARLA/run_evaluation.sh"
    )
}

source_hashes = {}

inventory = []

for component, relative in original_files.items():

    assert relative in tracked, relative

    path = BASELINE / relative

    assert path.is_file(), path

    committed = git(
        "show", "HEAD:" + relative
    )

    assert hashlib.sha256(
        committed
    ).hexdigest() == sha(path)

    record = {
        "component": component,
        "source_path": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha(path),
        "matches_original_commit": True
    }

    inventory.append(record)

    source_hashes[
        str(path.relative_to(ROOT))
    ] = sha(path)

    print("[PASS]", component)


print("\n===== INSPECTING EXISTING V5 INTERFACES =====")

integration_files = [
    "Scripts/v5/vehicle_episode.py",
    "Scripts/v5/vehicle_recovery_worker.py",
    "Scripts/v5/streaming_hazard.py",
    "Scripts/recurrence_memory.py",
    "Scripts/v3/risk_calibration.py",
    "Scripts/v4/recurrence_hazard_features.py"
]

protected = read_json(
    PROTOCOL / "protected_artifacts.json"
)

for relative in integration_files:

    path = ROOT / relative

    assert path.is_file(), path

    assert relative in protected

    assert sha(path) == protected[relative]

    source_hashes[relative] = sha(path)

    print("[PASS]", relative)


source_hashes[
    "Results/v5_extension/protocol/verification.json"
] = sha(PROTOCOL / "verification.json")


print("\n===== CONSTRUCTING ARCHITECTURE COMPARISON =====")

architecture = [
    {
        "component": "Decision state",
        "paper_reference": "Section 2.2",
        "original_design": (
            "Velocity spatial and temporal environment "
            "traffic controller failure state monitor state "
            "and switch count"
        ),
        "reference_design": (
            "Observed sensor health fault-history state "
            "vehicle conditions mode and switch count"
        ),
        "status": "planned_adaptation"
    },
    {
        "component": "Controller actions",
        "paper_reference": "Section 2.2 and Section 4.1",
        "original_design": (
            "Select performant LBC or safety autopilot"
        ),
        "reference_design": (
            "Select performance or conservative operation "
            "through the common vehicle-control interface"
        ),
        "status": "controller_substitution"
    },
    {
        "component": "Forward switching",
        "paper_reference": "Section 3.1",
        "original_design": (
            "Myopic surrogate-based performance and "
            "safety reward comparison"
        ),
        "reference_design": (
            "Immediate score comparison with hard "
            "observable-fault quarantine constraints"
        ),
        "status": "planned_adaptation"
    },
    {
        "component": "Reverse switching",
        "paper_reference": "Section 3.2 and Algorithm 1",
        "original_design": (
            "Non-myopic MCTS using UCT and stochastic rollouts"
        ),
        "reference_design": (
            "Independent tree-based MCTS with UCT "
            "and multi-step stochastic rollouts"
        ),
        "status": "planned_core_algorithm"
    },
    {
        "component": "State transitions",
        "paper_reference": "Section 2.2 and Appendix A.3",
        "original_design": (
            "Generative environment fault and monitor "
            "event models with variable event intervals"
        ),
        "reference_design": (
            "Development-fitted observable fault transitions "
            "with documented temporal approximation"
        ),
        "status": "simplified_stochastic_model"
    },
    {
        "component": "Reward",
        "paper_reference": "Equations 1 and 2",
        "original_design": (
            "Speed performance minus collision likelihood "
            "and reverse switching cost"
        ),
        "reference_design": (
            "Normalized mobility proxy minus fault-risk "
            "proxy and reverse switching cost"
        ),
        "status": "surrogate_substitution"
    },
    {
        "component": "Runtime monitors",
        "paper_reference": "Section 3.3",
        "original_design": (
            "Camera occlusion detection and VAE-ICAD "
            "martingale anomaly detector"
        ),
        "reference_design": (
            "Shared observable sensor-health monitor "
            "without original VAE-ICAD"
        ),
        "status": "monitor_substitution"
    },
    {
        "component": "Switching rules",
        "paper_reference": "Section 3.4",
        "original_design": (
            "Immediate safety response and restricted "
            "reverse switching according to road context"
        ),
        "reference_design": (
            "Immediate quarantine and conservative "
            "reverse-transition eligibility rules"
        ),
        "status": "planned_adaptation"
    },
    {
        "component": "Planner configuration",
        "paper_reference": "Section 4.1",
        "original_design": (
            "500 simulations per decision; "
            "UCT exploration sqrt(2); discount 0.9; "
            "next three structural scenes"
        ),
        "reference_design": (
            "Development-only runtime and tree-budget "
            "validation with configuration differences reported"
        ),
        "status": "development_validation_required"
    }
]

write_csv(
    OUT / "architecture_comparison.csv",
    architecture
)

write_csv(
    OUT / "original_source_inventory.csv",
    inventory
)

print("[PASS] Architecture comparison generated")


print("\n===== DEFINING REFERENCE POLICY DESIGN =====")

design = {
    "reference_policy_id": "dynamic_simplex_reference",
    "display_name": (
        "Dynamic Simplex-inspired reference reimplementation"
    ),
    "paper_doi": "10.1145/3576841.3585934",
    "original_repository_commit": commit,
    "original_paper_sha256": expected_paper_hash,
    "implementation_scope": (
        "Lightweight controlled-comparison policy "
        "in the existing experimental vehicle platform"
    ),
    "original_lbc_reproduced": False,
    "original_vae_icad_reproduced": False,
    "original_collision_surrogate_reproduced": False,
    "continuous_time_smdp_exactly_reproduced": False,
    "reference_is_exact_original_system": False,
    "mcts_required": True,
    "uct_tree_policy_required": True,
    "tree_expansion_required": True,
    "multi_step_rollouts_required": True,
    "tree_value_backup_required": True,
    "original_reported_parameters": {
        "simulations_per_decision": 500,
        "uct_exploration": 2 ** 0.5,
        "discount_factor": 0.9,
        "performance_weight": 1.0,
        "risk_weight": 1.0,
        "switching_weight": 0.5,
        "planning_horizon": "next three structural scenes"
    },
    "reference_parameters_finalized": False,
    "development_only_parameter_selection": True,
    "common_experimental_interface": {
        "share_vehicle_platform": True,
        "share_sensor_monitoring_inputs": True,
        "share_fault_schedules_in_final_experiments": True,
        "avoid_oracle_fault_information_in_decisions": True,
        "avoid_future_actual_observation_access": True,
        "avoid_use_of_final_test_observations_for_fitting": True
    },
    "fidelity_limitations": [
        "Original trained LBC controller unavailable",
        "Original trained VAE checkpoint unavailable",
        "Original surrogate-model training experiment not reproduced",
        "Fault risk surrogate is not a certified collision probability",
        "Discrete or simplified event-time planning differs from original SMDP",
        "Shared vehicle-control modes substitute for original independent controllers"
    ],
    "mandatory_validation": [
        "UCT exploration and exploitation",
        "Tree expansion and value propagation",
        "Stochastic transition normalization",
        "Immediate observable-fault quarantine",
        "Missing or unavailable observation handling",
        "Reverse restoration eligibility",
        "Switching-cost behavior",
        "Deterministic seed reproducibility",
        "Multi-step planning behavior",
        "Fair shared vehicle-interface comparison",
        "Runtime profiling and sensitivity analysis"
    ],
    "reference_policy_implemented": False,
    "reference_policy_validated": False,
    "reference_policy_live_approved": False,
    "real_world_safety_certified": False
}

design_path = (
    CONFIG / "reference_architecture.json"
)

if design_path.exists():

    assert read_json(design_path) == design

else:

    write_json(design_path, design)

print("[PASS] Reference design recorded")


print("\n===== PREPARING SOURCE INTERFACE INVENTORY =====")

functions = []

for relative in integration_files:

    path = ROOT / relative

    tree = ast.parse(
        path.read_text(encoding="utf-8")
    )

    for node in ast.walk(tree):

        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):

            record = {
                "source": relative,
                "symbol": node.name,
                "type": type(node).__name__,
                "line": node.lineno
            }

            functions.append(record)

write_csv(
    OUT / "existing_interface_inventory.csv",
    functions
)

print("[PASS] Interface inventory generated")


print("\n===== PREPARING IMPLEMENTATION SOURCE AUDIT =====")

audit = [
    "STEP 104 REFERENCE IMPLEMENTATION SOURCE AUDIT",
    "",
    "Original commit: " + commit,
    "Original paper DOI: 10.1145/3576841.3585934",
    "",
    "===== ARCHITECTURE DESIGN =====",
    json.dumps(design, indent=4)
]

pattern = re.compile(
    r"mcts|uct|reward|switch|surrogate|"
    r"transition|rollout|checkpoint|torch.load|"
    r"controller|failure|occlusion",
    re.IGNORECASE
)

for relative in original_files.values():

    path = BASELINE / relative

    lines = path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    audit.extend([
        "",
        "=" * 70,
        "ORIGINAL SOURCE: " + relative,
        "=" * 70,
        "SHA-256: " + sha(path)
    ])

    matched = 0

    for number, line in enumerate(lines, 1):

        if pattern.search(line):

            audit.append(
                f"{number}: {line[:500]}"
            )

            matched += 1

        if matched >= 180:

            audit.append(
                "[Audit excerpt limit reached]"
            )

            break


for relative in integration_files:

    path = ROOT / relative

    audit.extend([
        "",
        "=" * 70,
        "EXISTING PROJECT SOURCE: " + relative,
        "=" * 70,
        path.read_text(
            encoding="utf-8",
            errors="replace"
        )
    ])


audit_path = (
    WINDOWS / "step104_reference_source_audit.txt"
)

audit_path.write_text(
    "\n".join(audit),
    encoding="utf-8"
)

print("[PASS] Implementation source audit exported")


print("\n===== VERIFYING PROTECTED SOURCE INTEGRITY =====")

for relative, expected in source_hashes.items():

    assert sha(ROOT / relative) == expected, relative

assert sha(paper) == expected_paper_hash

assert git(
    "rev-parse", "HEAD"
).decode().strip() == commit

assert not git(
    "status",
    "--porcelain",
    "--untracked-files=no"
).decode().strip()

write_json(
    OUT / "source_hashes.json",
    source_hashes
)

print("[PASS] Original and existing implementation unchanged")

verification = {
    "completed_implementation_step": 104,
    "original_paper_doi": "10.1145/3576841.3585934",
    "original_paper_verified": True,
    "original_repository_commit_verified": True,
    "original_source_files_audited": len(original_files),
    "existing_project_interfaces_audited": len(integration_files),
    "architecture_components_analyzed": len(architecture),
    "interface_symbols_inventoried": len(functions),
    "reference_design_created": True,
    "reference_fidelity_limitations_documented": True,
    "original_lbc_reproduced": False,
    "original_vae_reproduced": False,
    "exact_original_dynamic_simplex_reproduced": False,
    "reference_implementation_completed": False,
    "reference_validation_completed": False,
    "source_audit_exported": True,
    "original_repository_modified": False,
    "existing_project_modified": False,
    "independent_test_observations_loaded": False,
    "new_models_trained": False,
    "all_implementation_checks_passed": True
}

write_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 104 DYNAMIC SIMPLEX ARCHITECTURE ANALYSIS COMPLETED")
print("=" * 65)
