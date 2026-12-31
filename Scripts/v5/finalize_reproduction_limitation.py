import json
import hashlib
import subprocess

from pathlib import Path

ROOT = Path.cwd()

AUDIT = ROOT / "Results/v5/original_reproduction_audit"

ASSESSMENT = ROOT / "Results/v5/final_limitation_assessment"

OUT = ROOT / "Results/v5/reproduction_conclusion"

OUT.mkdir(parents=True, exist_ok=True)


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def verify_hashes(hashes):

    for name, expected in hashes.items():

        assert sha(ROOT / name) == expected, name


def save_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
            indent=4,
            allow_nan=False
        )
    )


print("=" * 65)
print("ORIGINAL DYNAMIC SIMPLEX REPRODUCTION CONCLUSION")
print("=" * 65)

print("\n===== PROTECTED RESEARCH VERIFICATION =====")

protected = read_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = read_json(
    ROOT /
    "Results/v5/independent_prediction_protocol/frozen_artifacts.json"
)

assessment_hashes = read_json(
    ASSESSMENT / "source_hashes.json"
)

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(assessment_hashes)

print("[PASS] Previous research preserved")
print("[PASS] Frozen V5 predictor preserved")

print("\n===== VERIFYING REPRODUCTION EVIDENCE =====")

audit = read_json(
    AUDIT / "verification.json"
)

assessment = read_json(
    ASSESSMENT / "verification.json"
)

candidates = read_json(
    AUDIT / "public_checkpoint_candidates.json"
)

assert audit["completed_implementation_step"] == 91

assert audit[
    "all_audit_implementation_checks_passed"
]

assert assessment[
    "all_assessment_checks_passed"
]

assert not audit[
    "local_checkpoint_presence"
]["epoch=24.ckpt"]

assert not audit[
    "local_checkpoint_presence"
]["VAE_Interpolation_1000_3.pth"]

assert not audit[
    "original_dynamic_simplex_reproduced"
]

repository = ROOT / "Baselines/Dynamic_Simplex"

commit = subprocess.check_output(
    [
        "git",
        "-C",
        str(repository),
        "rev-parse",
        "HEAD"
    ],
    text=True
).strip()

assert commit == (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

status = subprocess.check_output(
    [
        "git",
        "-C",
        str(repository),
        "status",
        "--porcelain"
    ],
    text=True
).strip()

assert status == ""

print("[PASS] Original source repository verified")

print("[INFO] Required original checkpoints missing")

print("[INFO] Official download inaccessible as reported by user")

print("\n===== RECORDING REPRODUCTION DECISION =====")

decision = {
    "selected_option": 4,
    "approach": (
        "Document reproduction limitation and "
        "continue proposed research"
    ),
    "base_paper": (
        "Dynamic Simplex: Balancing Safety and "
        "Performance in Autonomous Cyber Physical Systems"
    ),
    "publication": "ACM/IEEE ICCPS 2023",
    "doi": "10.1145/3576841.3585934",
    "original_repository": audit[
        "original_repository"
    ],
    "original_commit": commit,
    "missing_checkpoints": [
        "epoch=24.ckpt",
        "VAE_Interpolation_1000_3.pth"
    ],
    "official_controller_download": (
        "https://app.wandb.ai/bradyz/"
        "2020_carla_challenge_lbc"
    ),
    "download_access_status": (
        "Inaccessible according to user browsing"
    ),
    "download_failure_cause_verified": False,
    "authors_contacted": False,
    "original_system_reproduced": False,
    "replacement_baseline_implemented": False,
    "direct_original_system_superiority_claim_allowed": False
}

save_json(
    OUT / "reproduction_decision.json",
    decision
)

print("[PASS] Option 4 decision recorded")

report_text = """# Original Dynamic Simplex Reproduction Limitation

## Reference system

Luo et al., Dynamic Simplex: Balancing Safety and Performance
in Autonomous Cyber Physical Systems, ACM/IEEE ICCPS 2023.

DOI: 10.1145/3576841.3585934

Official repository:
https://github.com/BaitingLuo/Dynamic_Simplex

Verified commit:
cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb

## Reproduction investigation

The original source repository, documentation, local model
inventory, Git history and specified public GitHub endpoints
were inspected during Steps 74 and 91.

The following required pretrained artifacts were not found
in the audited local project:

- epoch=24.ckpt
- VAE_Interpolation_1000_3.pth

The official Learning by Cheating documentation references
the epoch=24.ckpt model through a Weights & Biases project.
The user reported that the linked page was inaccessible.
The exact reason for the access failure was not independently
established.

The public repository tree contains controller-selector and
state-LSTM checkpoints. Their availability does not substitute
for the missing performance-controller and VAE weights.

The investigation does not establish that the missing files
are unavailable through every possible authorized source.

## Reproduction decision

Exact execution and reproduction of the original Dynamic
Simplex implementation have not been established.

To avoid unverified checkpoint substitution, unnecessary
environment changes and inaccurate experimental claims,
the project proceeds with its existing matched baselines.

No replacement implementation is represented as the original
published Dynamic Simplex system.

## Research claim restrictions

The proposed framework may be compared directly against
the implemented and evaluated baselines using matched evidence.

The project must not claim experimentally demonstrated
superiority over the original Dynamic Simplex system.

Independent V5 predictive improvement over V4 is supported
by paired parent-episode bootstrap analysis. This does not
establish superior closed-loop vehicle recovery.

Recovery availability optimization remains unresolved.

## Future work

Obtain the original pretrained artifacts through an
authorized source or the authors, verify checkpoint
compatibility, reconstruct an isolated execution environment
and perform matched closed-loop experiments.

Author contact has not been performed in this step.

Real-world vehicle safety certification remains outside
the scope of the present simulation-based research.
"""

document = (
    ROOT /
    "Documentation/v5/original_dynamic_simplex_reproduction_limitation.md"
)

document.write_text(report_text)

source_files = [
    AUDIT / "verification.json",
    AUDIT / "public_checkpoint_candidates.json",
    AUDIT / "checkpoint_source_references.json",
    AUDIT / "local_checkpoint_inventory.json",
    AUDIT / "environment_audit.json",
    ASSESSMENT / "verification.json",
    ASSESSMENT / "source_hashes.json"
]

source_hashes = {
    str(path.relative_to(ROOT)): sha(path)
    for path in source_files
}

save_json(
    OUT / "source_hashes.json",
    source_hashes
)

print("\n===== FINAL RESEARCH INTEGRITY CHECK =====")

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(assessment_hashes)
verify_hashes(source_hashes)

assert subprocess.check_output(
    [
        "git",
        "-C",
        str(repository),
        "status",
        "--porcelain"
    ],
    text=True
).strip() == ""

print("[PASS] Original repository unchanged")
print("[PASS] Previous research unchanged")

verification = {
    "completed_implementation_step": 92,
    "selected_option": 4,
    "reproduction_investigation_documented": True,
    "original_repository_verified": True,
    "required_checkpoints_missing_locally": 2,
    "official_download_inaccessible_user_reported": True,
    "authors_contacted": False,
    "original_dynamic_simplex_reproduced": False,
    "direct_original_system_superiority_established": False,
    "replacement_baseline_implemented": False,
    "reproduction_limitation_documented": True,
    "predictive_improvement_supported": assessment[
        "predictive_improvement_supported"
    ],
    "recovery_availability_resolved": False,
    "model_retraining_performed": False,
    "new_dependencies_installed": False,
    "previous_research_preserved": True,
    "full_text_literature_review_pending": True,
    "documentation_sha256": sha(document),
    "all_implementation_checks_passed": True
}

save_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 92 COMPLETED SUCCESSFULLY")
print("=" * 65)
