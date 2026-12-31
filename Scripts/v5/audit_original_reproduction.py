import os
import re
import json
import base64
import hashlib
import subprocess

from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path.cwd()

REPO = ROOT / "Baselines/Dynamic_Simplex"

OUT = ROOT / "Results/v5/original_reproduction_audit"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_COMMIT = (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

REQUIRED = [
    "epoch=24.ckpt",
    "VAE_Interpolation_1000_3.pth"
]

ALTERNATIVE = ["model.ckpt"]


def sha(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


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

        assert sha(ROOT / name) == expected, name


def git(*args):

    return subprocess.check_output(
        ["git", "-C", str(REPO), *args],
        text=True
    ).strip()


def github_api(endpoint):

    url = "https://api.github.com/" + endpoint

    print(
        "Checking:",
        url,
        flush=True
    )

    try:

        request = Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Academic-Reproduction-Audit"
            }
        )

        with urlopen(
            request,
            timeout=20
        ) as response:

            return {
                "url": url,
                "status": response.status,
                "data": json.load(response)
            }

    except Exception as exc:

        return {
            "url": url,
            "status": getattr(exc, "code", None),
            "error": str(exc)
        }


print("=" * 65)
print("ORIGINAL DYNAMIC SIMPLEX REPRODUCTION AUDIT")
print("=" * 65)

print("\n===== PROTECTING EXISTING RESEARCH =====")

protected = read_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = read_json(
    ROOT /
    "Results/v5/independent_prediction_protocol/frozen_artifacts.json"
)

assessment = (
    ROOT / "Results/v5/final_limitation_assessment"
)

assessment_hashes = read_json(
    assessment / "source_hashes.json"
)

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(assessment_hashes)

assert read_json(
    assessment / "verification.json"
)["all_assessment_checks_passed"]

print("[PASS] Previous research preserved")

print("\n===== ORIGINAL REPOSITORY VERIFICATION =====")

assert REPO.is_dir()

assert git("rev-parse", "HEAD") == EXPECTED_COMMIT

assert git("status", "--porcelain") == ""

remote = git(
    "config",
    "--get",
    "remote.origin.url"
)

assert re.fullmatch(
    r"(https://github\.com/|git@github\.com:)"
    r"BaitingLuo/Dynamic_Simplex(\.git)?",
    remote,
    flags=re.IGNORECASE
)

tracked = git("ls-files").splitlines()

print("[PASS] Original repository preserved")

print(
    "Tracked files:",
    len(tracked)
)

print("\n===== LOCAL CHECKPOINT SEARCH =====")

inventory = {
    name: []
    for name in REQUIRED + ALTERNATIVE
}

for directory, subdirs, files in os.walk(ROOT):

    subdirs[:] = [
        name for name in subdirs
        if name not in {
            ".git",
            "__pycache__",
            ".venv",
            "venv",
            "node_modules"
        }
    ]

    for name in files:

        if name not in inventory:

            continue

        path = Path(directory) / name

        if not path.is_file():

            continue

        with path.open("rb") as file:

            beginning = file.read(256)

        pointer = beginning.startswith(
            b"version https://git-lfs.github.com/spec/v1"
        )

        inventory[name].append({
            "path": str(path.relative_to(ROOT)),
            "size_bytes": path.stat().st_size,
            "sha256": sha(path),
            "git_lfs_pointer": pointer,
            "compatibility_verified": False,
            "provenance_verified": False
        })

for name, entries in inventory.items():

    print(
        name,
        json.dumps(entries)
        if entries
        else "NOT FOUND"
    )

print("\n===== LOCAL GIT HISTORY SEARCH =====")

history = git(
    "rev-list",
    "--objects",
    "--all"
).splitlines()

history_matches = []

for line in history:

    parts = line.split(" ", 1)

    if len(parts) != 2:

        continue

    object_id, name = parts

    if Path(name).name in REQUIRED + ALTERNATIVE:

        history_matches.append({
            "object_id": object_id,
            "historical_path": name
        })

print(
    "Historical checkpoint matches:",
    len(history_matches)
)

for item in history_matches:

    print(item)

print("\n===== ORIGINAL SOURCE REFERENCES =====")

references = []

for name in REQUIRED + ALTERNATIVE:

    result = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "grep",
            "-n",
            "-I",
            "-F",
            "-e",
            name,
            "--"
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode in [0, 1]

    for line in result.stdout.splitlines():

        references.append({
            "checkpoint": name,
            "source_reference": line
        })

        print(line)

print("\n===== REPRODUCTION ENVIRONMENT AUDIT =====")

commands = {
    "docker": ["docker", "--version"],
    "docker_compose": ["docker", "compose", "version"],
    "gpu": ["nvidia-smi"],
    "python": ["python", "--version"]
}

environment = {}

for name, command in commands.items():

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=15
        )

        environment[name] = {
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip()
        }

    except Exception as exc:

        environment[name] = {
            "error": str(exc)
        }

    print(
        name,
        environment[name]
    )

print("\n===== OFFICIAL PUBLIC ARTIFACT SEARCH =====")

original = "repos/BaitingLuo/Dynamic_Simplex"

lbc = "repos/bradyz/2020_CARLA_challenge"

remote_results = {
    "original_releases":
        github_api(
            original + "/releases?per_page=100"
        ),

    "original_tree":
        github_api(
            original + "/git/trees/"
            + EXPECTED_COMMIT
            + "?recursive=1"
        ),

    "original_issues_first_page":
        github_api(
            original
            + "/issues?state=all&per_page=100"
        ),

    "lbc_repository":
        github_api(lbc),

    "lbc_readme":
        github_api(lbc + "/readme"),

    "lbc_releases":
        github_api(
            lbc + "/releases?per_page=100"
        )
}

repository_info = remote_results[
    "lbc_repository"
].get("data", {})

branch = repository_info.get(
    "default_branch"
)

if branch:

    remote_results["lbc_tree"] = github_api(
        lbc + "/git/trees/"
        + branch
        + "?recursive=1"
    )

public_assets = []

for key in [
    "original_releases",
    "lbc_releases"
]:

    for release in remote_results[
        key
    ].get("data", []):

        for asset in release.get("assets", []):

            public_assets.append({
                "source": key,
                "release": release.get("tag_name"),
                "name": asset.get("name"),
                "size_bytes": asset.get("size"),
                "url": asset.get("browser_download_url")
            })

tree_matches = []

for key in [
    "original_tree",
    "lbc_tree"
]:

    response = remote_results.get(
        key,
        {}
    )

    tree = response.get("data", {})

    for item in tree.get("tree", []):

        name = item.get("path", "")

        if (
            Path(name).name in REQUIRED + ALTERNATIVE
            or name.lower().endswith(
                (".ckpt", ".pth", ".pt", ".weights")
            )
        ):

            tree_matches.append({
                "source": key,
                "path": name,
                "size_bytes": item.get("size"),
                "git_object_sha": item.get("sha")
            })

readme_response = remote_results[
    "lbc_readme"
].get("data", {})

readme_text = ""

if (
    readme_response.get("encoding") == "base64"
    and readme_response.get("content")
):

    readme_text = base64.b64decode(
        readme_response["content"]
    ).decode(
        "utf-8",
        errors="replace"
    )

    (
        OUT / "official_lbc_readme.md"
    ).write_text(readme_text)

readme_candidates = [
    line
    for line in readme_text.splitlines()
    if re.search(
        r"checkpoint|weight|pre.?train|download|"
        r"drive\.google|dropbox|model\.ckpt",
        line,
        re.IGNORECASE
    )
]

issue_candidates = []

for issue in remote_results[
    "original_issues_first_page"
].get("data", []):

    text = (
        str(issue.get("title", ""))
        + "\n"
        + str(issue.get("body", ""))
    )

    if re.search(
        r"checkpoint|weights|pre.?train|"
        r"VAE_Interpolation|epoch=24",
        text,
        re.IGNORECASE
    ):

        issue_candidates.append({
            "number": issue.get("number"),
            "title": issue.get("title"),
            "url": issue.get("html_url"),
            "state": issue.get("state"),
            "body": issue.get("body")
        })

print("\n===== OFFICIAL CHECKPOINT CANDIDATES =====")

print(
    json.dumps(
        public_assets,
        indent=2
    )
)

print(
    json.dumps(
        tree_matches,
        indent=2
    )
)

print("\n===== UPSTREAM DOWNLOAD REFERENCES =====")

for line in readme_candidates:

    print(line)

print("\n===== CHECKPOINT-RELATED ISSUES =====")

for item in issue_candidates:

    print(
        item["title"],
        item["url"]
    )

save_json(
    OUT / "local_checkpoint_inventory.json",
    inventory
)

save_json(
    OUT / "git_history_matches.json",
    history_matches
)

save_json(
    OUT / "checkpoint_source_references.json",
    references
)

save_json(
    OUT / "environment_audit.json",
    environment
)

save_json(
    OUT / "public_repository_responses.json",
    remote_results
)

save_json(
    OUT / "public_checkpoint_candidates.json",
    {
        "release_assets": public_assets,
        "tree_matches": tree_matches,
        "readme_references": readme_candidates,
        "related_issues": issue_candidates
    }
)

local_presence = {
    name: any(
        row["size_bytes"] > 0
        and not row["git_lfs_pointer"]
        for row in inventory[name]
    )
    for name in REQUIRED
}

print("\n===== FINAL PROTECTED ARTIFACT CHECK =====")

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(assessment_hashes)

assert git("rev-parse", "HEAD") == EXPECTED_COMMIT

assert git("status", "--porcelain") == ""

print("[PASS] Original repository unchanged")
print("[PASS] Previous research unchanged")

report = {
    "completed_implementation_step": 91,
    "original_repository": (
        "https://github.com/BaitingLuo/Dynamic_Simplex"
    ),
    "original_commit": EXPECTED_COMMIT,
    "original_repository_verified": True,
    "local_checkpoint_presence": local_presence,
    "alternative_model_ckpt_candidates": len(
        inventory["model.ckpt"]
    ),
    "historical_checkpoint_matches": len(
        history_matches
    ),
    "public_release_assets": len(public_assets),
    "public_tree_checkpoint_candidates": len(
        tree_matches
    ),
    "upstream_checkpoint_download_references": len(
        readme_candidates
    ),
    "checkpoint_related_public_issues": len(
        issue_candidates
    ),
    "github_api_status": {
        name: response.get("status")
        for name, response in remote_results.items()
    },
    "public_search_complete_for_requested_endpoints": all(
        response.get("status") == 200
        for response in remote_results.values()
    ),
    "checkpoint_files_downloaded": False,
    "checkpoint_files_executed": False,
    "checkpoint_provenance_verified": False,
    "checkpoint_compatibility_verified": False,
    "legacy_environment_installed": False,
    "original_dynamic_simplex_reproduced": False,
    "original_artifacts_unchanged": True,
    "all_audit_implementation_checks_passed": True
}

save_json(
    OUT / "verification.json",
    report
)

print("\n===== FINAL REPRODUCTION AUDIT =====")

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 91 AUDIT COMPLETED SUCCESSFULLY")
print("=" * 65)
