import json
import subprocess
from pathlib import Path

import requests

ROOT = Path.cwd()

REPO = ROOT / "Baselines/Dynamic_Simplex"

OUT = ROOT / "Results/v2/reproduction"

assert REPO.is_dir()

def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args],
        text=True
    ).strip()

commit = git("rev-parse", "HEAD")

assert commit == (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

assert git("status", "--porcelain") == ""

print("[PASS] Original source commit preserved")
print("[PASS] Original repository clean")

files = git("ls-tree", "-r", "--name-only", "HEAD").splitlines()

keywords = [
    "epoch=24.ckpt",
    "VAE_Interpolation_1000_3.pth"
]

print("===== LOCAL CHECKPOINT INVENTORY =====")

checkpoints = []

for file in REPO.rglob("*"):

    if not file.is_file():
        continue

    if file.name.endswith((
        ".ckpt", ".pth", ".pth.tar", ".pt"
    )):
        checkpoints.append({
            "path": str(file.relative_to(REPO)),
            "size_bytes": file.stat().st_size
        })

for item in checkpoints:
    print(item)

required = {}

for name in keywords:

    matches = [
        item for item in checkpoints
        if Path(item["path"]).name == name
    ]

    required[name] = matches

    print(
        name,
        "PRESENT" if matches else "MISSING"
    )

print("===== ORIGINAL CODE REFERENCES =====")

references = {}

for name in keywords:

    process = subprocess.run(
        [
            "git", "-C", str(REPO),
            "grep", "-n", "-F", name, "--",
            "*.py", "*.md", "*.sh", "*.txt"
        ],
        capture_output=True,
        text=True
    )

    references[name] = process.stdout.splitlines()

    for line in references[name]:
        print(line[:600])

print("===== LICENSING INVENTORY =====")

licenses = [
    file for file in files
    if Path(file).name.lower().startswith(
        ("license", "copying")
    )
]

for license_file in licenses:
    print(license_file)

print("===== PUBLIC RELEASE AVAILABILITY =====")

session = requests.Session()

session.headers.update({
    "Accept": "application/vnd.github+json",
    "User-Agent": "Academic-Reproducibility-Audit"
})

public = {}

for repo in [
    "BaitingLuo/Dynamic_Simplex",
    "bradyz/2020_CARLA_challenge"
]:

    url = f"https://api.github.com/repos/{repo}/releases"

    try:

        response = session.get(url, timeout=20)

        entry = {"http_status": response.status_code}

        if response.status_code == 200:

            releases = response.json()

            entry["release_count"] = len(releases)

            entry["assets"] = [
                {
                    "name": asset["name"],
                    "url": asset["browser_download_url"]
                }
                for release in releases
                for asset in release.get("assets", [])
            ]

        public[repo] = entry

    except requests.RequestException as exc:

        public[repo] = {
            "status": "unverified",
            "error": str(exc)
        }

    print(repo, public[repo])

print("===== ORIGINAL WEIGHTS DISCUSSION =====")

issue = {}

try:

    response = session.get(
        "https://api.github.com/repos/"
        "bradyz/2020_CARLA_challenge/issues/53",
        timeout=20
    )

    issue["http_status"] = response.status_code

    if response.status_code == 200:

        data = response.json()

        issue.update({
            "title": data["title"],
            "state": data["state"],
            "url": data["html_url"]
        })

except requests.RequestException as exc:

    issue["status"] = "unverified"
    issue["error"] = str(exc)

print(issue)

assert git("status", "--porcelain") == ""

report = {
    "original_commit": commit,
    "repository_unchanged": True,
    "local_checkpoint_inventory": checkpoints,
    "required_checkpoint_presence": required,
    "source_references": references,
    "license_file_inventory": licenses,
    "public_release_audit": public,
    "checkpoint_access_discussion": issue,
    "full_original_system_reproduced": False,
    "checkpoint_provenance_verification_required": True,
    "direct_superiority_claim_permitted": False,
    "available_experimental_baselines": [
        "reactive",
        "fixed_recovery",
        "short_history_predictive",
        "original_own_proposed_policy"
    ]
}

(OUT / "reproduction_feasibility.json").write_text(
    json.dumps(report, indent=2)
)

print("===== REPRODUCTION AUDIT COMPLETED =====")

print(
    "Exact-name checkpoint presence:",
    {name: bool(items) for name, items in required.items()}
)

print("Full original system reproduced: FALSE")
print("Original source integrity: PASS")
