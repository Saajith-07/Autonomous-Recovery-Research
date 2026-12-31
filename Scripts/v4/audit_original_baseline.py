import json
import hashlib
import subprocess
import re

from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path.cwd()

REPO = ROOT / "Baselines/Dynamic_Simplex"

OUT = ROOT / "Results/v4/reproduction"

EXPECTED_COMMIT = (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

REQUIRED = [
    "epoch=24.ckpt",
    "VAE_Interpolation_1000_3.pth"
]

def sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def git(*args):

    return subprocess.check_output(
        ["git", "-C", str(REPO), *args],
        text=True
    ).strip()

def github_api(url):

    try:

        request = Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Academic-Reproduction-Audit"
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


print("===== PROTECTING EXISTING RESEARCH =====")

protected = json.loads(
    (
        ROOT /
        "Results/v4/protocol/protected_artifacts.json"
    ).read_text()
)

for path, digest in protected.items():

    assert sha(ROOT / path) == digest, path

print(
    "[PASS]",
    len(protected),
    "protected files unchanged"
)

print("===== ORIGINAL REPOSITORY VERIFICATION =====")

assert REPO.is_dir()

commit = git("rev-parse", "HEAD")

assert commit == EXPECTED_COMMIT

assert git("status", "--porcelain") == ""

print("[PASS] Original commit:", commit)

remote = git(
    "config",
    "--get",
    "remote.origin.url"
)

match = re.search(
    r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$",
    remote
)

assert match is not None

owner, repository = match.groups()

assert re.fullmatch(r"[\w.-]+", owner)
assert re.fullmatch(r"[\w.-]+", repository)

slug = owner + "/" + repository

print("Original GitHub repository:", slug)

tracked = git("ls-files").splitlines()

print("Tracked source files:", len(tracked))

print("===== LOCAL CHECKPOINT INVENTORY =====")

inventory = {}

for name in REQUIRED:

    candidates = []

    for path in REPO.rglob(name):

        if path.is_file():

            with path.open("rb") as f:
                beginning = f.read(128)

            lfs_pointer = beginning.startswith(
                b"version https://git-lfs.github.com/spec/v1"
            )

            candidates.append({
                "path": str(path.relative_to(REPO)),
                "size_bytes": path.stat().st_size,
                "sha256": sha(path),
                "git_lfs_pointer": lfs_pointer
            })

    inventory[name] = candidates

    print(name, candidates if candidates else "MISSING")

print("===== CHECKPOINT SOURCE REFERENCES =====")

references = []

for name in REQUIRED:

    result = subprocess.run(
        [
            "git", "-C", str(REPO),
            "grep", "-n", "-I", "-F",
            "-e", name, "--"
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode in [0, 1]

    references.extend(
        result.stdout.splitlines()
    )

for line in references:
    print(line)

print("===== DEPENDENCY AND DOCUMENTATION INVENTORY =====")

documents = []

for relative in tracked:

    path = REPO / relative

    if not path.is_file():
        continue

    name = path.name.lower()

    if (
        name.startswith("readme")
        or name.startswith("requirements")
        or name.startswith("environment")
        or name.startswith("license")
        or name == "setup.py"
        or name == "pyproject.toml"
    ):

        if path.stat().st_size <= 300000:

            documents.append({
                "path": relative,
                "content": path.read_text(
                    errors="replace"
                )
            })

print("Relevant documentation files:", len(documents))

print("===== PUBLIC GITHUB AVAILABILITY =====")

base = "https://api.github.com/repos/" + slug

repository_response = github_api(base)

releases_response = github_api(
    base + "/releases?per_page=100"
)

tree_response = github_api(
    base + "/git/trees/" + commit + "?recursive=1"
)

release_assets = []

for release in releases_response.get("data", []):

    if not isinstance(release, dict):
        continue

    for asset in release.get("assets", []):

        release_assets.append({
            "release": release.get("tag_name"),
            "name": asset.get("name"),
            "size": asset.get("size"),
            "url": asset.get("browser_download_url")
        })

published_tree = tree_response.get(
    "data", {}
)

checkpoint_tree = [
    item for item in published_tree.get("tree", [])
    if Path(item["path"]).name in REQUIRED
]

print(
    "Repository API status:",
    repository_response.get("status")
)

print(
    "Release API status:",
    releases_response.get("status")
)

print(
    "Tree API status:",
    tree_response.get("status")
)

print(
    "Published exact-name checkpoint entries:",
    checkpoint_tree
)

print("Public release assets:", release_assets)

print("===== FINAL RESEARCH PROTECTION =====")

assert git("rev-parse", "HEAD") == commit

assert git("status", "--porcelain") == ""

for path, digest in protected.items():

    assert sha(ROOT / path) == digest, path

local_presence = {
    name: any(
        item["size_bytes"] > 0
        and not item["git_lfs_pointer"]

        for item in inventory[name]
    )
    for name in REQUIRED
}

report = {
    "implementation_step": 74,
    "original_repository":
        "https://github.com/" + slug,
    "original_commit": commit,
    "original_repository_unchanged": True,
    "protected_artifacts_unchanged": True,
    "required_checkpoint_local_presence":
        local_presence,
    "repository_api_status":
        repository_response.get("status"),
    "release_api_status":
        releases_response.get("status"),
    "tree_api_status":
        tree_response.get("status"),
    "tree_truncated":
        published_tree.get("truncated"),
    "published_exact_name_entries":
        checkpoint_tree,
    "release_assets": release_assets,
    "checkpoint_compatibility_verified": False,
    "original_system_reproduced": False,
    "all_audit_checks_passed": True
}

(OUT / "dependency_audit.json").write_text(
    json.dumps(report, indent=4)
)

(OUT / "source_references.json").write_text(
    json.dumps({
        "checkpoint_inventory": inventory,
        "checkpoint_references": references,
        "documentation": documents,
        "repository_api": repository_response,
        "releases_api": releases_response
    }, indent=4)
)

print(json.dumps(report, indent=4))

print("STEP 74 REPRODUCTION AUDIT COMPLETED")
