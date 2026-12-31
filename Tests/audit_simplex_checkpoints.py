import os
import json
import hashlib
import zipfile
import pickletools
from pathlib import Path
from collections import defaultdict

root = Path(os.environ["SIMPLEX_ROOT"])

files = sorted(
    p for p in root.rglob("*")
    if p.is_file()
    and p.name.endswith((".pth", ".pth.tar", ".ckpt"))
    and "site-packages" not in p.parts
)

inventory = []
hash_groups = defaultdict(list)

for path in files:

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    checksum = digest.hexdigest()

    record = {
        "path": str(path.relative_to(root)),
        "size_bytes": path.stat().st_size,
        "sha256": checksum,
        "format": "unknown",
        "pickle_globals": []
    }

    print("\nFILE:", record["path"])
    print("SIZE:", record["size_bytes"])
    print("SHA256:", checksum)

    assert record["size_bytes"] > 0

    if zipfile.is_zipfile(str(path)):

        record["format"] = "ZIP archive"

        with zipfile.ZipFile(str(path)) as archive:

            damaged = archive.testzip()
            assert damaged is None, damaged

            names = archive.namelist()

            record["archive_entries"] = names

            print("ZIP integrity: PASS")
            print("Archive entries:", len(names))

            for name in names:

                if not name.endswith("data.pkl"):
                    continue

                info = archive.getinfo(name)

                if info.file_size > 16 * 1024 * 1024:
                    print("Pickle metadata too large; skipped")
                    continue

                data = archive.read(name)

                try:
                    for opcode, argument, position in pickletools.genops(data):

                        if opcode.name == "GLOBAL":
                            record["pickle_globals"].append(
                                str(argument)
                            )

                        elif opcode.name == "STACK_GLOBAL":
                            record["pickle_globals"].append(
                                "STACK_GLOBAL: unresolved"
                            )

                except Exception as error:
                    record["inspection_error"] = str(error)

    else:

        with path.open("rb") as file:
            header = file.read(16)

        record["header_hex"] = header.hex()

        if header.startswith(b"\x80"):
            record["format"] = "Legacy pickle-based format"

        print("Header:", header.hex())

    print("FORMAT:", record["format"])

    globals_found = sorted(set(record["pickle_globals"]))

    record["pickle_globals"] = globals_found

    for name in globals_found:
        print("PICKLE REFERENCE:", name)

    inventory.append(record)
    hash_groups[checksum].append(record["path"])

print("\n===== DUPLICATE CHECKPOINT GROUPS =====")

duplicates = []

for checksum, paths in hash_groups.items():

    if len(paths) > 1:

        duplicates.append({
            "sha256": checksum,
            "paths": paths
        })

        print("\nSHA256:", checksum)

        for path in paths:
            print(" ", path)

print("\n===== CHECKPOINT INVENTORY SUMMARY =====")

print("Physical checkpoint files:", len(files))
print("Unique file hashes:", len(hash_groups))
print("Duplicate groups:", len(duplicates))

lbc = root / "trained_models/Learning_by_cheating/model.ckpt"

lbc_present = lbc.is_file() and lbc.stat().st_size > 0

print("LBC checkpoint present:", lbc_present)

report = {
    "physical_files": len(files),
    "unique_hashes": len(hash_groups),
    "duplicate_groups": duplicates,
    "lbc_checkpoint_present": lbc_present,
    "checkpoints": inventory,
    "deserialization_performed": False
}

destination = Path(
    "Documentation/baselines/simplex_checkpoint_audit.json"
)

destination.write_text(
    json.dumps(report, indent=2)
)

print("Audit saved:", destination)
print("No checkpoint deserialization performed.")
