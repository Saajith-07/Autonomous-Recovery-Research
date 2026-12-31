import json
from pathlib import Path

def read_trace(path):
    path = Path(path)

    if not path.is_file():
        return []

    lines = path.read_bytes().splitlines(keepends=True)

    rows = []

    for line in lines:
        if not line.endswith(b"\n"):
            continue

        row = json.loads(line)

        if row["step"] != len(rows):
            raise ValueError("Invalid trace sequence")

        rows.append(row)

    return rows
