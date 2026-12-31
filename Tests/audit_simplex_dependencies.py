import ast
from pathlib import Path
from collections import defaultdict

root = Path.home() / (
    "Autonomous_Recovery_Research/"
    "Baselines/Dynamic_Simplex/ANTI-CARLA"
)

directories = [
    "leaderboard/team_code",
    "leaderboard/leaderboard",
    "scenario_runner/srunner",
    "LBC_performance_score",
    "LBC_safe_score",
    "AP_score_estimation",
    "OOD_time",
    "interval_estimation",
    "utils/carla_project",
    "scene_generator"
]

imports = defaultdict(set)
errors = []
count = 0

for directory in directories:
    folder = root / directory

    if not folder.exists():
        print("MISSING DIRECTORY:", directory)
        continue

    for path in folder.rglob("*.py"):
        relative = path.relative_to(root)

        if any(part in {
            "site-packages", "__pycache__",
            "venv", ".venv", "scene"
        } for part in relative.parts):
            continue

        count += 1

        try:
            tree = ast.parse(
                path.read_text(
                    encoding="utf-8",
                    errors="replace"
                )
            )
        except Exception as error:
            errors.append((str(relative), str(error)))
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    module = item.name.split(".")[0]
                    imports[module].add(str(relative))

            elif isinstance(node, ast.ImportFrom):
                if node.module and node.level == 0:
                    module = node.module.split(".")[0]
                    imports[module].add(str(relative))

print("===== BASELINE DEPENDENCY AUDIT =====")
print("Python files inspected:", count)
print("Unique import roots:", len(imports))

for module in sorted(imports):
    print("\nMODULE:", module)
    print("Referenced by:", len(imports[module]))

    for source in sorted(imports[module])[:5]:
        print("  ", source)

print("\n===== TENSORFLOW REFERENCES =====")

for module in ["tensorflow", "keras", "tensorflow_gpu"]:
    print(module, ":", len(imports.get(module, [])))

    for source in sorted(imports.get(module, [])):
        print("  ", source)

print("\n===== PARSING ERRORS =====")

for path, error in errors:
    print(path, error)

print("Total parsing errors:", len(errors))
print("===== AUDIT COMPLETED =====")
