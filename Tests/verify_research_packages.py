import importlib
import sys

packages = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "hmmlearn",
    "matplotlib",
    "seaborn",
    "cv2",
    "PIL",
    "joblib",
    "yaml",
    "tqdm",
    "pytest",
    "tensorboard",
    "jupyterlab",
    "ipykernel",
    "torch"
]

passed = 0
failed = 0

print("=" * 65)
print("RESEARCH PACKAGE VERIFICATION")
print("=" * 65)

print("Python:", sys.version.split()[0])
print()

for package in packages:
    try:
        module = importlib.import_module(package)
        version = getattr(module, "__version__", "Available")

        print(f"[PASS] {package:15s} {version}")
        passed += 1

    except Exception as error:
        print(f"[FAIL] {package:15s} {error}")
        failed += 1

print("=" * 65)
print("Total packages:", len(packages))
print("Passed:", passed)
print("Failed:", failed)

import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("=" * 65)

if failed or not torch.cuda.is_available():
    sys.exit(1)

print("ALL RESEARCH PACKAGE CHECKS PASSED")
