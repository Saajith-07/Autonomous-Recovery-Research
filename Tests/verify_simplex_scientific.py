import io
import sys
import importlib
import numpy as np

packages = [
    "numpy", "scipy", "sklearn", "pandas",
    "matplotlib", "cv2", "joblib", "tqdm",
    "six", "torch", "torchvision", "PIL"
]

print("\n===== PACKAGE IMPORT VERIFICATION =====")

for name in packages:
    module = importlib.import_module(name)
    print(name, getattr(module, "__version__", "unknown"), "PASS")

from scipy.stats import beta, poisson
from scipy.integrate import quad
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import cv2
import joblib
import torch
import torchvision
import PIL

results = {}

def run_test(name, function):
    print("\n===== " + name + " =====")

    try:
        function()
        results[name] = True
        print("RESULT: PASS")
    except Exception as error:
        results[name] = False
        print("RESULT: FAIL")
        print(type(error).__name__, str(error))


def scipy_test():
    samples = beta.rvs(
        6, 2, size=1000, random_state=40
    )

    survival = beta.sf(0.5, 6, 2)
    probability = poisson.pmf(2, 3)
    integral, error = quad(lambda x: x*x, 0, 1)

    assert np.isfinite(samples).all()
    assert 0 <= survival <= 1
    assert 0 <= probability <= 1
    assert abs(integral - 1.0/3.0) < 1e-8

    print("Beta survival:", survival)
    print("Poisson probability:", probability)
    print("Integration:", integral)


def sklearn_test():
    data = np.array([
        [0., 0.],
        [1., 1.],
        [5., 5.]
    ])

    model = NearestNeighbors(n_neighbors=1)
    model.fit(data)

    distances, indices = model.kneighbors(
        [[0.1, 0.1]]
    )

    assert indices[0, 0] == 0

    print("Nearest index:", indices[0, 0])
    print("Distance:", distances[0, 0])


def pandas_test():
    data = pd.DataFrame({
        "sensor": ["camera", "lidar", "radar"],
        "healthy": [1, 0, 1]
    })

    assert data["healthy"].sum() == 2

    buffer = io.StringIO()
    data.to_csv(buffer, index=False)
    buffer.seek(0)

    restored = pd.read_csv(buffer)

    assert restored.equals(data)
    print(restored)


def opencv_test():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[25:75, 25:75] = 255

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    score = cv2.Laplacian(
        blurred, cv2.CV_64F
    ).var()

    assert gray.shape == (100, 100)
    assert np.isfinite(score)
    assert score > 0

    print("Image shape:", gray.shape)
    print("Blur score:", score)


def matplotlib_test():
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4])

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)

    assert buffer.getbuffer().nbytes > 0

    print("PNG bytes:", buffer.getbuffer().nbytes)


def joblib_test():
    original = {"values": np.arange(10)}

    buffer = io.BytesIO()
    joblib.dump(original, buffer)
    buffer.seek(0)

    restored = joblib.load(buffer)

    assert np.array_equal(
        original["values"], restored["values"]
    )

    print("Serialization successful")


def gpu_test():
    assert torch.__version__ == "1.7.1+cu110"
    assert torchvision.__version__ == "0.8.2+cu110"
    assert np.__version__ == "1.21.6"
    assert PIL.__version__ == "7.0.0"
    assert torch.cuda.is_available()

    x = torch.ones((128, 128), device="cuda")
    y = torch.mm(x, x)

    torch.cuda.synchronize()

    assert torch.all(y == 128).item()

    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA computation successful")


run_test("SCIPY STATISTICS", scipy_test)
run_test("SCIKIT-LEARN", sklearn_test)
run_test("PANDAS CSV", pandas_test)
run_test("OPENCV IMAGE PROCESSING", opencv_test)
run_test("MATPLOTLIB RENDERING", matplotlib_test)
run_test("JOBLIB SERIALIZATION", joblib_test)
run_test("PROTECTED CUDA ENVIRONMENT", gpu_test)

print("\n===== FINAL SUMMARY =====")

for name, passed in results.items():
    print(name, ":", "PASS" if passed else "FAIL")

print("Tests passed:", sum(results.values()), "/", len(results))

if not all(results.values()):
    sys.exit(1)

print("ALL SCIENTIFIC TESTS PASSED")
