import sys
import time
import torch
import torchvision
import torch.nn as nn

print("===== DYNAMIC SIMPLEX GPU VERIFICATION =====")
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA runtime:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())

assert torch.cuda.is_available(), "CUDA unavailable"

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))
print("Architectures:", torch.cuda.get_arch_list())

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.cuda.reset_peak_memory_stats()

results = {}

def run_test(name, function):
    print("\n===== " + name + " =====")
    try:
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        results[name] = True
        print("Elapsed: {:.4f} seconds".format(elapsed))
        print("RESULT: PASS")
    except Exception as error:
        results[name] = False
        print("RESULT: FAIL")
        print(type(error).__name__, str(error))


def matrix_test():
    a = torch.randn(1024, 1024, device=device)
    b = torch.randn(1024, 1024, device=device)
    c = torch.mm(a, b)

    assert c.shape == (1024, 1024)
    assert torch.isfinite(c).all().item()

    print("Output shape:", tuple(c.shape))
    print("Device:", c.device)


def convolution_test():
    model = nn.Conv2d(
        3, 32, kernel_size=3, padding=1
    ).to(device)

    x = torch.randn(2, 3, 224, 224, device=device)

    with torch.no_grad():
        y = model(x)

    assert y.shape == (2, 32, 224, 224)
    assert torch.isfinite(y).all().item()

    print("Output shape:", tuple(y.shape))


def lstm_test():
    model = nn.LSTM(
        input_size=3,
        hidden_size=64,
        num_layers=2,
        bidirectional=True,
        batch_first=True
    ).to(device)

    model.eval()

    x = torch.randn(4, 60, 3, device=device)

    with torch.no_grad():
        y, (h, c) = model(x)

    assert y.shape == (4, 60, 128)
    assert torch.isfinite(y).all().item()

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(y.shape))
    print("Hidden shape:", tuple(h.shape))


def classifier_test():
    model = nn.Sequential(
        nn.Linear(7680, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 2)
    ).to(device)

    model.eval()

    x = torch.randn(4, 7680, device=device)

    with torch.no_grad():
        y = model(x)
        probabilities = torch.softmax(y, dim=1)

    assert y.shape == (4, 2)
    assert torch.isfinite(probabilities).all().item()

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(4, device=device)
    )

    print("Output shape:", tuple(y.shape))
    print("Probabilities:", probabilities.cpu().numpy())


def torchvision_test():
    boxes = torch.tensor([
        [0., 0., 100., 100.],
        [10., 10., 90., 90.],
        [150., 150., 200., 200.]
    ], device=device)

    scores = torch.tensor(
        [0.9, 0.8, 0.7], device=device
    )

    keep = torchvision.ops.nms(boxes, scores, 0.5)

    assert keep.cpu().tolist() == [0, 2]

    print("Retained indices:", keep.cpu().tolist())


run_test("CUDA MATRIX MULTIPLICATION", matrix_test)
run_test("CUDA CONVOLUTION", convolution_test)
run_test("BIDIRECTIONAL LSTM", lstm_test)
run_test("CLASSIFICATION NETWORK", classifier_test)
run_test("TORCHVISION CUDA NMS", torchvision_test)

print("\n===== FINAL SUMMARY =====")

for name, passed in results.items():
    print(name + ": " + ("PASS" if passed else "FAIL"))

print("Peak allocated GPU memory:",
      round(torch.cuda.max_memory_allocated() / 1024**2, 2),
      "MiB")

passed_count = sum(results.values())

print("Tests passed:", passed_count, "/", len(results))

if all(results.values()):
    print("FINAL RESULT: ALL GPU TESTS PASSED")
else:
    print("FINAL RESULT: GPU COMPATIBILITY ISSUE")
    sys.exit(1)
