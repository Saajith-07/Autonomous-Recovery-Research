import sys
import time
import numpy as np
import torch

print("=" * 55)
print("GPU VERIFICATION TEST")
print("=" * 55)

print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available(), "CUDA unavailable"

device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)

print("GPU:", props.name)
print("Compute capability:", torch.cuda.get_device_capability(0))
print("VRAM (GB):", round(props.total_memory / 1024**3, 2))
print("cuDNN:", torch.backends.cudnn.version())

torch.manual_seed(42)

# Test 1: NumPy interoperability
array = np.array([1, 2, 3], dtype=np.float32)
tensor = torch.from_numpy(array).to(device)
assert np.array_equal(tensor.cpu().numpy(), array)
print("\nNumPy interoperability: PASSED")

# Test 2: GPU matrix multiplication
a = torch.randn(1024, 1024, device=device)
b = torch.randn(1024, 1024, device=device)

torch.cuda.synchronize()
start = time.perf_counter()

c = a @ b

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

assert c.is_cuda
assert torch.isfinite(c).all().item()

print("GPU matrix multiplication: PASSED")
print("Result shape:", c.shape)
print("Execution time (ms):", round(elapsed * 1000, 3))

# Test 3: LSTM training
model = torch.nn.LSTM(
    input_size=12,
    hidden_size=32,
    num_layers=1,
    batch_first=True
).to(device)

head = torch.nn.Linear(32, 1).to(device)

optimizer = torch.optim.Adam(
    list(model.parameters()) + list(head.parameters()),
    lr=0.001
)

x = torch.randn(32, 20, 12, device=device)
y = torch.randint(0, 2, (32, 1), device=device).float()

criterion = torch.nn.BCEWithLogitsLoss()
initial_weight = head.weight.detach().clone()

print("\nLSTM training test:")

for epoch in range(5):
    optimizer.zero_grad()

    output, _ = model(x)
    prediction = head(output[:, -1, :])

    loss = criterion(prediction, y)

    assert torch.isfinite(loss).item()

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch + 1}: Loss = {loss.item():.6f}")

torch.cuda.synchronize()

assert not torch.equal(initial_weight, head.weight.detach())

print("\nLSTM forward propagation: PASSED")
print("Backpropagation: PASSED")
print("Optimizer updates: PASSED")

print("Peak GPU memory (MB):",
      round(torch.cuda.max_memory_allocated() / 1024**2, 2))

print("=" * 55)
print("ALL GPU VERIFICATION TESTS PASSED")
print("=" * 55)
