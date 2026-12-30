import torch

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Selected device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

A = torch.rand(1000, 1000, device=device)
B = torch.rand(1000, 1000, device=device)

C = torch.matmul(A, B)

print("Result shape:", C.shape)
print("Computation device:", C.device)
print("Sample result:", C[0, 0].item())