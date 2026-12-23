"""An explicit generator on the neuron device is rejected."""
import torch
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"

print(versions())
failed = 0
try:
    g = torch.Generator(device="neuron").manual_seed(0)
    print("torch.Generator(device='neuron'): created")
except Exception as e:  # noqa: BLE001
    g = None
    failed += 1
    print(f"torch.Generator(device='neuron'): {type(e).__name__}: {str(e)[:200]}")
calls = {
    "randn": lambda: torch.randn(4, device="neuron", generator=g),
    "rand": lambda: torch.rand(4, device="neuron", generator=g),
    "randperm": lambda: torch.randperm(4, device="neuron", generator=g),
    "randint": lambda: torch.randint(0, 9, (4,), device="neuron", generator=g),
    "normal_": lambda: torch.empty(4, device="neuron").normal_(generator=g),
}
if g is not None:
    for name, f in calls.items():
        try:
            print(f"{name}: ok {f().cpu().tolist()}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"{name}: {type(e).__name__}: {str(e)[:200]}")
print("RESULT:", f"BUG REPRODUCED ({failed} call(s) raised)" if failed else "all calls work")
