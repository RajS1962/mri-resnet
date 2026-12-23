"""Pre-requisite check for the 3D MRI ResNet-18 project.

Run in a Jupyter cell with:  %run check_setup.py
It only reads your setup; nothing is installed or changed.
"""
import importlib
import os
import platform
import shutil
import subprocess
import sys

results = []


def report(item, status, detail=""):
    results.append((status, item, detail))


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# Python and environment
report("Python 3.10+", "PASS" if sys.version_info >= (3, 10) else "FAIL",
       platform.python_version())
env = os.path.basename(sys.prefix)
report("Environment is 'pytorch'", "PASS" if env == "pytorch" else "WARN",
       sys.executable)

# Packages: (import name, pip name, required?)
packages = [
    ("torch", "torch", True), ("torchvision", "torchvision", False),
    ("monai", "monai", True), ("numpy", "numpy", True),
    ("nibabel", "nibabel", True), ("pydicom", "pydicom", False),
    ("SimpleITK", "SimpleITK", False), ("pandas", "pandas", True),
    ("matplotlib", "matplotlib", True), ("sklearn", "scikit-learn", True),
    ("tqdm", "tqdm", False), ("jupyterlab", "jupyterlab", True),
    ("notebook", "notebook", False), ("ipykernel", "ipykernel", True),
    ("ipywidgets", "ipywidgets", False), ("tensorboard", "tensorboard", False),
    ("nbstripout", "nbstripout", False),
]
for module, pip_name, required in packages:
    try:
        mod = importlib.import_module(module)
        report(pip_name, "PASS", getattr(mod, "__version__", "installed"))
    except Exception as err:
        report(pip_name, "FAIL" if required else "WARN",
               f"{type(err).__name__}: {err}"[:70])

# GPU, then one tiny training step with a 3D ResNet-18
try:
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report("GPU visible to PyTorch", "PASS",
               f"{props.name}, {props.total_memory / 1024**3:.1f} GB")
        try:
            from monai.networks.nets import resnet18

            model = resnet18(spatial_dims=3, n_input_channels=1,
                             num_classes=1).cuda()
            x = torch.randn(2, 1, 64, 64, 64, device="cuda")
            y = torch.tensor([[0.0], [1.0]], device="cuda")
            with torch.autocast("cuda"):
                loss = torch.nn.BCEWithLogitsLoss()(model(x), y)
            loss.backward()
            report("3D ResNet-18 training step", "PASS", f"loss {loss.item():.3f}")
            del model, x, y, loss
            torch.cuda.empty_cache()
        except Exception as err:
            report("3D ResNet-18 training step", "FAIL", str(err)[:70])
    else:
        report("GPU visible to PyTorch", "FAIL", f"torch {torch.__version__}")
except Exception as err:
    report("GPU visible to PyTorch", "FAIL", str(err)[:70])

# Git
if shutil.which("git"):
    report("Git", "PASS", run(["git", "--version"]))
    for key in ("user.name", "user.email"):
        report(f"git {key}", "PASS" if run(["git", "config", key]) else "FAIL",
               "set" if run(["git", "config", key]) else "not set")
else:
    report("Git", "FAIL", "not found on PATH")

# Disk space
free = shutil.disk_usage(os.getcwd()).free / 1024**3
report("Free disk space 100 GB+", "PASS" if free >= 100 else "WARN",
       f"{free:.0f} GB free")

print(f"{'STATUS':<7}{'CHECK':<30}DETAIL")
print("-" * 80)
for status, item, detail in results:
    print(f"{status:<7}{item:<30}{detail}")
fails = sum(r[0] == "FAIL" for r in results)
warns = sum(r[0] == "WARN" for r in results)
print(f"\n{fails} failed, {warns} warnings")
