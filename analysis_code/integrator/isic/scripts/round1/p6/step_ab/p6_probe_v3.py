"""P6 GPU visibility and J2/retry identity diagnosis using synthetic inputs."""

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


class ProbeCheckFailed(RuntimeError):
    pass


def require(condition, label):
    if not condition:
        raise ProbeCheckFailed(label)


def report(name, **fields):
    print(name + " " + json.dumps(fields, sort_keys=True), flush=True)


def report_gpu_list(name):
    raw = os.environ.get(name)
    if raw is None:
        report(name, context="step", state="unset", entries=None)
    else:
        entries = sum(bool(entry.strip()) for entry in raw.split(","))
        report(name, context="step", state="set" if entries else "empty", entries=entries)


def report_determinism(torch, phase):
    report(
        "determinism",
        phase=phase,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cublas_workspace_match=os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
    )


def check_cuda(torch):
    try:
        available = torch.cuda.is_available()
    except Exception:
        available = None
    if available is None:
        report("cuda_is_available", state="error")
    else:
        report("cuda_is_available", state="ok", available=available)

    try:
        count = torch.cuda.device_count()
    except Exception:
        count = None
    if count is None:
        report("cuda_device_count", state="error")
    else:
        report("cuda_device_count", state="ok", count=count)

    if available is not True or count != 1:
        report("cuda_initialization", state="skipped")
    require(available is not None, "cuda_availability_query")
    require(count is not None, "cuda_device_count_query")
    require(available, "cuda_unavailable")
    require(count == 1, "cuda_device_count")

    try:
        torch.cuda.init()
    except Exception:
        report("cuda_initialization", state="error")
        raise ProbeCheckFailed("cuda_initialization") from None
    report("cuda_initialization", state="ok")


def report_runtime(torch):
    try:
        gpu = torch.cuda.get_device_name()
        capability = torch.cuda.get_device_capability()
        torch_version = str(torch.__version__)
        cuda_version = torch.version.cuda
        cudnn_version = torch.backends.cudnn.version()
    except Exception:
        raise ProbeCheckFailed("runtime_signature") from None

    require(bool(re.fullmatch(r"[A-Za-z0-9 ._+()-]+", gpu)), "runtime_signature")
    require(bool(re.fullmatch(r"[A-Za-z0-9_.+!-]+", torch_version)), "runtime_signature")
    require(cuda_version is None or bool(re.fullmatch(r"[A-Za-z0-9_.+!-]+", cuda_version)), "runtime_signature")

    driver = []
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pass
    driver_ok = bool(driver) and all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", value) for value in driver)
    report(
        "runtime_signature",
        gpu=gpu,
        capability=capability,
        driver=sorted(set(driver)) if driver_ok else None,
        driver_query="ok" if driver_ok else "error",
        torch=torch_version,
        cuda=cuda_version,
        cudnn=cudnn_version,
    )
    require(driver_ok, "driver_query")


def load_functions(path, digests, names, namespace):
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == digests[path.name], "code_pin")
    tree = ast.parse(source, filename=str(path))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in functions} == names, "code_functions")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)


def main():
    code, venv, receipt = map(Path, sys.argv[1:])
    prefix_match = Path(sys.prefix).resolve() == venv.resolve()
    report("venv_prefix", match=prefix_match)
    require(prefix_match, "venv_prefix")
    live = subprocess.run([sys.executable, "-I", "-m", "pip", "freeze", "--all"],
                          check=True, capture_output=True, text=True).stdout.splitlines()
    expected = json.loads(receipt.read_bytes())["freeze"]
    freeze_match = live == expected
    report("pip_freeze", match=freeze_match)
    require(freeze_match, "pip_freeze")

    import numpy as np
    import torch
    from torchvision.models import resnet50

    report_gpu_list("CUDA_VISIBLE_DEVICES")
    report_gpu_list("SLURM_JOB_GPUS")
    report_gpu_list("SLURM_STEP_GPUS")
    gpus_per_task = os.environ.get("SLURM_GPUS_PER_TASK", "")
    report(
        "slurm_gpus_per_task",
        context="step",
        count=int(gpus_per_task) if re.fullmatch(r"[0-9]{1,5}", gpus_per_task) else None,
    )
    check_cuda(torch)
    report_determinism(torch, "baseline")
    report_runtime(torch)
    source = code / "isic/isic2017"
    j2_receipt = code.parent.parent / "results/external_ham10000/HAM_RECEIPT.json"
    receipt_bytes = j2_receipt.read_bytes()
    require(hashlib.sha256(receipt_bytes).hexdigest() ==
            "ca12185bca8e525af1768b2d643a3b4bcbf511986c9d799e4328b9fad2c3fcc0", "ham_receipt_hash")
    code_pins = json.loads(receipt_bytes)["code_sha256"]
    digests = {name: code_pins["isic/isic2017/" + name] for name in ("train.py", "infer.py")}

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        trunk = resnet50(weights=None).eval()
        x = torch.rand((3, 3, 64, 64), dtype=torch.float32)
    batches = [(x[:2], None, torch.arange(2)), (x[2:], None, torch.arange(2, 3))]

    class RequeueFlag:
        def check(self):
            return None

    flag = RequeueFlag()
    train = {"torch": torch, "np": np, "RequeueFlag": RequeueFlag, "NO_FLAG": flag, "D4_ORDER": 8}
    load_functions(source / "train.py", digests, {"normalise_rgb", "d4_torch", "set_determinism", "predict"}, train)
    train.update(CanvasRGBSet=lambda *unused: None, loader=lambda *unused: batches)
    infer = {"torch": torch, "np": np, "Path": Path, "T": SimpleNamespace(**train),
             "AD": SimpleNamespace(HEADS=["synthetic"])}
    load_functions(source / "infer.py", digests, {"predict_views"}, infer)
    device = torch.device("cuda")
    trunk.to(device)
    im = {"imagenet_mean": [0.485, 0.456, 0.406], "imagenet_std": [0.229, 0.224, 0.225]}

    class SyntheticHead(torch.nn.Module):
        def __init__(self, grid):
            super().__init__()
            self.grid = grid

        def forward(self, v):
            base = trunk.maxpool(trunk.relu(trunk.bn1(trunk.conv1(v))))
            base = trunk.layer4(trunk.layer3(trunk.layer2(trunk.layer1(base))))
            shape = (4, 4) if self.grid else (1, 1)
            a = torch.nn.functional.adaptive_avg_pool2d(base, shape).flatten(1)
            return torch.stack((a.mean(1), a[:, ::2].mean(1)), 1), a

    def forward(grid, original):
        layers = (trunk.conv1, trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4)
        stages = [[] for _ in layers]
        def tap(bucket):
            def hook(module, args, output):
                tensor = output.detach().cpu().contiguous().numpy()
                bucket.append(hashlib.sha256(tensor.tobytes()).digest())
            return hook
        handles = [layer.register_forward_hook(tap(bucket)) for layer, bucket in zip(layers, stages)]
        model = SyntheticHead(grid).eval()
        try:
            if original:
                logits, _, activations = infer["predict_views"](model, None, 3, im, {"eval_batch": 2}, device, flag)
                stages = [calls[::8] for calls in stages]
            else:
                logits, activations, rows = train["predict"](model, batches, im, device, flag)
                require(np.array_equal(rows, np.arange(3)), "row_order")
            return stages, activations, logits
        finally:
            for handle in handles:
                handle.remove()

    def first_difference(left, right):
        for name, a, b in zip(("stem", "layer1", "layer2", "layer3", "layer4"), left[0], right[0]):
            if a != b:
                return name
        if not np.array_equal(left[1], right[1]):
            return "pool"
        return "head" if not np.array_equal(left[2], right[2]) else "none"

    baseline = {grid: forward(grid, False) for grid in (True, False)}
    train["set_determinism"](17)
    report_determinism(torch, "matched")
    for grid, initial in baseline.items():
        reference = forward(grid, True)
        matched = forward(grid, False)
        kind = "grid" if grid else "pooled"
        print(kind + "_first_default_difference " + first_difference(reference, initial))
        print(kind + "_first_matched_difference " + first_difference(reference, matched))
        require(np.allclose(reference[2], matched[2], atol=5e-5, rtol=5e-5), "logit_closeness")

    print("P6 synthetic PASS", flush=True)


if __name__ == "__main__":
    try:
        main()
    except ProbeCheckFailed as error:
        print("P6 synthetic STOP " + str(error), flush=True)
        sys.exit(1)
    except Exception:
        print("P6 synthetic STOP unexpected_exception", flush=True)
        sys.exit(1)
