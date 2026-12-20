"""P6 synthetic test of the J2 and retry forward paths without study inputs."""

import ast
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


class ProbeCheckFailed(RuntimeError):
    pass


def require(condition, label):
    if not condition:
        raise ProbeCheckFailed(label)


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
    if not prefix_match:
        print("venv_prefix_live " + str(Path(sys.prefix).resolve()))
        print("venv_prefix_expected " + str(venv.resolve()))
    require(prefix_match, "venv_prefix")
    live = subprocess.run([sys.executable, "-I", "-m", "pip", "freeze", "--all"],
                          check=True, capture_output=True, text=True).stdout.splitlines()
    expected = json.loads(receipt.read_bytes())["freeze"]
    if live != expected:
        for side, extra in (("live_only", set(live) - set(expected)),
                            ("receipt_only", set(expected) - set(live))):
            for entry in sorted(extra):
                match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", entry)
                if match:
                    print("pip_diff " + side + " " + match[1] + "==" + match[2])
                    continue
                name = re.match(r"[A-Za-z0-9_.-]+(?=\s+@\s+|==)", entry)
                print("pip_diff " + side + " " + (name[0] if name else "package-name-unavailable")
                      + " version-unavailable")
        if set(live) == set(expected):
            print("pip_diff ordering-only")
    require(live == expected, "pip_freeze")

    import numpy as np
    import torch
    from torchvision.models import resnet50

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "cuda_device_count")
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
    for grid, initial in baseline.items():
        reference = forward(grid, True)
        matched = forward(grid, False)
        kind = "grid" if grid else "pooled"
        print(kind + "_first_default_difference " + first_difference(reference, initial))
        print(kind + "_first_matched_difference " + first_difference(reference, matched))
        require(np.allclose(reference[2], matched[2], atol=5e-5, rtol=5e-5), "logit_closeness")
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True).stdout.splitlines()
    require(driver and all(value.replace(".", "").isdigit() for value in driver), "driver_query")
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
                      "driver": sorted(set(driver)), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                      "cudnn": torch.backends.cudnn.version()}, sort_keys=True))
    print("P6 synthetic identity PASS. Historic hardware parity requires separate evidence.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        label = str(error) if isinstance(error, ProbeCheckFailed) else "unexpected_exception"
        print("P6 synthetic STOP " + type(error).__name__ + " " + label, file=sys.stderr)
        sys.exit(1)
