"""Box side (A88): build stand-in checkpoints with random weights and the exact tensor names, shapes and dtypes of the originals.

Reads /workspace/specs/*.json (written on the PC from the real checkpoints) and writes into /workspace/ckpt/. The profile measures
cost (FLOPs, time, memory), which depends on shapes, not on the values, so random weights give the same cost. The real checkpoints'
sha256 is kept in the specs and recorded in the results.
Usage: python3 make_random_ckpts.py
"""
import json
import os
import shutil

import torch

SPECS = "/workspace/specs"
OUT = "/workspace/ckpt"
g = torch.Generator().manual_seed(20261126)


def tensor_for(name: str, shape, dtype: str) -> torch.Tensor:
    shape = tuple(shape)
    dt = getattr(torch, dtype)
    if dt.is_floating_point or dt.is_complex:
        if name.endswith("obj_ready"):  # a trained gate: positive in the real checkpoints, and the agent checks it
            return torch.ones(shape, dtype=dt)
        if name.endswith("running_var"):
            return torch.ones(shape, dtype=dt)
        if name.endswith("running_mean"):
            return torch.zeros(shape, dtype=dt)
        return (torch.randn(shape, generator=g) * 0.02).to(dt)
    return torch.zeros(shape, dtype=dt)


def sd_from(spec: dict) -> dict:
    return {k: tensor_for(k, v["shape"], v["dtype"]) for k, v in spec.items()}


def load(name):
    return json.load(open(os.path.join(SPECS, f"{name}.json"), encoding="utf-8"))


os.makedirs(OUT, exist_ok=True)
frozen = json.load(open(os.path.join(SPECS, "frozen_spec.json"), encoding="utf-8"))["keys"]
torch.save({"model": sd_from(frozen)}, os.path.join(OUT, "frozen_backbone.pth"))
print("frozen_backbone.pth:", len(frozen), "tensors", flush=True)

for name in ("e15", "r0ftf", "r1", "r1w4", "a86"):
    spec = load(name)
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(os.path.join(SPECS, f"{name}_run_config.json"), os.path.join(d, "run_config.json"))
    model = sd_from(spec["model"])
    stub = {"model": model, "epoch": spec.get("epoch")}
    if spec.get("config"):
        stub["config"] = spec["config"]
    if spec.get("partial"):
        stub["partial"] = True
        stub["frozen_ref"] = "frozen_backbone.pth"
    if name == "a86":
        ck_file = "snapshot_003.pth"
    else:
        ck_file = "model_epoch_030.pth" if name != "e15" else "model_epoch_015.pth"
    torch.save(stub, os.path.join(d, ck_file))
    print(f"{name}/{ck_file}: {len(model)} tensors, {spec['model_params']} params", flush=True)
    if spec.get("obj_det"):
        dc = dict((spec.get("config") or {}).get("object_det_cfg") or {})
        det_sd = sd_from(spec["obj_det"])
        torch.save({"config": {**dc, "pca": dc.get("in_ch", 256)}, "state_dict": det_sd}, os.path.join(OUT, "r1", "detector_best.pt"))
        print("  detector_best.pt:", len(det_sd), "tensors", flush=True)
    if spec.get("obj_pca"):
        basis = spec["obj_pca"]
        mean_shape, basis_shape = basis["mean"], basis["basis"]
        m = torch.randn(tuple(mean_shape), generator=g) * 0.02
        b = torch.randn(tuple(basis_shape), generator=g) * 0.02
        torch.save({"mean": m, "basis": b}, os.path.join(OUT, "r1", "obj_pca_basis.pt"))
        print("  obj_pca_basis.pt:", mean_shape, basis_shape, flush=True)
print("DONE", flush=True)
