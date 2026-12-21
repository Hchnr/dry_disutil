"""Compose unchanged attention and FFN updates and test their cross-domain interaction."""

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from scripts import eval_olmo31_sorting_ffn_margins as signature
from scripts import eval_olmo31_teacher_skew_independent as previous
from scripts.ifeval_run import sha, verify, write_json

attention, ffn = previous.merge, signature.fit
REPORT = attention.REPORT / "reciprocal_ffn_factorial"
WORK = attention.WORK / "reciprocal_ffn_factorial"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "joint_checkpoint.json"
MATH_REG, CODE_REG = REPORT / "math_registry.json", REPORT / "code_registry.json"
MATH_PROTO, CODE_PROTO = previous.MATH_DIR / "protocol.json", previous.CODE_DIR / "protocol.json"
ROLE = "reciprocal_and_ffn"
BASE, ATTN, FFN = "fixed_masked", "teacher_skew", ffn.ROLE
TEACHERS = ("code31", "math31")
ROLES = (BASE, ATTN, FFN, ROLE, *TEACHERS)
NATIVE_ROLES = (FFN, ROLE)
DOMAINS = ("math", "code", "signature", "human", "gsm36")
read = previous.READ


def freeze():
    if LOCK.exists():
        return ffn.study.leases.pinned(LOCK)
    previous.checked()
    code_plan = signature.evaluation_protocol()
    if not code_plan["cold_admitted"]:
        raise ValueError("The standalone FFN checkpoint was not admitted")
    paths = (Path(__file__), attention.LOCK, attention.REPORT / "teacher_skew.json", ffn.PROOF, signature.HELD,
             previous.LOCK, MATH_PROTO, CODE_PROTO, previous.MATH_DIR / "checkpoints.json",
             previous.CODE_DIR / "checkpoints.json", Path(code_plan["held"]))
    REPORT.mkdir(exist_ok=True)
    plan = {"pins": {str(p): sha(p) for p in paths}, "roles": ROLES, "main_domains": ["math", "code"],
            "cases": {"math": len(read(MATH_PROTO)["cases"]), "code": len(read(CODE_PROTO)["cases"]),
                      "signature": len(read(Path(code_plan["held"])))},
            "target_ffn": "model.layers.31.mlp.down_proj.weight", "parameters": 7298011136,
            "build_calibration_tokens": 0, "build_teacher_forwards": 0, "bootstrap_seed": 202612201405,
            "bootstrap_draws": 20000,
            "scope": "Test exact composition of the already frozen Q/K reciprocal-gain and signature FFN edits "
                     "with no refit, scale search or changes to either support. Compare all four factorial cells "
                     "on the same historical benchmark inputs, and both complete teachers. Measure interaction "
                     "on strict math completion and executed code. Signature prompts and utility are distinct "
                     "transfer panels. Historical results are already visible; this is a locked transfer study."}
    write_json(LOCK, plan)
    print("factorial frozen", plan["cases"], sha(LOCK), flush=True)
    return plan


def slots(spec):
    return Path(spec["path"]) / "model.safetensors"


def open_source(stack, spec):
    path = slots(spec)
    verify(path, spec["weights_sha256"])
    return stack.enter_context(safe_open(path, framework="pt", device="cpu"))


def disjoint_sources(original, reciprocal, written, target):
    keys = original.keys()
    if reciprocal.keys() != keys or written.keys() != keys:
        raise ValueError("Native inventories of the three source checkpoints differ")
    tensors, changed, count = {}, {ATTN: {}, FFN: {}}, 0
    for name in keys:
        base, attn, ffn_weight = (handle.get_tensor(name) for handle in (original, reciprocal, written))
        if any(x.shape != base.shape or x.dtype != torch.bfloat16 for x in (base, attn, ffn_weight)):
            raise ValueError(f"Source geometry differs at {name}")
        count += base.numel()
        tensors[name] = base
        if not torch.equal(attn.view(torch.int16), base.view(torch.int16)):
            if not name.endswith((".self_attn.q_norm.weight", ".self_attn.k_norm.weight")):
                raise ValueError(f"Reciprocal gains changed an unexpected tensor: {name}")
            tensors[name] = attn
            changed[ATTN][name] = int((attn.view(torch.int16) != base.view(torch.int16)).sum())
        if not torch.equal(ffn_weight.view(torch.int16), base.view(torch.int16)):
            if name != target or name in changed[ATTN]:
                raise ValueError(f"Code FFN edit is outside its disjoint support: {name}")
            tensors[name] = ffn_weight
            changed[FFN][name] = int((ffn_weight.view(torch.int16) != base.view(torch.int16)).sum())
    if not changed[ATTN] or list(changed[FFN]) != [target]:
        raise ValueError("Both disjoint edits must have nonempty physical support")
    return tensors, changed, count


@torch.inference_mode()
def compose():
    plan = freeze()
    if RECEIPT.exists():
        return ffn.study.leases.pinned(RECEIPT)
    models = attention.checked()["models"]
    original = models[BASE]
    if "weights_sha256" not in original:
        original = original | {"weights_sha256": original["shards"]["model.safetensors"]}
    reciprocal = read(attention.REPORT / "teacher_skew.json")
    proof = ffn.study.leases.pinned(ffn.PROOF)
    written = proof["model"]
    targets = (original, reciprocal, written)
    root = Path(original["path"])
    configs = ("config.json", "tokenizer.json")
    for name in configs:
        for other in targets:
            verify(Path(other["path"]) / name, sha(root / name))
    WORK.mkdir(exist_ok=True)
    target = WORK / ROLE
    with ExitStack() as stack:
        tensors, changed, count = disjoint_sources(
            *(open_source(stack, spec) for spec in targets), plan["target_ffn"])
        if count != plan["parameters"] or len(tensors) != 355:
            raise ValueError("The artifact must have the original native inventory")
        if not target.exists():
            with TemporaryDirectory(dir=WORK) as directory:
                staged = Path(directory) / ROLE
                staged.mkdir()
                for asset in root.iterdir():
                    if asset.is_file() and asset.suffix not in (".safetensors", ".bin") and not asset.name.endswith(
                        ".index.json"
                    ):
                        shutil.copy2(asset, staged / asset.name)
                save_file(tensors, staged / "model.safetensors", metadata={"format": "pt"})
                staged.rename(target)
        for name in configs:
            verify(target / name, sha(root / name))
        with safe_open(target / "model.safetensors", framework="pt", device="cpu") as saved:
            if saved.keys() != sorted(tensors) or any(
                not torch.equal(saved.get_tensor(name).view(torch.int16), tensor.view(torch.int16))
                for name, tensor in tensors.items()
            ):
                raise ValueError("Cold materialized tensor inventory is not the exact disjoint composition")
    receipt = {"pins": {str(LOCK): sha(LOCK)}, "role": ROLE, "path": str(target), "parameters": count,
               "weights_sha256": sha(target / "model.safetensors"), "config_sha256": sha(target / "config.json"),
               "tokenizer_sha256": sha(target / "tokenizer.json"), "tensor_count": len(tensors),
               "changed_elements": changed, "source_weights_sha256": {
                   role: spec["weights_sha256"] for role, spec in zip((BASE, ATTN, FFN), targets, strict=True)}}
    write_json(RECEIPT, receipt)
    print("disjoint composition", {r: sum(d.values()) for r, d in changed.items()}, count, flush=True)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "compose"))
    if cli.parse_args().action == "freeze":
        freeze()
    else:
        compose()
