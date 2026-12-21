"""Run fixed factorial arms through the original native task evaluators."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_order_role_regression as utility
from scripts import olmo31_reciprocal_ffn_factorial as study
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = study.REPORT, study.WORK
MATH_RAW, CODE_RAW = WORK / "math", WORK / "code"
REG = REPORT / "evaluation_registration.json"
signature, original = study.signature, study.previous
math, code = original.math, original.code


def export_spec(path, raw):
    root = Path(raw["path"])
    return {"path": str(root), "shards": {"model.safetensors": raw["weights_sha256"]},
            "receipt": str(path), "receipt_sha256": sha(path), "config_sha256": raw["config_sha256"],
            "tokenizer_sha256": raw["tokenizer_sha256"]}


def register():
    if REG.exists():
        setting = study.ffn.study.leases.pinned(REG)
        return setting, study.read(study.MATH_REG), study.read(study.CODE_REG)
    plan = study.freeze()
    physics = study.compose()
    code_spec = study.ffn.study.leases.pinned(study.ffn.PROOF)["model"]
    raw_models = {study.FFN: export_spec(study.ffn.PROOF, code_spec),
                  study.ROLE: export_spec(study.RECEIPT, physics)}
    old_math = original.MATH_DIR / "checkpoints.json"
    old_code = original.CODE_DIR / "checkpoints.json"
    archived_math, archived_code = study.read(old_math), study.read(old_code)
    for file, record in ((study.MATH_PROTO, archived_math), (study.CODE_PROTO, archived_code)):
        verify(file, record["protocol_sha256"])
    baselines = {r: archived_math["models"][r] for r in (study.BASE, study.ATTN, *study.TEACHERS)}
    if any(baselines[k] != archived_code["models"][k] for k in baselines):
        raise ValueError("Historical math/code baselines have different weights or configurations")
    models = baselines | raw_models
    inputs = [r for path in (study.MATH_PROTO, study.CODE_PROTO) for r in study.read(path)["cases"]]
    for name, spec in models.items():
        path = Path(spec["path"])
        verify(path / "config.json", spec["config_sha256"])
        verify(path / "tokenizer.json", spec["tokenizer_sha256"])
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in inputs):
            raise ValueError(f"The frozen inputs changed under {name}")
    owned_math = {"protocol_sha256": sha(study.MATH_PROTO), "models": models}
    write_json(study.MATH_REG, owned_math)
    owned_code = {"protocol_sha256": sha(study.CODE_PROTO), "blind_registry_sha256": sha(study.MATH_REG),
                  "blind_math_gate_source_sha256": sha(study.MATH_PROTO), "models": models}
    write_json(study.CODE_REG, owned_code)
    refs = (Path(__file__), study.LOCK, study.RECEIPT, study.MATH_REG, study.CODE_REG, old_math, old_code,
            signature.HELD, signature.study.LOCK, utility.design.earlier.math.LOCK)
    record = {"pins": {str(p): sha(p) for p in refs}, "native_roles": study.NATIVE_ROLES, "models": models,
              "cases": plan["cases"],
              "scope": "Use historical native prompts, positional configuration, batch shape, cache and score. "
                       "Run both absent factorial cells before reading their new outcomes. No held sample is "
                       "used to construct, rank or change the single joint artifact."}
    write_json(REG, record)
    return record, owned_math, owned_code


def run_main(domain, role, gpu):
    _, _, code_reg = register()
    if role not in study.NATIVE_ROLES:
        raise ValueError("The other four cells already have verified benchmark records")
    lease = original.merge.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if domain == "math":
            with patch.multiple(math, LOCK=study.MATH_PROTO, MODELS=study.MATH_REG, WORK=MATH_RAW):
                math.run(role, f"cuda:{gpu}")
        else:
            plan = study.read(study.CODE_PROTO)
            torch.set_num_threads(4)
            torch.cuda.set_device(gpu)
            with patch.multiple(code, LOCK=study.CODE_PROTO, REGISTRY=study.CODE_REG, WORK=CODE_RAW):
                code.run_one(plan, code_reg, role, gpu)


def secondary_path(role, domain):
    return REPORT / f"{role}_{domain}_native.json"


@torch.inference_mode()
def run_secondary(domains, role, gpu):
    protocol, _, _ = register()
    todo = [name for name in domains if not secondary_path(role, name).exists()]
    if not todo:
        return
    raw = protocol["models"][role]
    original_plan = signature.models()
    spec = {"path": raw["path"], "weights_sha256": raw["shards"]["model.safetensors"],
            "tokenizer_sha256": raw["tokenizer_sha256"], "config_sha256": raw["config_sha256"]}
    plan = original_plan | {"models": original_plan["models"] | {role: spec}}
    with signature.study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = signature.study.open_role(plan, role, device)
        for name in todo:
            evidence = {}
            if name == "signature":
                config = signature.suite.freeze()
                selected = Path(signature.evaluation_protocol()["held"])
                cases = signature.study.READ(selected)
                for shape in config["batch"]:
                    rows, _, _ = signature.guard.generate(model, tok, cases, config | {"batch": shape}, plan["stops"])
                    evidence[str(shape)] = rows
            elif name == "human":
                rows, selected = utility.generate_code(model, tok, plan["stops"])
                evidence["whole"] = rows
            elif name == "gsm36":
                rows, selected = utility.generate_math(model, tok)
                evidence["whole"] = rows
            else:
                raise ValueError(f"Unknown secondary protocol {name}")
            print(role, name, [(k, len(v), sum(r["correct"] for r in v), sum(r["strict"] for r in v))
                               for k, v in evidence.items()], flush=True)
            refs = (REG, Path(selected), Path(raw["receipt"]))
            write_json(secondary_path(role, name), {"pins": {str(p): sha(p) for p in refs}, "role": role, "domain": name,
                                                  "gpu": gpu, "model": raw, "results": evidence})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    cli.add_argument("--role", choices=study.ROLES, default=study.ROLE)
    cli.add_argument("--panels", nargs="+", choices=study.DOMAINS, default=["math"])
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "register":
        register()
    else:
        main = [panel for panel in options.panels if panel in ("math", "code")]
        secondary = [panel for panel in options.panels if panel not in main]
        for panel in main:
            run_main(panel, options.role, options.gpu)
        if secondary:
            run_secondary(secondary, options.role, options.gpu)
