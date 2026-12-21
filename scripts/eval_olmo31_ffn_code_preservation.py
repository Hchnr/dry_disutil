"""Suppress the math-improving FFN columns while preserving their code response."""

import argparse
import hashlib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.generation import prompt
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from scripts import eval_olmo31_donor_topology_factorial as factorial
from scripts import fit_olmo31_execution_delta_restore as prior_solver
from scripts import olmo31_execution_delta_restore as runner
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

NAME = "olmo31_ffn_code_preservation"
REPORT = REPORTS / NAME
WORK = Path("results/ifeval_fusion") / NAME
ART = factorial.ART.parent / NAME
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
SOURCE = runner.REPORT / "extended"
CAPTURE = runner.WORK / "extended" / "train_code31.json"
SCALE = 0.75
SEED = 2026121917


def rank(label, row):
    return hashlib.sha256(f"{SEED}/{label}/{row['id']}".encode()).digest()


def training():
    proof = read_json(SOURCE / "fit_protocol.json")
    verify(SOURCE / "protocol.json", proof["study_sha256"])
    verify(CAPTURE, proof["sources"][str(CAPTURE)])
    unlock = read_json(SOURCE / "protocol.json")
    training_prefixes = {x["row"]["id"]: x["ids"] for x in unlock["train"]}
    donor_lost = {r["id"] for r in proof["protected"] if r.get("was_lost")}
    shared, losses = [], []
    for row in read_json(CAPTURE)["rows"]:
        if row["correct"] and row["finish"] != "length" and row["generated"]:
            v = {"id": row["id"], "input": training_prefixes[row["id"]], "continuation": row["generated"], "group": "code"}
            (losses if row["id"] in donor_lost else shared).append(v)
    code = sorted(losses, key=lambda x: rank("loss", x)) + sorted(shared, key=lambda x: rank("code", x))
    math = sorted((r for r in proof["protected"] if r["group"] == "math"), key=lambda x: rank("math", x))
    if len(code) < 24 or len(math) != 12 or len(losses) > 16:
        raise ValueError("Insufficient archived correct mathematics or program trajectories")
    return code[:16] + math[:8], code[16:24] + math[8:]


def freeze():
    if LOCK.is_file():
        plan = read_json(LOCK)
        for name, digest in plan["sources"].items():
            verify(Path(name), digest)
        return plan
    before = factorial.freeze()
    pools = runner.pools
    blocked, prior = pools.banned_rows()
    catalogs = sorted(set(REPORTS.glob("*/plan.json")) | set(REPORTS.glob("**/protocol.json")))
    for file in catalogs:
        blocked.extend(pools.row_fields(read_json(file)))
    math1 = pools.take("ffn-code-preservation-m500", runner.fresh_math(), 24, blocked)
    blocked.extend(x["question"] for x in math1)
    math2 = pools.take("ffn-code-preservation-gsm", pools.train_rows(), 48, blocked)
    previous = read_json(SOURCE / "protocol.json")
    code_blocked = [x["row"]["question"] for x in previous["train"] + previous["blind"]]
    code = pools.take("ffn-code-preservation-mbpp-test", pools.mbpp_rows(11, 510, "test"), 72, code_blocked, True)
    settings = previous["settings"] | {"batch_size": 18}
    stock = Tokenizer.from_file(settings["tokenizer"])
    math_tok = Tokenizer.from_file(str(runner.folder("math31") / "tokenizer.json"))
    cases = []
    for row in math1 + math2 + code:
        text, limit = prompt(row, settings)
        ids = stock.encode(text, add_special_tokens=False).ids
        if ids != math_tok.encode(text, add_special_tokens=False).ids:
            raise ValueError("Teacher input IDs differ")
        cases.append({"row": row, "ids": ids, "limit": 1024 if row["task"] == "gsm_diag" else limit})
    train, reserved = training()
    if {x["row"]["id"] for x in cases} & {x["id"] for x in train + reserved}:
        raise ValueError("Training and task records overlap")
    paths = (Path(__file__), Path(runner.__file__), Path(prior_solver.__file__), factorial.LOCK, factorial.native.MASKS,
             SOURCE / "protocol.json", SOURCE / "fit_protocol.json", CAPTURE, runner.m500.DATA,
             pools.prior.TRAIN, pools.source_math.old_mbpp.CORPUS, *prior, *catalogs)
    proof = {"sources": {str(p): sha(p) for p in set(paths)}, "parameters": before["parameters"],
             "settings": settings, "blind": cases, "fit_traces": train, "local_holdout_traces": reserved,
             "bootstrap": [10_000, SEED], "sample_per_trajectory": 48, "uniform_attenuation": SCALE,
             "code_loss_weight": 2.0, "ridge_relative": 0.08,
             "scope": "Closed-form 128-dimensional feature response fit on previously generated correct traces, with "
                      "an independent trace probe. Apply it only to the stock donor attention-unchanged FFN mask. "
                      "Compare real BF16 displacement matched per-layer uniform suppression. Both candidates receive "
                      "the same fixed free generation screen; only the preregistered confidence gate can open formal testing. "
                      "MATH-500 and GSM8K author training questions exclude earlier records. Official MBPP test is held "
                      "out from construction, with the earlier execution blind prompts removed; other project fits may "
                      "previously have used these official program prompts."}
    return factorial.original.budget.energy.previous.seal(LOCK, proof)


def captured(model, plan, masks, device):
    all_rows = {i: [] for i in range(len(masks))}
    positions = None
    ids_at = [torch.tensor(x, device=device) for x in masks]
    with ExitStack() as stack, olmo_layer_rope(model):
        for i, layer in enumerate(model.model.layers):
            def hook(_, args, layer=i):
                h = args[0][0].index_select(0, positions).index_select(1, ids_at[layer])
                all_rows[layer].append(h.float().cpu())

            stack.callback(layer.mlp.down_proj.register_forward_pre_hook(hook).remove)
        for row in plan["fit_traces"] + plan["local_holdout_traces"]:
            n = len(row["continuation"])
            used = min(plan["sample_per_trajectory"], n)
            positions = torch.linspace(0, n - 1, used, device=device).long() + len(row["input"]) - 1
            x = torch.tensor([row["input"] + row["continuation"][:-1]], device=device)
            model.model(input_ids=x, use_cache=False)
    return all_rows


def normalize(h, w, device):
    x = h.to(device)
    energy = (x @ w.T).square().mean().clamp_min(1e-12)
    return (x / (energy * x.shape[0]).sqrt()).double()


def intervention(before, code, math, plan):
    x = sum(h.T @ h for h in math) / len(math)
    y = sum(h.T @ h for h in code) / len(code)
    eye = torch.eye(x.shape[0], dtype=x.dtype, device=x.device)
    ridge = plan["ridge_relative"] * (x + y).diagonal().mean()
    fit = torch.linalg.solve(x + plan["code_loss_weight"] * y + ridge * eye, x + ridge * eye).T
    norm = torch.linalg.matrix_norm(fit, ord=2).clamp_min(1.0)
    delta = -plan["uniform_attenuation"] * (before.float() @ (fit / norm).float())
    return (before.float() + delta).to(before.dtype), float(norm)


def probe(w, after, xs, scale):
    full = torch.cat(xs).float() @ (-scale * w).T
    update = torch.cat(xs).float() @ (after.float() - w).T
    baseline = prior_solver.square(full)
    return {"change_energy_relative_full": prior_solver.square(update) / baseline,
            "aligned_full_change": float((update * full).sum(dtype=torch.float64)) / baseline}


@torch.inference_mode()
def build(device):
    plan = freeze()
    if FIT.is_file():
        verify(LOCK, read_json(FIT)["protocol_sha256"])
        return
    started = monotonic()
    parent = runner.folder("donor_only")
    source = read_json(runner.receipt("donor_only"))
    verify(parent / "model.safetensors", source["weights_sha256"])
    torch.cuda.set_device(device)
    source_model = load_checkpoint(parent, device)
    masks = [r["removed"] for r in read_json(factorial.native.MASKS)["ffn"]]
    snapshots = captured(source_model, plan, masks, device)
    del source_model
    torch.cuda.empty_cache()
    model = read_weights(parent)
    candidates = {"restore": model.copy(), "uniform": model.copy()}
    diagnostics = {}
    for i, columns in enumerate(masks):
        key = f"model.layers.{i}.mlp.down_proj.weight"
        before = model[key].to(device).index_select(1, torch.tensor(columns, device=device)).contiguous()
        fit, hold = {"math": [], "code": []}, {"math": [], "code": []}
        traces = plan["fit_traces"] + plan["local_holdout_traces"]
        for j, (row, trace) in enumerate(zip(snapshots[i], traces, strict=True)):
            bank = fit if j < len(plan["fit_traces"]) else hold
            bank[trace["group"]].append(normalize(row, before.float(), device))
        chosen, norm = intervention(before, fit["code"], fit["math"], plan)
        target = prior_solver.square(chosen.float() - before.float())
        uniform, dose = prior_solver.matched(before, -before.float(), target, SEED + i)
        diagnostics[str(i + 1)] = {"operator_scale": norm, "candidate_energy": target, "uniform": dose,
                                   "heldout": {"restore": {k: probe(before.float(), chosen, v, SCALE) for k, v in hold.items()},
                                               "uniform": {k: probe(before.float(), uniform, v, SCALE) for k, v in hold.items()}}}
        for role, result in (("restore", chosen), ("uniform", uniform)):
            candidates[role][key] = model[key].index_copy(1, torch.tensor(columns), result.cpu())
        if i % 8 == 7:
            print("fitted layers", i + 1, flush=True)
    for role, state in candidates.items():
        count = sum(t.numel() for t in state.values())
        if count != plan["parameters"] or len(state) != 355:
            raise ValueError("Stock tensor geometry changed")
        target = ART / role
        digest = write_student(state, read_json(parent / "config.json"), parent, target)
        copyfile(parent / "chat_template.jinja", target / "chat_template.jinja")
        with safe_open(target / "model.safetensors", framework="pt", device="cpu") as f:
            if any(not torch.equal(v.view(torch.int16), f.get_tensor(k).view(torch.int16)) for k, v in state.items()):
                raise ValueError("Stored BF16 checkpoint failed the round trip")
        write_json(REPORT / f"{role}.json", {"protocol_sha256": sha(LOCK), "weights_sha256": digest, "parameters": count,
                                             "tokenizer_sha256": sha(target / "tokenizer.json"),
                                             "config_sha256": sha(target / "config.json")})
        print(role, "exported", digest, flush=True)
    tokens = sum(len(r["input"]) + len(r["continuation"]) - 1 for r in plan["fit_traces"] + plan["local_holdout_traces"])
    write_json(FIT, {"protocol_sha256": sha(LOCK), "input_positions_replayed": tokens,
                     "forward_sequences": len(plan["fit_traces"] + plan["local_holdout_traces"]),
                     "new_teacher_generated_positions": 0, "backward": 0, "layers": diagnostics,
                     "seconds": monotonic() - started})


@contextmanager
def active():
    plan = freeze()
    with patch.multiple(runner, REPORT=REPORT, LOCK=LOCK, WORK=WORK, ART=ART, freeze=lambda: plan):
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "run", "report"))
    parser.add_argument("--role", choices=runner.ROLES)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "build":
        build(args.device)
    elif args.action == "report":
        with active():
            runner.report()
    elif args.role:
        with active():
            runner.run("blind", args.role, args.device)
    else:
        parser.error("select a blind arm")
