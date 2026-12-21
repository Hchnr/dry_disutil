"""Reassign the same BF16 midpoint moves to protect code activations."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill import bf16_rounding_guard as guard
from scripts import eval_olmo31_ffn_tie_replication as official
from scripts import olmo3_causal_late_margin_tasks as code_a
from scripts import olmo3_masked_probability_qk_tasks as code_b
from scripts import olmo31_ffn_tie_rounding as linear
from scripts import olmo31_teacher_ffn_tie_rounding as teacher
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = teacher.REPORT / "code_guard"
WORK = teacher.WORK / "code_guard"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
READ = linear.READ
ROLE = "protected"


def code_docs(rows, tokenizer):
    out = []
    for q in sorted(rows, key=lambda q: official.order("guard", q["id"])):
        text = q["reference"].strip()
        native = tokenizer.encode(text, add_special_tokens=False).ids
        plain = " ".join(q["question"].split())
        all_ids = tokenizer.encode(text + "\n# " + plain, add_special_tokens=False).ids
        if len(native) >= 32 and len(all_ids) >= linear.WIDTH:
            out.append({"id": q["id"], "ids": all_ids[:linear.WIDTH],
                        "native_code_positions": min(len(native), linear.WIDTH)})
    if len(out) < 18:
        raise ValueError(f"Need 18 independently authored code prefixes, found {len(out)}")
    return out


def freeze():
    before = teacher.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    old = READ(teacher.BUILD)
    verify(teacher.LOCK, old["protocol_sha256"])
    replication = official.freeze()
    tokenizer = Tokenizer.from_file(str(Path(before["models"]["half"]["path"]) / "tokenizer.json"))
    a, b = code_docs(code_a.cases(), tokenizer), code_docs(code_b.fixtures(), tokenizer)
    independent, calibration = a[12:18] + b[12:18], a[:12] + b[:12]
    if {d["id"] for d in independent} & {d["id"] for d in calibration}:
        raise ValueError("Code calibration and local audit overlap")
    if {tuple(d["ids"]) for d in independent} & {tuple(d["ids"]) for d in calibration}:
        raise ValueError("Duplicate code text across frozen splits")
    files = (Path(__file__), Path(guard.__file__), teacher.LOCK, teacher.BUILD, official.LOCK,
             Path(code_a.__file__), Path(code_b.__file__))
    plan = before | {
        "pins": {str(p): sha(p) for p in files}, "original_candidate": old["models"]["coordinated"],
        "code_fit": calibration, "code_hold": independent, "official_replication_identity": sha(official.LOCK),
        "models": replication["sources"], "sweeps": 2, "block_width": 64, "minimum_guard_gain": 0.03,
        "max_relative_wiki_regression": 0.0025,
        "method": "Start from the frozen teacher-response variant. Move a nonzero rounding step to another exact "
                  "tie in the same row with the same signed step. Require a local loss decrease in two teacher "
                  "response cohorts and two midpoint code preservation cohorts. In each block of 64, a row can "
                  "take one swap. A native fit gate requires 3% lower code deviation on both halves and permits "
                  "0.25% higher Wiki reconstruction loss on either half. Code prefixes are fixed previously "
                  "authored safe reference functions outside the official benchmark.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def code_target(z, layer, weight):
    return layer.post_feedforward_layernorm(F.linear(z, weight)).float()


def create_cohorts(z, w, raw_target):
    normalized = F.normalize(z.float(), dim=-1)
    error = (F.linear(z, w).float() - raw_target) / z.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return tuple((x.flatten(0, 1), y.flatten(0, 1).T.contiguous())
                 for x, y in zip(normalized.chunk(2), error.chunk(2), strict=True))


def repair_one(plan, index, layer, wiki, code, ckpts):
    key = linear.weight_key(index, "down")
    z, x = wiki[1], code[1]
    norm = layer.post_feedforward_layernorm
    half, left, right, prior = (ckpts[r].tensor(key).to(x.device) for r in ("half", "code", "math31", "prior"))
    midpoint, move = linear.rounding.midpoint_ties(left, right, half)
    delta = prior.float() - half.float()
    selected = delta != 0
    if not torch.equal(delta, move * selected):
        raise ValueError("The reference movement does not consist of valid ties")
    wiki_target = teacher.native_target(index, layer, wiki, ckpts)
    code_raw = F.linear(x, half).float()
    reference = F.linear(z, prior).float()
    direction = wiki_target / norm.weight.float()
    scale = ((reference * direction).sum(-1, keepdim=True) /
             direction.square().sum(-1, keepdim=True).clamp_min(1e-12)).clamp_min(0.)
    cohorts = create_cohorts(z, prior, scale * direction) + create_cohorts(x, prior, code_raw)
    result = guard.quota_preserving_swaps(move, selected, cohorts, seed=plan["seed"] + index,
                                         block_width=plan["block_width"], sweeps=plan["sweeps"])
    proposed = (half.float() + move * result).to(half.dtype)
    if not torch.equal((prior.float() - midpoint).abs(), (proposed.float() - midpoint).abs()):
        raise ValueError("The nearest scalar midpoint error changed")
    proposed_delta = proposed.float() - half.float()
    for previous, current in zip(delta.split(128), proposed_delta.split(128), strict=True):
        if not torch.equal(previous.sort(1).values, current.sort(1).values):
            raise ValueError("The signed BF16 movement per row changed")
    code_goal = code_target(x, layer, half)
    guard_before, guard_after = (teacher.physical_losses(x, norm, w, code_goal) for w in (prior, proposed))
    wiki_before, wiki_after = (teacher.physical_losses(z, norm, w, wiki_target) for w in (prior, proposed))
    accept = bool((guard_after <= guard_before * (1 - plan["minimum_guard_gain"])).all()
                  and (wiki_after <= wiki_before * (1 + plan["max_relative_wiki_regression"])).all())
    record = {"layer": index, "accepted": accept, "fixed_physical_moves": int(selected.sum()),
              "changed_weight_placements": int(selected.logical_xor(result).sum()),
              "wiki_before": wiki_before.tolist(), "wiki_after": wiki_after.tolist(),
              "code_before": guard_before.tolist(), "code_after": guard_after.tolist()}
    return key, (proposed if accept else prior).cpu().contiguous(), record


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    specs = plan["models"] | {"prior": plan["original_candidate"]}
    root = Path(specs["half"]["path"])
    with ExitStack() as stack:
        ckpts = {r: Checkpoint(stack, specs[r]) for r in ("half", "code", "math31", "prior")}
        model = linear.controls.panel.BASE.common.load_model(root, device)
        wiki = linear.activations(model, plan["fit"])
        code = linear.activations(model, plan["code_fit"])
        replacement, rows = {}, []
        for index in linear.LAYERS:
            key, weight, record = repair_one(plan, index, model.model.layers[index], wiki[index], code[index], ckpts)
            if record["accepted"]:
                replacement[key] = weight
            rows.append(record)
            print(record, flush=True)
        proposed = None
        if replacement:
            with patch.object(linear.controls.writer, "WORK", WORK):
                prior = Path(specs["prior"]["path"])
                proposed = linear.controls.writer.write_model(ckpts["prior"], replacement, prior,
                                                              ROLE, plan["parameters"])
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "model": proposed, "layers": rows,
                       "calibration_positions": {"wiki_reused": len(plan["fit"]) * linear.WIDTH,
                                                 "code_reference_prefixes": len(plan["code_fit"]) * linear.WIDTH}})


@torch.inference_mode()
def held(plan, device):
    saved = READ(BUILD)
    verify(LOCK, saved["protocol_sha256"])
    if saved["model"] is None:
        return
    groups = {"previous_code_prompt": plan["held"]["code"], "unseen_reference_code": plan["code_hold"],
              "wiki_validation": plan["held"]["wiki"], "arithmetic_prompt": plan["held"]["math"]}
    with ExitStack() as stack:
        checkpoints = {r: Checkpoint(stack, spec) for r, spec in {
            "half": plan["models"]["half"], "prior": plan["original_candidate"], ROLE: saved["model"],
        }.items()}
        model = linear.controls.panel.BASE.common.load_model(Path(plan["models"]["half"]["path"]), device)
        output = {}
        for label, docs in groups.items():
            inputs = linear.activations(model, docs)
            table = {}
            for index in linear.LAYERS:
                current = model.model.layers[index]
                x = inputs[index][1]
                key = linear.weight_key(index, "down")
                body = {r: code_target(x, current, checkpoint.tensor(key).to(device))
                        for r, checkpoint in checkpoints.items()}
                reference = body["half"]
                table[index] = {r: (v.double() - reference).square().sum((-1, -2)).tolist()
                                for r, v in body.items() if r != "half"}
            output[label] = table
            print(label, "held BF16 responses complete", flush=True)
    write_json(REPORT / "held.json", {"protocol_sha256": sha(LOCK), "postnorm_sse_by_window": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", nargs="+", choices=("freeze", "construct", "held", "run"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    locked = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
            continue
        with (linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            if action == "construct":
                construct(locked, device)
            elif action == "held":
                held(locked, device)
            else:
                proof = READ(BUILD)
                verify(LOCK, proof["protocol_sha256"])
                if proof["model"] is not None:
                    protocol = official.freeze()
                    evaluation = protocol | {"sources": protocol["sources"] | {ROLE: proof["model"]}}
                    with patch.multiple(official, WORK=WORK, LOCK=LOCK, REPORT=REPORT):
                        official.run(evaluation, ROLE, device)
