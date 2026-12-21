"""Fit a one-row formatting transfer in a paired activation span."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import projected_grams
from scripts import fit_olmo31_opening_readout as previous
from scripts.ifeval_run import sha, verify, write_json

REPORT = previous.REPORT / "paired_prompt_writeback"
WORK = previous.WORK / "paired_prompt_writeback"
LOCK = REPORT / "protocol.json"
ROWS = WORK / "source_prompts.json"
READ = previous.READ
CORE = previous.fit
ANCHORS = ("code", "fusion")

TEMPLATES = {
    "header": "Return a standalone Python function in one Markdown block labeled python.\n\n{stub}",
    "trailer": "{stub}\n\nSubmit the entire implementation inside a single Python fenced block.",
    "reviewed": "Complete the implementation described below. Put imports and the function definition "
                "together inside a fenced Python code block.\n\n{stub}",
    "plain": "Return the complete implementation as plain Python. Omit all Markdown fences.\n\n{stub}",
}


def freeze():
    p = previous.freeze()
    prior_build = READ(previous.BUILD)
    verify(previous.LOCK, prior_build["protocol_sha256"])
    fusion_path = Path("reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/"
                       "teacher_skew_reciprocal/reciprocal_ffn_factorial/evaluation_registration.json")
    registry = READ(fusion_path)
    fusion = registry["models"]["reciprocal_and_ffn"]
    for role in ("code31", "math31"):
        old = READ(previous.dose.base.LOCK)["roles"]["anchor" if role == "math31" else role]
        if old["shards"] != registry["models"][role]["shards"]:
            raise ValueError("The fixed fusion was made from different original checkpoints")
    pins = (Path(__file__), previous.LOCK, previous.BUILD, previous.dose.base.LOCK,
            previous.dose.base.ROWS, fusion_path)
    if LOCK.exists():
        old = READ(LOCK)
        for name, digest in old["pins"].items():
            verify(Path(name), digest)
        verify(ROWS, old["cases_sha256"])
        return old
    models = {"code": p["model"], "fusion": fusion}
    tokenizers = [Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json")) for spec in models.values()]
    source = []
    for q in READ(previous.dose.base.ROWS):
        original, signature = q["case"], q["signature"]
        prompt = {"original": original["prompt"]} | {
            form: template.format(stub=signature["question"]) for form, template in TEMPLATES.items()
        }
        rows = {}
        for style, text in prompt.items():
            ids = tokenizers[0].encode(text, add_special_tokens=False).ids
            if any(tok.encode(text, add_special_tokens=False).ids != ids for tok in tokenizers[1:]):
                raise ValueError("The two anchors disagree on prompt tokenization")
            rows[style] = original | {"id": f"{style}/{original['id']}", "prompt": text, "input_ids": ids}
        source.append({"underlying": original["id"], "cases": rows, "signature": signature})
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    CORE.old.SAVE(ROWS, source)
    plan = {"pins": {str(q): sha(q) for q in pins}, "cases_sha256": sha(ROWS), "models": models,
            "target": p["target"], "margin": p["margin"], "math": p["math"],
            "broad_guards": p["broad_guards"], "stops": p["stops"], "limits": p["limits"],
            "parameters": p["parameters"], "reference_squared_dose": prior_build["tries"][0]["squared_dose"],
            "positive_formats": ["original", "header", "trailer", "reviewed"], "maximum_negative_changes": 1,
            "methods": ["unrestricted", "paired"],
            "scope": "Fit across several unlabeled renderings while preserving signature, plain-code and "
                     "mathematical decisions. The paired geometry uses one contrast per underlying function "
                     "between fenced and unfenced requests. The unrestricted geometry sees the same margins. "
                     "The existing Code3.1/Math3.1 Q/K-and-FFN fusion is pinned before collecting states."}
    write_json(LOCK, plan)
    return plan


def basis_for(rows, positives, negatives, broad, styles):
    first = {q["id"]: F.normalize(q["hidden"].double(), dim=0) for q in positives+negatives if q["step"] == 0}
    contrasts = []
    for item in rows:
        requested = torch.stack([first[item["cases"][s]["id"]] for s in styles]).mean(0)
        background = (first[item["cases"]["plain"]["id"]]+first[item["signature"]["id"]])*.5
        contrasts.append(requested-background)
    _, residual, norm = projected_grams(torch.stack(contrasts), broad, 1e-5)
    _, spectrum, directions = torch.linalg.svd(residual*norm[:, None], full_matrices=False)
    return directions[spectrum > spectrum[0]*1e-6], spectrum.tolist()


def paired_solve(positives, negatives, basis, target, margin):
    hidden = torch.stack([q["hidden"] for q in positives+negatives]).double()
    norms = hidden.norm(dim=1).clamp_min(1e-12)
    activation = (hidden/norms[:, None]) @ basis.T
    signs, bounds = [1.] * len(positives), [margin-q["margin"] for q in positives]
    for q in negatives:
        direction = 1. if q["winner"] == target else -1.
        gap = direction*q["margin"]
        signs.append(direction)
        bounds.append(min(margin, gap)-gap)
    signs = torch.tensor(signs, device=hidden.device)[:, None]
    bounds = torch.tensor(bounds, device=hidden.device)
    update, active = margin_floor_update(activation, activation, norms, signs, bounds, 1e-4)
    return update.double() @ basis, active


def first_counts(states, styles, target):
    return {name: sum(q["id"].startswith(name + "/") and q["winner"] == target for q in states)
            for name in styles}


@torch.inference_mode()
def run(p, role, device):
    result = REPORT / f"{role}.json"
    if result.exists():
        verify(LOCK, READ(result)["protocol_sha256"])
        return
    spec = p["models"][role]
    root = Path(spec["path"])
    rows = READ(ROWS)
    styles = p["positive_formats"]
    prompts = [q["cases"][style] for q in rows for style in styles]
    guards = [q["signature"] for q in rows] + [q["cases"]["plain"] for q in rows] + p["math"]
    token = p["target"]
    stops = set(p["stops"])
    writer = CORE.prior.replay.old.linear.controls.writer
    with ExitStack() as stack:
        bank = CORE.Checkpoint(stack, spec)
        model = previous.dose.base.held.official.BASE.common.load_model(root, device)
        if sum(q.numel() for q in model.parameters()) != p["parameters"]:
            raise ValueError("The row update requires the original same-size checkpoint")
        head = model.lm_head.weight
        base = bank.tensor(previous.KEY)[token].to(device)
        broad = previous.guard_text(model, p["broad_guards"])
        pos_before = previous.metrics(model, prompts, token, 1, stops)
        neg_before = previous.metrics(model, guards, token, 4, stops)
        initial = first_counts(pos_before, styles, token)
        basis, spectrum = basis_for(rows, pos_before, neg_before, broad, styles)
        paired, active_p = paired_solve(pos_before, neg_before, basis, token, p["margin"])
        full, active_f = previous.constraints(pos_before, neg_before, broad, token, p["margin"])
        trials, models = {}, {}
        for method, direction, active in (("unrestricted", full, active_f), ("paired", paired, active_p)):
            delta = direction.float().flatten()
            if delta.norm().item() == 0:
                trials[method] = {"active": active, "zero_direction": True}
                continue
            matched, _ = CORE.prior.reverse_match(base, -delta, p["reference_squared_dose"], 1.)
            if abs(CORE.prior.dose(base, matched)/p["reference_squared_dose"]-1.) > .0025:
                raise ValueError("BF16 matched control missed the registered radius")
            options = {"matched": matched, "fitted": (base.float()+delta).to(base.dtype)}
            for variant, candidate in options.items():
                label = f"{method}_{variant}"
                head[token].copy_(candidate)
                positives = previous.metrics(model, prompts, token, 1, stops)
                negatives = previous.metrics(model, guards, token, 4, stops)
                count = first_counts(positives, styles, token)
                breaks = previous.changes(neg_before, negatives)
                info = {"first": count, "negative_changes": breaks, "active": active,
                        "squared_dose": CORE.prior.dose(base, candidate),
                        "source_margin_min": min(q["margin"] for q in positives),
                        "broad_target_logit_shift_rms": float(
                            F.linear(broad.float(), (candidate.float()-base.float()).unsqueeze(0)).square().mean().sqrt())}
                admitted = breaks <= p["maximum_negative_changes"] and sum(count.values()) > sum(initial.values())
                trials[label] = info | {"admitted": admitted}
                print(role, label, trials[label], flush=True)
                if admitted:
                    with patch.object(writer, "WORK", WORK / role):
                        models[label] = writer.write_model(
                            bank, {previous.KEY: head.cpu().contiguous()}, root, label, p["parameters"]
                        )
                head[token].copy_(base)
    write_json(result, {"protocol_sha256": sha(LOCK), "baseline": initial, "trials": trials,
                        "models": models, "basis_rank": len(basis), "basis_spectrum": spectrum,
                        "prompt_tokens": sum(len(q["input_ids"]) for q in prompts),
                        "protected_prompt_tokens": sum(len(q["input_ids"]) for q in guards),
                        "protected_decisions": len(neg_before)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", *ANCHORS))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(plan, args.action, device)
