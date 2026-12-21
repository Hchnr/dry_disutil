"""Fit static attention teacher differences from isolated author fork/stop traces."""

import argparse
import fcntl
import hashlib
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_fusion_branch_transport_extension as extension
from scripts import eval_olmo31_transfer_budget as external
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json

BASE = external.REPORT.parents[2]
REPORT = external.REPORT / "attention_terminal_transport"
ROOT = Path("/tmp/dry_disutil_20261218")
WORK = ROOT / "olmo31_attention_terminal_transport"
LOCK = REPORT / "protocol.json"
LEASE = ROOT / "cuda4.lease"
GPU = "cuda:4"
ROLES = ("directed", "depth_rotated")
FIXED = "fixed_masked"
GROUPS = tuple((side, block) for side in ("v", "o") for block in range(4))
EPSILON = 0.5
REQUESTS = {"math": 40, "code": 40}
READ = external.read


def digest_key(value):
    return hashlib.sha256(f"olmo31-terminal-transport-v1/{value}".encode()).digest()


def case_map(rows):
    return {x["id"]: x for x in rows}


def training(plan):
    math_root = ROOT / "olmo31_rational_branch_scout"
    math_lock = BASE / "rational_branch_scout/protocol.json"
    math_plan = READ(math_lock)
    cases = case_map(math_plan["cases"])
    model_paths = [math_root / f"{r}.json" for r in ("math31", FIXED)]
    donor_rows, native_rows = [READ(p) for p in model_paths]
    for raw in (donor_rows, native_rows):
        verify(math_lock, raw["protocol_sha256"])
    donor, native = (case_map(x["rows"]) for x in (donor_rows, native_rows))
    cases_in = sorted(cases, key=digest_key)
    records = []
    for i in cases_in:
        a, b = donor[i], native[i]
        if a["strict"] and not b["strict"]:
            first = next((j for j, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
            if first is None or first >= 32 or len(a["tokens"]) > 1152:
                continue
            records.append({"id": i, "question": cases[i]["question"], "domain": "math", "kind": "transfer",
                            "context": cases[i]["input_ids"], "completion": a["tokens"], "width": len(a["tokens"]),
                            "labels": [{"at": first, "type": "fork", "want": a["tokens"][first], "avoid": b["tokens"][first]},
                                       {"at": len(a["tokens"]), "type": "stop"}]})
    num_math_transfer = len(records)
    extras = [i for i in cases_in if native[i]["strict"] and 48 <= len(native[i]["tokens"]) <= 850][:6]
    for i in extras:
        ids = native[i]["tokens"]
        records.append({"id": i, "question": cases[i]["question"], "domain": "math", "kind": "protect",
                        "context": cases[i]["input_ids"], "completion": ids, "width": len(ids),
                        "labels": [{"at": k, "type": "keep"} for k in (len(ids) // 2, len(ids) - 8, len(ids))]})
    code_cases = case_map(READ(extension.DATA)["fit"])
    program_raw = extension.WORK / "fusion.json"
    program = READ(program_raw)
    verify(extension.LOCK, program["protocol_sha256"])
    code_baseline = case_map(program["rows"])
    code_support = extension.REPORT / "math_teacher_rescue/support.json"
    support = READ(code_support)
    codec = Tokenizer.from_file(str(Path(plan["models"][FIXED]["path"]) / "tokenizer.json"))
    for row in support["rows"]:
        if not row["strict_supported"]:
            continue
        i, pos = row["id"], row["zero_based_native_position"]
        c, orig = code_cases[i], code_baseline[i]
        if pos >= len(orig["tokens"]) or orig["tokens"][pos] != row["fusion_token"]:
            raise ValueError("The exact causally tested native branch drifted")
        records.append({"id": i, "question": c["question"], "domain": "code", "kind": "transfer",
                        "context": codec.encode(c["prompt"], add_special_tokens=False).ids,
                        "completion": orig["tokens"][:pos], "width": pos,
                        "labels": [{"at": pos, "type": "fork", "want": row["teacher_token"],
                                    "avoid": row["fusion_token"]}]})
    num_code_transfer = len(records) - num_math_transfer - len(extras)
    examples = sorted((i for i,v in code_baseline.items() if v["verdict"] == "pass" and 32 <= len(v["tokens"]) <= 384),
                      key=digest_key)[:8]
    for i in examples:
        c, row = code_cases[i], code_baseline[i]
        ids = row["tokens"]
        last = len(ids) if row["finish"] == "eos" else len(ids) - 1
        records.append({"id": i, "question": c["question"], "domain": "code", "kind": "protect",
                        "context": codec.encode(c["prompt"], add_special_tokens=False).ids, "completion": ids[:last],
                        "width": last, "labels": [{"at": j, "type": "keep"} for j in (1, len(ids) // 2, last)]})
    if num_math_transfer != 2 or num_code_transfer != 3 or len(extras) != 6 or len(examples) != 8:
        raise ValueError("The frozen disjoint native fitting support changed")
    seen = set()
    for domain in plan["dataset"].values():
        seen |= {x["id"] for x in domain} | {x["question"] for x in domain}
    if any(x["id"] in seen or x["question"] in seen for x in records):
        raise ValueError("The supervised source intersects the fixed evaluation cohort")
    paths = (math_lock, *model_paths, extension.DATA, extension.LOCK, code_support, program_raw)
    return records, paths


def freeze():
    plan = external.freeze()
    if LOCK.exists():
        result = READ(LOCK)
        for file, digest in result["pins"].items():
            verify(Path(file), digest)
        return plan, result
    fit, paths = training(plan)
    suite = {d: [row["id"] for row in q[:REQUESTS[d]]] for d, q in plan["dataset"].items()}
    if any(r["cohort"] != "new" for r in plan["dataset"]["code"][:REQUESTS["code"]]):
        raise ValueError("The original program prefix must come entirely from the frozen newer set")
    files = (*paths, Path(__file__), external.LOCK, external.REPORT / "scores.json", Path(external.__file__))
    out = {"pins": {str(p): sha(p) for p in files}, "models": {r: plan["models"][r] for r in (FIXED, "code31", "math31")},
           "training": fit, "fit_unique_prefix_positions": sum(len(x["context"]) + x["width"] for x in fit),
           "groups": [list(x) for x in GROUPS], "probe_step": EPSILON, "ridge": .035,
           "protect_strength": 4.0, "required_new_margin": .0625, "coefficient_limit": .5,
           "primary_ids": suite, "parameter_count": plan["parameters"], "bootstrap": plan["bootstrap"],
           "construction": "Replay archived exact Math author states and three causally supported Math APPS forks. "
                           "Measure centered finite differences for eight whole-depth V/O teacher-delta blocks. Fit one "
                           "bounded ridge vector with genuine positive actions and preserve natural successful states. "
                           "No backprop. Reverse depth by two groups within V/O as control and equalize actual BF16 dose.",
           "scoring": "Start the original complete mixed decoder queues at unchanged batch/context and score only their "
                      "first locked 40 IDs each. Finish all selected tasks before composing strict natural MATH EOS and "
                      "executable APPS equal macro. Compare same prompts to static depth control, fixed original and strongest "
                      "complete source within each bootstrap. Advance only if all three paired 95% lower bounds exceed zero. "
                      "The selected external subcohort was previously scored for reference models; no output selects fit or doses."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, out)
    return plan, out


class Delta:
    def __init__(self, net, lock):
        self.modules = dict(net.named_modules())
        model = Path(lock["models"]["math31"]["path"])
        code = Path(lock["models"]["code31"]["path"])
        index = READ(model / "model.safetensors.index.json")["weight_map"]
        code_index = READ(code / "model.safetensors.index.json")["weight_map"]
        self.layers = []
        with safe_open(Path(lock["models"][FIXED]["path"]) / next(iter(lock["models"][FIXED]["shards"])), framework="pt") as fixed:
            for side, block in GROUPS:
                self.layers.append([])
                for layer in range(block * 8, (block + 1) * 8):
                    module = f"model.layers.{layer}.self_attn.{side}_proj"
                    name = module + ".weight"
                    weight = self.modules[module].weight
                    original = fixed.get_tensor(name)
                    with safe_open(code / code_index[name], framework="pt") as source:
                        if not source.get_tensor(name).view(torch.int16).equal(original.view(torch.int16)):
                            raise ValueError(f"The V/O anchor differs from its physical Code teacher: {name}")
                    anchor = original.to(GPU)
                    with safe_open(model / index[name], framework="pt") as teacher:
                        delta = teacher.get_tensor(name).to(device=GPU, dtype=torch.float32) - anchor.float()
                    self.layers[-1].append((weight, anchor, delta))

    def apply(self, coefficients, measure=False):
        stats = []
        for amount, items in zip(coefficients, self.layers, strict=True):
            energy, coordinates = 0., 0
            for target, anchor, delta in items:
                target.copy_((anchor.float() + float(amount) * delta).to(torch.bfloat16) if amount else anchor)
                if measure:
                    energy += float((target.float() - anchor.float()).square().sum(dtype=torch.float64))
                    coordinates += int((target.view(torch.int16) != anchor.view(torch.int16)).count_nonzero())
            stats.append({"energy": energy, "coordinates": coordinates})
        return stats


def score_actions(model, cases):
    observations = []
    for q in cases:
        ids = torch.tensor([q["context"] + q["completion"]], device=GPU)
        states = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        indices = torch.tensor([len(q["context"]) + row["at"] - 1 for row in q["labels"]], device=GPU)
        observations.extend(model.lm_head(states.index_select(0, indices)).float().cpu().unbind())
    return torch.stack(observations)


def comparisons(lock, logits, stop_ids):
    ordered = [(q["domain"], q["kind"], item) for q in lock["training"] for item in q["labels"]]
    rows = []
    for (domain, kind, item), logits_i in zip(ordered, logits, strict=True):
        if item["type"] == "fork":
            want, avoid = item["want"], item["avoid"]
        elif item["type"] == "stop":
            want = max(stop_ids, key=lambda t: logits_i[t])
            candidates = logits_i.clone()
            candidates[list(stop_ids)] = -torch.inf
            avoid = int(candidates.argmax())
        else:
            want, avoid = map(int, logits_i.topk(2).indices)
        rows.append({"domain": domain, "kind": kind, "type": item["type"], "want": int(want), "avoid": int(avoid)})
    return rows


def margins(logits, rows):
    return np.array([float(z[q["want"]] - z[q["avoid"]]) for z,q in zip(logits, rows, strict=True)])


def publish(model, plan, lock, role, coefficients, stats, before, after):
    out = WORK / role
    out.mkdir(exist_ok=False)
    source = Path(lock["models"][FIXED]["path"])
    for file in source.iterdir():
        if file.suffix in (".json", ".jinja", ".txt") and file.name not in ("fusion.json", "source.json"):
            shutil.copyfile(file, out / file.name)
    state = {k: v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    if sum(v.numel() for v in state.values()) != lock["parameter_count"]:
        raise ValueError("The proposed change must retain the exact physical parameters")
    file = out / "model.safetensors"
    save_file(state, file, metadata={"format": "pt"})
    del state
    spec = {"path": str(out), "shards": {file.name: sha(file)}}
    write_json(REPORT / f"{role}.json", {"protocol_sha256": sha(LOCK), "model": spec,
               "parameters": plan["parameters"], "coefficients": coefficients, "actual_bf16": stats,
               "margins_before": before.tolist(), "margins_after": after.tolist()})
    print("physical", role, spec, flush=True)


@torch.inference_mode()
def build(plan, lock):
    for r in lock["models"].values():
        for file, digest in r["shards"].items():
            verify(Path(r["path"]) / file, digest)
    model = load_model(Path(lock["models"][FIXED]["path"]), GPU)
    delta = Delta(model, lock)
    with olmo_layer_rope(model):
        base = score_actions(model, lock["training"])
        selected = comparisons(lock, base, plan["stops"])
        anchor = margins(base, selected)
        derivatives = []
        for j in range(len(GROUPS)):
            positive = np.eye(8)[j] * EPSILON
            delta.apply(positive)
            high = margins(score_actions(model, lock["training"]), selected)
            delta.apply(-positive)
            low = margins(score_actions(model, lock["training"]), selected)
            derivatives.append((high - low) / (2 * EPSILON))
            print("measured group", GROUPS[j], flush=True)
        jacobian = np.column_stack(derivatives)
        desired = np.zeros(len(selected))
        strength = np.empty(len(selected))
        for domain in ("math", "code"):
            gain = np.array([q["domain"] == domain and q["kind"] == "transfer" for q in selected])
            keep = np.array([q["domain"] == domain and q["kind"] == "protect" for q in selected])
            desired[gain] = np.maximum(0, lock["required_new_margin"] - anchor[gain])
            strength[gain], strength[keep] = 1 / gain.sum(), lock["protect_strength"] / keep.sum()
        j = jacobian * np.sqrt(strength[:, None])
        x = np.linalg.solve(j.T @ j + lock["ridge"] * np.eye(len(GROUPS)), jacobian.T @ (strength * desired))
        x = np.clip(x, -lock["coefficient_limit"], lock["coefficient_limit"])
        energetic = delta.apply(x, measure=True)
        target = sum(e["energy"] for e in energetic)
        if target <= 0:
            raise RuntimeError("The causal fit produced no representable change")
        after = margins(score_actions(model, lock["training"]), selected)
        write_json(REPORT / "fit.json", {"protocol_sha256": sha(LOCK), "actions": selected,
                   "symmetric_derivatives": jacobian.tolist(), "target": desired.tolist(), "weights": strength.tolist(),
                   "logical_replay_positions_per_arm": lock["fit_unique_prefix_positions"], "scoring_arms": 19,
                   "actual_bf16_energy": target})
        publish(model, plan, lock, ROLES[0], x.tolist(), energetic, anchor, after)
        rotated = np.roll(x.reshape(2, 4), 2, axis=1).ravel()
        lo, hi = 0., 4.
        nearest = None
        for _ in range(12):
            scale = (lo + hi) / 2
            metrics = delta.apply(scale * rotated, measure=True)
            energy = sum(e["energy"] for e in metrics)
            error = abs(energy / target - 1)
            if nearest is None or error < nearest[0]:
                nearest = (error, scale)
            if energy < target:
                lo = scale
            else:
                hi = scale
        if nearest[0] > .01:
            raise ValueError(f"The predeclared BF16 matched control is infeasible: {nearest[0]:.3%}")
        comparison = nearest[1] * rotated
        metrics = delta.apply(comparison, measure=True)
        after = margins(score_actions(model, lock["training"]), selected)
        publish(model, plan, lock, ROLES[1], comparison.tolist(), metrics, anchor, after)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "build"))
    args = cli.parse_args()
    plan, lock = freeze()
    print("static attention transport lock", sha(LOCK), lock["fit_unique_prefix_positions"], flush=True)
    if args.stage == "build":
        with LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(GPU)
            build(plan, lock)
