"""Test coherent SwiGLU neuron transfer using distinct archived passing code histories."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_grouped_donor_output_fisher as helpers
from scripts import audit_olmo31_rational_branch_scout as math_source
from scripts import eval_olmo31_fusion_branch_transport as code_hold
from scripts import eval_olmo31_fusion_branch_transport_extension as code_fit
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ROOT = helpers.physical.PARENT / "coherent_donor_channels"
LOCK, OUT = ROOT / "protocol.json", ROOT / "results.json"
LAYERS, COUNT = (22, 23, 30, 31), 64
ARMS = {"00": (False, False), "10": (True, False), "01": (False, True), "11": (True, True)}
SPLITS = ("math_fit_gsm", "math_fit_algebra", "math_hold_gsm", "math_hold_number", "code_fit", "code_hold")
read, seal = helpers.READ, helpers.seal


def authored_math(tok):
    ref = math_source.checked()
    traces = math_source.baselines(ref)["math31"]
    author = {}
    for c in ref["cases"]:
        q = traces[c["id"]]
        if not q["strict"]:
            continue
        raw = {"id": c["id"], "input": c["input_ids"] + q["tokens"], "prompt_tokens": len(c["input_ids"])}
        found = helpers.speech(raw, tok, c["subject"])
        if found:
            author.setdefault(c["subject"], []).append(found)
    gsm = read(helpers.TRAIN)["captures"]["math"]
    fit = [p for q in gsm["fit"] if q["id"].startswith("gsm8k-public-train-") and (p := helpers.speech(q, tok, "gsm"))]
    hold = [p for q in gsm["check"] if q["id"].startswith("gsm8k-public-train-") and (p := helpers.speech(q, tok, "gsm"))]
    return {"math_fit_gsm": helpers.choose(fit, 6, "tuple-fit-gsm"),
            "math_fit_algebra": helpers.choose(author["algebra"], 6, "tuple-fit-algebra"),
            "math_hold_gsm": helpers.choose(hold, 3, "tuple-hold-gsm"),
            "math_hold_number": helpers.choose(author["number_theory"], 6, "tuple-hold-number")}


def pair_histories(items, a, b):
    c = []
    for item, prompt, _ in items:
        uid = item["id"]
        x, y = a[uid], b[uid]
        if x["verdict"] != "pass" or y["verdict"] != "pass" or x["tokens"] == y["tokens"]:
            continue
        paths = [r["tokens"] for r in (x, y)]
        j = next((i for i, (v, w) in enumerate(zip(*paths)) if v != w), min(map(len, paths)))
        if min(len(s) - j for s in paths) < 4:
            continue
        for src, s in zip(("code31", "fixed_masked"), paths, strict=True):
            points = np.linspace(j, min(len(s) - 1, j + 240), 4, dtype=int).tolist()
            c.append({"id": f"{uid}/{src}", "source_case_id": uid, "path_source": src, "family": "code",
                      "common_prefix_output_tokens": j, "tests_sha256": item["tests_sha256"],
                      "input": prompt + s[:points[-1]], "positions": [len(prompt) + k - 1 for k in points],
                      "targets": [s[k] for k in points]})
    return c


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    m = helpers.physical.checkpoint_sources()
    a, donor, code = (m[k] for k in ("fixed_masked", "math31", "code31"))
    tokpath = Path(a["path"]) / "tokenizer.json"
    tok = math_source.Tokenizer.from_file(str(tokpath))
    p, q = read(code_fit.LOCK), code_hold.checked()
    cf = {r: {x["id"]: x for x in code_fit.results(p, r)["rows"]} for r in ("code", "fusion")}
    ch = {}
    for role in ("code", "fusion"):
        arch = read(code_hold.log_path("fit", role))
        verify(code_hold.LOCK, arch["protocol_sha256"])
        if arch["shards"] != q["models"][role]["shards"]:
            raise ValueError("The original code holdout anchor or teacher changed")
        ch[role] = {x["id"]: x for x in arch["rows"]}
    cases = authored_math(tok) | {"code_fit": pair_histories(code_fit.entries(p, tok), cf["code"], cf["fusion"]),
                                  "code_hold": pair_histories(code_hold.items(q, "fit", tok), ch["code"], ch["fusion"])}
    if list(map(len, [cases[k] for k in SPLITS])) != [6, 6, 3, 6, 14, 14]:
        raise ValueError(f"Genuinely distinct frozen path inventory changed: {[(k,len(v)) for k,v in cases.items()]}")
    if set(q["source_case_id"] for q in cases["code_fit"]) & set(q["source_case_id"] for q in cases["code_hold"]):
        raise ValueError("Code holdout repeats a fit task")
    if any(tok.decode(r["input"], skip_special_tokens=False) == "" for v in cases.values() for r in v):
        raise ValueError("Empty archive input")
    reserved = Path("reports/delta_geometry/olmo31_body_window_causal_gate/plan.json")
    sources = (Path(__file__), Path(helpers.__file__), helpers.TRAIN, math_source.LOCK, math_source.OUT,
               math_source.WORK / "math31.json", code_fit.LOCK, code_fit.DATA, code_hold.LOCK, code_hold.split_lock("fit"),
               Path(code_hold.split_plan("fit")["source"]), reserved, tokpath, *(Path(x["receipt"]) for x in (a, donor, code)),
               *(code_fit.log_path(r) for r in ("code", "fusion")), *(code_hold.log_path("fit", r) for r in ("code", "fusion")))
    spec = {"sources": {str(f): sha(f) for f in sources}, "anchor": a, "math_donor": donor, "code_reference": code,
            "layers_zero_based": LAYERS, "neurons_per_layer": COUNT, "cases": cases, "arms": ARMS,
            "sealed_free_candidates": read(reserved)["blind"], "parameter_count": helpers.physical.PARAMETERS,
            "selection": "For each selected layer on the anchor's actual incoming SwiGLU inputs, estimate each aligned "
                         "neuron's joint term (d_M-d_F)(z_M-z_F), where z=SiLU(xg)*xu. Select the top 64 neurons whose joint "
                         "term AND total function change both align with M(x)-F(x) in GSM and algebra. Rank by the smaller task "
                         "alignment divided by worst per-verified-code-path salience plus a fixed 1e-8 floor. Code states "
                         "come from both archive trajectories only when both programs really passed and have at least four "
                         "tokens beyond where their outputs first differ. Different older author code extension and original "
                         "fit pools are separated for selection and check. Four arms copy the selected actual Math BF16 "
                         "gate/up, down, both, or neither. Control physicality by using the exact same effects on the same "
                         "channel rows/columns. No holdout values influence selected channels; no new teacher samples or gradients.",
            "gate": {"math_hold_gain_min_nat_per_token_in_both_families": .002,
                     "math_joint_over_best_partial_min_nat_per_token_in_both_families": .001,
                     "code_held_KL_max_nat_per_position": .002, "code_worst_sequence_delta_min": -.025}}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, spec)
    print("coherent path freeze", sha(LOCK), {k: len(v) for k, v in cases.items()}, flush=True)
    return spec


def keys(layer):
    return [f"model.layers.{layer}.mlp.{name}_proj.weight" for name in ("gate", "up", "down")]


def capture(model, cases, device):
    saved = {l: [] for l in LAYERS}
    position = None
    hooks = []
    for l in LAYERS:
        def grab(_module, args, layer=l):
            saved[layer].append(args[0][0, position].detach().cpu())
        hooks.append(model.model.layers[l].mlp.gate_proj.register_forward_pre_hook(grab))
    try:
        for c in cases:
            position = torch.tensor(c["positions"], device=device)
            model.model(torch.tensor([c["input"]], device=device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return saved


def function(weights, x):
    g, u, d = (w.float() for w in weights)
    z = F.silu(F.linear(x, g)) * F.linear(x, u)
    return z, d, F.linear(z, d)


def rank_neurons(left, right, inputs, cases, device):
    length = [len(x) for x in inputs]
    x = torch.cat(inputs).float().to(device)
    a, da, ya = function(left, x)
    b, db, yb = function(right, x)
    desired = yb - ya
    zd, dd = b - a, db - da
    scale = desired.square().sum(1, keepdim=True).clamp_min(1e-14)
    direct = (b * (desired @ db) - a * (desired @ da)) / scale
    interaction = zd * (desired @ dd) / scale
    distance = (zd.square() * da.square().sum(0) + b.square() * dd.square().sum(0)
                + 2 * zd * b * (dd * da).sum(0)).clamp_min(0)
    risk = distance / ya.square().sum(1, keepdim=True).clamp_min(1e-14)
    groups = {g: [i for i, c in enumerate(cases) if c["family"] == g] for g in ("gsm", "algebra", "code")}
    d, n, z = ([q.mean(0) for q in t.split(length)] for t in (direct, interaction, risk))
    a = torch.stack([torch.stack([d[i] for i in groups[g]]).mean(0) for g in ("gsm", "algebra")])
    b = torch.stack([torch.stack([n[i] for i in groups[g]]).mean(0) for g in ("gsm", "algebra")])
    worst = torch.stack([z[i] for i in groups["code"]]).amax(0)
    good = (a.amin(0) > 0) & (b.amin(0) > 0)
    score = (b.amin(0) / (worst + 1e-8)).masked_fill(~good, -torch.inf)
    if int(good.sum()) < COUNT:
        raise ValueError(f"Fewer than {COUNT} genuinely complementary channel tuples: {int(good.sum())}")
    indices = score.argsort(descending=True, stable=True)[:COUNT].sort().values
    print("eligible nonlinear tuples", int(good.sum()), flush=True)
    return indices, {"eligible": int(good.sum()), "primary_min_alignment_median": float(b.amin(0)[indices].median()),
                     "max_code_relative_bound_median": float(worst[indices].median())}


def candidate(scope, donor, left, select):
    write_gu, write_d = scope
    edits = {}
    for l, inds in select.items():
        for j, k in enumerate(keys(l)):
            value = left[k].clone()
            if j < 2 and write_gu:
                value[inds] = donor[k][inds]
            if j == 2 and write_d:
                value[:, inds] = donor[k][:, inds]
            edits[k] = value
    return edits


def gate(p, anchors, outputs):
    score, points, opt = {}, {}, p["gate"]
    q, z, _ = anchors
    for role, (m, b, _) in outputs.items():
        j = 0
        values = {}
        for split in SPLITS:
            spans = p["cases"][split]
            x = m[j:j + len(spans)] - q[j:j + len(spans)]
            values[split] = {"mean": float(x.mean()), "worst": float(x.min()),
                             "by_case": dict(zip([r["id"] for r in spans], x.tolist(), strict=True))}
            j += len(spans)
        n = 4 * len(p["cases"]["code_fit"])
        d = (np.exp(z) * (z - b)).sum(axis=1)
        values["held_code_KL"] = float(d[n:].mean())
        score[role] = values
    for family in ("math_hold_gsm", "math_hold_number"):
        arm = {r: score[r][family]["mean"] for r in ("10", "01", "11")}
        points[family] = {"nonlinear_interaction": arm["11"] - arm["10"] - arm["01"],
                          "joint_over_either_factor": arm["11"] - max(arm["10"], arm["01"])}
    keep = (score["11"]["held_code_KL"] <= opt["code_held_KL_max_nat_per_position"]
            and score["11"]["code_hold"]["worst"] >= opt["code_worst_sequence_delta_min"])
    math = all(score["11"][k]["mean"] >= opt["math_hold_gain_min_nat_per_token_in_both_families"]
               and o["joint_over_either_factor"] >= opt["math_joint_over_best_partial_min_nat_per_token_in_both_families"]
               for k, o in points.items())
    return score, points, math and keep


@torch.inference_mode()
def run(index):
    p = freeze()
    device = f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(index)
        if torch.cuda.mem_get_info(index)[0] < 23 * 1024**3:
            raise ValueError("Uniform full-size BF16 native slot capacity is unavailable")
        for role in ("anchor", "math_donor"):
            for name, digest in p[role]["shards"].items():
                verify(Path(p[role]["path"]) / name, digest)
        model = load_checkpoint(Path(p["anchor"]["path"]), device)
        if sum(v.numel() for v in model.parameters()) != p["parameter_count"] or model.dtype != torch.bfloat16:
            raise ValueError("Incorrect full BF16 checkpoint")
        reader = Weights(p["math_donor"]["path"])
        names = [k for l in LAYERS for k in keys(l)]
        left = {k: helpers.parameters(model, k).detach().clone() for k in names}
        right = {k: reader.tensor(k, device) for k in names}
        all_cases = [x for s in SPLITS for x in p["cases"][s]]
        cal = [x for s in ("math_fit_gsm", "math_fit_algebra", "code_fit") for x in p["cases"][s]]
        with olmo_layer_rope(model):
            values = capture(model, cal, device)
            select, diag = {}, {}
            for l in LAYERS:
                local = keys(l)
                ids, stats = rank_neurons([left[k] for k in local], [right[k] for k in local], values[l], cal, device)
                select[l], diag[str(l + 1)] = ids, stats | {"channels": ids.cpu().tolist()}
            sel = {"protocol_sha256": sha(LOCK), "layers_one_based": diag}
            seal(ROOT / "selection.json", sel)
            print("selected in training only", sha(ROOT / "selection.json"), flush=True)
            baseline = helpers.evaluate(model, all_cases, device)
            out, dose = {}, {}
            prior = {}
            for name in ("10", "01", "11"):
                mats = candidate(ARMS[name], right, left, select)
                if name == "11":
                    for l in LAYERS:
                        for j, k in enumerate(keys(l)):
                            single = "10" if j < 2 else "01"
                            if not torch.equal(mats[k].view(torch.uint8), prior[single][k].view(torch.uint8)):
                                raise ValueError("Actual BF16 factorial union failed")
                else:
                    prior[name] = mats
                helpers.set_weights(model, mats)
                out[name] = helpers.evaluate(model, all_cases, device, baseline[2])
                dose[name] = {k: helpers.distance(left, {k: v}) for k, v in mats.items()}
                print("coherent actual BF16 arm", name, sum(dose[name].values()), flush=True)
            helpers.set_weights(model, left)
    scores, interactions, passed = gate(p, baseline, out)
    info = {"protocol_sha256": sha(LOCK), "selection_sha256": sha(ROOT / "selection.json"),
            "explicit_actual_BF16_factorial_union_verified": True, "actual_BF16_per_tensor_dose": dose,
            "held_trajectories": scores, "held_math_interactions": interactions, "passed": passed,
            "fixed_path_forward_calls": len(cal) + len(all_cases) * 4,
            "input_positions_replayed": sum(len(x["input"]) for x in cal) + sum(len(x["input"]) for x in all_cases) * 4}
    seal(OUT, info)
    print("coherent channel math/code gate", passed, sha(OUT), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("freeze", "run"))
    arg.add_argument("--gpu", type=int, default=5)
    cli = arg.parse_args()
    freeze() if cli.stage == "freeze" else run(cli.gpu)
