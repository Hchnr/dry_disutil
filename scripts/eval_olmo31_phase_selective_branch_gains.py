"""Fold teacher FFN response into fixed, quantization-matched RMS gains."""

import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_native_history_excision as history
from scripts import audit_olmo31_rational_branch_scout as math
from scripts import eval_olmo31_fusion_branch_transport as code
from scripts import eval_olmo31_fusion_branch_transport_extension as expansion
from scripts import eval_olmo31_late_delta_spectrum as native
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ROOT = math.independent.PARENT / "phase_selective_branch_gains"
LOCK = ROOT / "protocol.json"
PRIOR = native.LOCK
LAYERS = (7, 11, 15, 19, 23, 27, 30, 31)
GEN_POSITIONS = (list(range(48, 113, 8)), list(range(384, 449, 8)))
WIDTH, MAX_RELATIVE_GAIN = 96, 1 / 32
ROLES = ("fixed", "phase_directed", "mirror")
read, seal = history.READ, history.seal


def take(rows, n, key):
    return sorted(rows, key=lambda q: sha256(f"phase-selective-norm-v1/{key}/{q['id']}".encode()).digest())[:n]


def as_sample(example, tokens, offsets):
    final = max(offsets)
    return {"id": example["id"], "input": example["ids"] + tokens[:final + 1],
            "positions": [len(example["ids"]) + j for j in offsets]}


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    hp = history.archive.freeze()
    refs = math.independent.checkpoint_sources()
    fixed, mq = refs["fixed_masked"], refs["math31"]
    tok_file = Path(fixed["path"]) / "tokenizer.json"
    token = Tokenizer.from_file(str(tok_file))
    old_paths = {row["id"]: row for row in history.archive.records(hp, "fusion", "fit")}
    math_samples = []
    for row in hp["splits"]["fit"]:
        q = old_paths[row["id"]]
        tokens = q["tokens"]
        if q["finish"] != "length" or len(tokens) <= GEN_POSITIONS[1][-1]:
            continue
        valid_old = history.grade(row, token, tokens, q["finish"], "math")
        if not valid_old["original_numeric_correct"]:
            continue
        math_samples.append(as_sample({"id": row["id"], "ids": row["input"]}, tokens, GEN_POSITIONS[0] + GEN_POSITIONS[1]))
    math_samples = take(math_samples, 8, "paired-math")
    if len(math_samples) < 6:
        raise ValueError(f"Fitted author archive has only {len(math_samples)} genuine matched phase paths")
    cp = code.checked()
    raw = code.log_path("fit", "fusion")
    old_code = read(raw)
    verify(code.LOCK, old_code["protocol_sha256"])
    if old_code["shards"] != fixed["shards"] or hp["models"]["fusion"]["shards"] != fixed["shards"]:
        raise ValueError("Natural fit histories do not come from the frozen anchor")
    code_gen = {q["id"]: q for q in old_code["rows"]}
    program_samples = []
    for row, ids, _ in code.items(cp, "fit", token):
        q = code_gen[row["id"]]
        y = q["tokens"]
        if q["verdict"] == "pass" and len(y) >= 16:
            js = np.linspace(8, min(len(y) - 1, 223), 9, dtype=int).tolist()
            program_samples.append(as_sample({"id": row["id"], "ids": ids}, y, js))
    program_samples = take(program_samples, 8, "source-code-path")
    if len(program_samples) != 8:
        raise ValueError("Too few actual executable protection paths")
    already = {r["row"]["id"] for cases in read(PRIOR)["cases"].values() for r in cases}
    reserve_path = native.REFERENCE
    reserve = read(reserve_path)["blind"]
    evalmath = [{"row": q["row"], "ids": q["ids"], "cap": 1024, "family": "gsm"}
                for q in reserve if q["row"]["task"] == "gsm_diag"]
    for topic in ("algebra", "number_theory"):
        rows = [q for q in math.checked()["cases"] if q["subject"] == topic and q["id"] not in already]
        evalmath.extend({"row": q, "ids": q["input_ids"], "cap": 1024, "family": topic}
                        for q in take(rows, 4, f"check-{topic}"))
    xp = read(expansion.LOCK)
    extra = [{"id": q["id"], "row": q, "ids": ids, "cap": cap, "family": "code"}
             for q, ids, cap in expansion.entries(xp, token)]
    programs = take(extra, 16, "independent-apps")
    if len(evalmath) != 28 or len(programs) != 16:
        raise ValueError("Prelocked validation cohort size changed")
    author_ids = lambda s: ("gsm", int(s.rsplit("-", 1)[-1])) if s.startswith("gsm8k-") else s
    if {author_ids(q["id"]) for q in math_samples + program_samples} & {
        author_ids(q["row"]["id"]) for q in evalmath + programs
    }:
        raise ValueError("Task overlap between independent fit and evaluation author IDs")
    code_file = Path(code.split_plan("fit")["source"])
    sources = (Path(__file__), Path(native.__file__), Path(history.__file__), Path(math.__file__), Path(code.__file__),
               Path(expansion.__file__), history.archive.LOCK, history.archive.run_path("fusion", "fit"), math.LOCK,
               code.LOCK, code.split_lock("fit"), code_file, raw, expansion.LOCK, expansion.DATA, PRIOR, reserve_path,
               tok_file, Path(fixed["receipt"]), Path(mq["receipt"]), *math.AUTHOR_FILES)
    p = {"sources": {str(path): sha(path) for path in sources}, "anchor": fixed, "math_donor": mq,
         "math_fit": math_samples, "code_guard": program_samples, "cases": {"math": evalmath, "code": programs},
         "sites_one_based": [l + 1 for l in LAYERS], "channels_per_site": WIDTH, "batch": 8, "stops": hp["stops"],
         "parameter_count": math.independent.PARAMETERS, "relative_amplitude_cap": MAX_RELATIVE_GAIN,
         "construction": "Only pre-existing correct-value-but-length author GSM training trajectories under fixed fusion. "
                         "In the same trajectory pair 9 early positions (48–112) and 9 late positions (384–448). "
                         "Text/answer emitted and tokens are not used by the deployed model to select any branch. On each real "
                         "incoming fixed hidden state, compute Math and fixed SwiGLU and their native post-FFN RMS functions. "
                         "Per coordinate fit the projected Math-function difference to the fixed normalized output, with no "
                         "logits/gradients. Require the two author-fit halves agree on an early sign and both have a greater "
                         "absolute early slope than the associated late magnitude. Take minimum surplus, cap at one thirty-" 
                         "second of the amplifier, and divide by stabilized max passing-code normalized output RMS for rank. "
                         "Use up to 96 whole BF16 gain coordinates per site only if the directed arm and its mirror have "
                         "exactly the same magnitude of parameter writeback on the same coordinates. At least 32 at every site. "
                         "The dose is symmetric even near exponent boundaries. No downstream outputs enter construction.",
         "gate": "Directed has >=2 net more strict naturally completed mathematics than both fixed and mirror on the "
                 "disjoint 28-math verification cohort and loses no actual program that fixed passes. No formal test used."}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, p)
    print("phase branch lock", sha(LOCK), len(math_samples), len(program_samples), len(evalmath), len(programs), flush=True)
    return read(LOCK)


def gather(model, rows, device):
    inputs = {l: [] for l in LAYERS}
    outputs = {l: [] for l in LAYERS}
    handles, i = [], None
    for l in LAYERS:
        layer = model.model.layers[l]
        def keep_input(_, x, l=l):
            inputs[l].append(x[0][0, i].detach().cpu())
        def keep_output(_, x, l=l):
            outputs[l].append(x[0][0, i].detach().cpu())
        handles.append(layer.mlp.gate_proj.register_forward_pre_hook(keep_input))
        handles.append(layer.post_feedforward_layernorm.register_forward_pre_hook(keep_output))
    try:
        with olmo_layer_rope(model):
            for c in rows:
                i = torch.tensor(c["positions"], device=device)
                model.model(torch.tensor([c["input"]], device=device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return inputs, outputs


def rms(raw, eps):
    f = raw.float()
    return f * (f.square().mean(-1, keepdim=True) + eps).rsqrt()


def symmetric(anchor, wanted):
    raw = anchor.view(torch.int16)
    baseline = anchor.float()
    displacement = torch.zeros_like(baseline)
    for k in range(1, 9):
        up = (raw + k).view(torch.bfloat16).float() - baseline
        down = baseline - (raw - k).view(torch.bfloat16).float()
        good = (baseline >= .001) & (up == down) & (up > 0) & (up <= wanted)
        displacement[good] = up[good]
    return displacement


def effect(q, r):
    return (q * r).mean((0, 1)) / q.square().mean((0, 1)).clamp_min(.05)


def plan_weights(model, donor, saved, p, device):
    x, y = saved
    n = len(p["math_fit"])
    width = len(GEN_POSITIONS[0])
    pts, patch_tensors, diagnostics = {}, {}, {}
    for l in LAYERS:
        prefix = f"model.layers.{l}"
        layer = model.model.layers[l]
        anchor = layer.post_feedforward_layernorm.weight
        eps = layer.post_feedforward_layernorm.variance_epsilon
        inputs = torch.stack(x[l][:n]).to(device)
        raw = torch.stack(y[l][:n]).to(device)
        z = rms(raw, eps)
        a, b, c = [donor.tensor(f"{prefix}.mlp.{name}_proj.weight", device) for name in ("gate", "up", "down")]
        guide = donor.tensor(f"{prefix}.post_feedforward_layernorm.weight", device)
        target = F.linear(F.silu(F.linear(inputs, a)) * F.linear(inputs, b), c)
        delta = (rms(target, eps) * guide.float()).bfloat16().float() - (z * anchor.float()).bfloat16().float()
        half = n // 2
        groups = list(zip(z.split((half, n - half)), delta.split((half, n - half)), strict=True))
        early1, early2 = [effect(q[:, :width], r[:, :width]) for q, r in groups]
        late1, late2 = [effect(q[:, width:], r[:, width:]) for q, r in groups]
        surplus = torch.minimum(early1.abs() - late1.abs(), early2.abs() - late2.abs()).clamp_min(0)
        keep = (early1 * early2) > 0
        wanted = torch.minimum(anchor.float().abs() * MAX_RELATIVE_GAIN, surplus) * keep
        magnitude = symmetric(anchor, wanted)
        protect = torch.stack([rms(v.to(device), eps).square().mean(0) for v in y[l][n:]]).amax(0)
        eligible = int((magnitude > 0).sum())
        if eligible < 32:
            raise ValueError(f"Not enough sign-stable physically representable coordinates in layer {l + 1}: {eligible}")
        eligible_indices = ((magnitude / (.25 + protect.sqrt())).masked_fill(magnitude == 0, -torch.inf)
                            .argsort(descending=True, stable=True)[:min(eligible, WIDTH)])
        direction = torch.zeros_like(magnitude)
        direction[eligible_indices] = magnitude[eligible_indices] * early1[eligible_indices].sign()
        plus, minus = [(anchor.float() + sign * direction).bfloat16() for sign in (1, -1)]
        if not (torch.equal(plus.float() - anchor.float(), direction) and torch.equal(anchor.float() - minus.float(), direction)):
            raise ValueError(f"Actual BF16 dose asymmetry in layer {l + 1}")
        name = f"{prefix}.post_feedforward_layernorm.weight"
        pts[l] = (anchor.cpu().clone(), plus.cpu(), minus.cpu())
        patch_tensors.update({f"phase_directed.{name}": plus.cpu(), f"mirror.{name}": minus.cpu()})
        diagnostics[str(l + 1)] = {"eligible": eligible, "written": len(eligible_indices),
                                    "dose_squared_each_arm": float(direction.square().sum(dtype=torch.float64)),
                                    "raw_teacher_gain_changed_coordinates": int((anchor != guide).sum()),
                                    "median_abs_early_projection": float(((early1+early2)/2)[eligible_indices].abs().median()),
                                    "median_abs_late_projection": float(((late1+late2)/2)[eligible_indices].abs().median()),
                                    "maximum_actual_relative_gain": float((direction.abs() / anchor.float().abs().clamp_min(1e-14)).max()),
                                    "indices": eligible_indices.cpu().tolist()}
        print("phase gain layer", l + 1, eligible, len(eligible_indices), flush=True)
    physical = ROOT / "gains.safetensors"
    if not physical.exists():
        save_file(patch_tensors, physical)
    seal(ROOT / "construction.json", {"protocol_sha256": sha(LOCK), "actual_gain_file_sha256": sha(physical),
                                       "layers": diagnostics, "fixed_forward_calls": n + len(p["code_guard"]),
                                       "fit_input_tokens": sum(len(c["input"]) for c in p["math_fit"] + p["code_guard"]),
                                       "actual_bidirectional_BF16_displacement_exact": True})
    return pts


def summarize(results, p):
    raw = {d: np.array([[results[r][d][i][k] for i in sorted(results["fixed"][d])] for r in ROLES])
           for d, k in (("math", "strict"), ("code", "executable"))}
    scores, draws = bootstrap(raw, 10_000, 20261219)
    wins = {}
    for d, a in raw.items():
        for j in (0, 2):
            diff = a[1].astype(int) - a[j].astype(int)
            wins[f"{d}:{ROLES[j]}"] = {"gain": int((diff == 1).sum()), "loss": int((diff == -1).sum()),
                                        "pp": float(scores[d][1] - scores[d][j]),
                                        "ci95_pp": np.quantile(draws[d][1] - draws[d][j], [.025, .975]).tolist()}
    counts = {d: dict(zip(ROLES, a.sum(1).astype(int).tolist(), strict=True)) for d, a in raw.items()}
    math_count = counts["math"]
    gate = (math_count["phase_directed"] >= max(math_count["fixed"], math_count["mirror"]) + 2
            and wins["code:fixed"]["loss"] == 0)
    seal(ROOT / "summary.json", {"protocol_sha256": sha(LOCK), "counts": counts, "paired": wins, "passed": gate,
                                 "raw_sha256": {f"{r}:{d}": sha(ROOT / f"verification_{r}_{d}.json") for r in ROLES for d in raw},
                                 "generated_tokens": {r: sum(len(q["tokens"]) for v in results[r].values() for q in v.values()) for r in ROLES},
                                 "prompts_tokens_per_arm": sum(len(c["ids"]) for v in p["cases"].values() for c in v)})
    print("phase gain real completion and code", counts, "passed", gate, flush=True)


@torch.inference_mode()
def run(index):
    p = freeze()
    device = f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(index)
        if torch.cuda.mem_get_info(index)[0] < 26 * 1024**3:
            raise ValueError("Insufficient capacity for native BF16")
        for role in ("anchor", "math_donor"):
            for name, digest in p[role]["shards"].items():
                verify(Path(p[role]["path"]) / name, digest)
        ap = Path(p["anchor"]["path"])
        model = load_checkpoint(ap, device)
        if sum(w.numel() for w in model.parameters()) != p["parameter_count"] or model.dtype != torch.bfloat16:
            raise ValueError("Wrong native BF16 parameter count or type")
        token = Tokenizer.from_file(str(ap / "tokenizer.json"))
        saved = gather(model, p["math_fit"] + p["code_guard"], device)
        edits = plan_weights(model, Weights(p["math_donor"]["path"]), saved, p, device)
        results = {}
        with patch.multiple(native, ROOT=ROOT, LOCK=LOCK):
            for j, role in enumerate(ROLES):
                for l, tensors in edits.items():
                    target = model.model.layers[l].post_feedforward_layernorm.weight
                    target.copy_(tensors[j])
                    if not torch.equal(target.view(torch.int16).cpu(), tensors[j].view(torch.int16)):
                        raise ValueError("Actual equal-dose native parameter writeback failed")
                results[role] = native.decode(p, model, token, role, p["cases"], "verification")
        summarize(results, p)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("freeze", "run"))
    arg.add_argument("--gpu", type=int, default=5)
    cli = arg.parse_args()
    freeze() if cli.stage == "freeze" else run(cli.gpu)
