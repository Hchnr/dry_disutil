"""Measure full-network suffix response to two exact disjoint donor depth intervals."""

import argparse
import fcntl
import gc
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F

from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_short_completion_action as math_archive
from scripts import eval_olmo31_answer_boundary as boundaries
from scripts import eval_olmo31_fusion_branch_transport_extension as code_archive
from scripts import eval_olmo31_fusion_independent_domains as models
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

ROOT = math_archive.prior.ROOT / "donor_depth_suffix_interaction"
LOCK, PHYSICAL, OUT = (ROOT / f for f in ("protocol.json", "tensor_audit.json", "results.json"))
PARENT = models.PARENT.parent / "boundary_rounding" / "uniform_donor.json"
DEPTHS = {"00": (), "10": tuple(range(16, 24)), "01": tuple(range(24, 32)), "11": tuple(range(16, 32))}
KEEP_HISTORY = 128
CODE_WINDOW = 16
READ = math_archive.READ


def seal(path, obj):
    if path.exists() and READ(path) != obj:
        raise ValueError(f"This receipt has already been frozen: {path}")
    if not path.exists():
        write_json(path, obj)


def make_cases(tokenizer):
    source = READ(math_archive.LOCK)
    raw = READ(boundaries.run_path("fusion", "fit"))
    verify(boundaries.LOCK, raw["protocol_sha256"])
    old_prompts = {q["id"]: q for q in READ(boundaries.LOCK)["splits"]["fit"]}
    old_traces = {q["id"]: q for q in raw["rows"]}
    math = []
    for item in source["targets"]:
        name = item["id"]
        prompt, history = old_prompts[name]["input"], item["prefix_ids"]
        good = tokenizer.encode(f"\n\nAnswer: {item['gold']}", add_special_tokens=False).ids
        reviewed = old_traces[name]["tokens"][len(history):len(history) + len(good)]
        if len(reviewed) != len(good) or len(history) <= KEEP_HISTORY or reviewed == good:
            raise ValueError(f"Invalid conditional equal-length review contrast: {name}")
        math.append({"id": name, "group": item["group"], "prompt": prompt, "history": history, "gold": item["gold"],
                     "target": good, "review": reviewed, "include_observed_stop_set_probability": True})
    c = READ(code_archive.LOCK)
    raw_code = {role: {r["id"]: r for r in code_archive.results(c, role)["rows"]} for role in code_archive.ROLES}
    choices = []
    for row, inp, _ in code_archive.entries(c, tokenizer):
        cr, fusion = (raw_code[role][row["id"]] for role in ("code", "fusion"))
        if cr["verdict"] != "pass" or len(cr["tokens"]) < CODE_WINDOW + 2:
            continue
        if fusion["verdict"] == "pass":
            n = (len(cr["tokens"]) - CODE_WINDOW) // 2
            group = "both_pass"
        else:
            n = next((i for i, (a, b) in enumerate(zip(cr["tokens"], fusion["tokens"])) if a != b), 0)
            group = "code_only_pass"
        if n + CODE_WINDOW > len(cr["tokens"]):
            continue
        choices.append({"id": row["id"], "group": group, "prompt": inp, "history": cr["tokens"][:n],
                        "target": cr["tokens"][n:n + CODE_WINDOW], "tests_sha256": row["tests_sha256"]})
    exclusive = sorted((q for q in choices if q["group"] == "code_only_pass"), key=lambda q: q["id"])
    paired = sorted((q for q in choices if q["group"] == "both_pass"), key=lambda q: sha256(q["id"].encode()).hexdigest())
    return math, exclusive + paired[:8 - len(exclusive)]


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for f, digest in p["sources"].items():
            verify(Path(f), digest)
        return p
    root = READ(PARENT)
    source = models.checkpoint_sources()
    code = source["code31"]
    other = {"path": root["path"], "receipt": str(PARENT), "shards": {"model.safetensors": root["weights_sha256"]}}
    tok = math_archive.prior.tokenizer(Path(code["path"]) / "tokenizer.json")
    math, cases = make_cases(tok)
    if len(math) != 13 or len(cases) != 8 or root["parameters"] != models.PARAMETERS:
        raise ValueError("Wrong frozen endpoint or scope")
    numerator = Counter(q["group"] for q in math + cases)
    if numerator["cap_correct_body"] != 5 or not numerator["code_only_pass"]:
        raise ValueError("No genuine frozen complement to audit")
    # Only already-frozen independent definitions are reserved for any later
    # free-generation gate. Never read their model outputs in this diagnostic.
    reserved = Path("reports/delta_geometry/olmo31_body_window_causal_gate/plan.json")
    reference = READ(reserved)["blind"]
    files = (Path(__file__), PARENT, Path(code["receipt"]), math_archive.LOCK, boundaries.LOCK,
             boundaries.run_path("fusion", "fit"), code_archive.LOCK, code_archive.DATA, reserved,
             *(code_archive.log_path(role) for role in code_archive.ROLES),
             Path("src/drydistill/olmo_rope.py"), Path("scripts/compression_nll.py"))
    p = {"sources": {str(f): sha(f) for f in files}, "code": code, "full_donor": other,
         "same_shape_parameter_count": models.PARAMETERS, "depth_arms_zero_based": DEPTHS,
         "math": math, "safe_code": cases, "reserved_free_probe_cases": reference,
         "stops": [100257, 100265], "old_history_visibility": KEEP_HISTORY,
         "primary_metric": "Mean next-token log probability of canonical correct answer, plus actual stop-set probability "
                           "as the last averaged token, minus mean log probability of equally many archived review tokens. "
                           "Same exact prefixes, positions, absolute RoPE and original prompts. Full history vs masking older "
                           "generated keys while leaving the last 128 generated keys and prompt intact. Full-network fixed BF16 "
                           "physical tensor interventions 00,10,01,11. Interaction = margin11−margin10−margin01+margin00. "
                           "This is a likelihood proxy only. No generation or checkpoint/parameter tuning in this stage.",
         "stage_gate": {"cap_examples_required": 3, "interaction_minimum_nats_per_token": .10,
                        "joint_margin_over_best_other_arm_nats_per_token": .10,
                        "code_mean_logprob_guard_nats_per_token": -.10,
                        "code_worst_logprob_guard_nats_per_token": -.50},
         "local_reference": "On the same untouched 00 hidden inputs measure the raw down projection output squared "
                            "change from the original and donor tensor before post-FFN RMS. Compute the local RMS ratio "
                            "at the chosen continuation boundary, rather than treating this activation proxy as downstream quality."}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, p)
    print("suffix-experiment freeze", sha(LOCK), dict(numerator), flush=True)
    return READ(LOCK)


def key(i):
    return f"model.layers.{i}.mlp.down_proj.weight"


def inspect(p):
    old, new = (Weights(p[k]["path"]) for k in ("code", "full_donor"))
    for spec in (p["code"], p["full_donor"]):
        for name, digest in spec["shards"].items():
            verify(Path(spec["path"]) / name, digest)
    tensors = [key(i) for i in p["depth_arms_zero_based"]["11"]]
    if old.keys != new.keys or len(old.keys) != 355 or not set(tensors).issubset(old.keys):
        raise ValueError("Donor inventory changed")
    actual = []
    doses = {}
    for name in old.keys:
        x, y = old.tensor(name, "cpu"), new.tensor(name, "cpu")
        if x.shape != y.shape or x.dtype != y.dtype or x.dtype != torch.bfloat16:
            raise ValueError(f"Physical tensor dtype or shape mismatch: {name}")
        differs = not torch.equal(x.view(torch.uint8), y.view(torch.uint8))
        if differs:
            actual.append(name)
            if name in tensors:
                doses[name] = float((x.float() - y.float()).square().sum(dtype=torch.float64))
    if sorted(tensors) != actual:
        raise ValueError(f"Source is not the pure fixed-support late FFN donor: {set(tensors) ^ set(actual)}")
    seal(PHYSICAL, {"protocol_sha256": sha(LOCK), "compared_tensor_count": len(old.keys), "tensors_changing": actual,
                    "actual_dose_by_tensor": doses,
                    "anchor_tokenizer_sha256": old.source["tokenizer_sha256"],
                    "donor_tokenizer_sha256": new.source["tokenizer_sha256"]})
    print("bitwise physical endpoint verification", len(actual), sha(PHYSICAL), flush=True)
    return new


def fresh_logits(model, ids, n_prefix, device, shortened, n_prompt):
    x = torch.tensor([ids], device=device)
    mask = torch.ones_like(x)
    if shortened:
        mask[:, n_prompt:n_prefix - KEEP_HISTORY] = 0
    pos = torch.arange(x.shape[1], device=device)[None, :]
    first = n_prefix - 1
    take = torch.arange(first, x.shape[1], device=device)
    out = model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=take)
    if out.logits.shape[1] != len(ids) - first or not bool(torch.isfinite(out.logits).all()):
        raise ValueError("Unexpected causal suffix logits")
    return out.logits[0].float().log_softmax(-1)


def continuation_score(model, case, suffix, device, shortened, stops=()):
    head = case["prompt"] + case["history"]
    # The final row predicts a token after the supplied continuation. It is
    # used for the natural stop-set only, never appended to the actual context.
    logp = fresh_logits(model, head + suffix, len(head), device, shortened, len(case["prompt"]))
    emitted = logp[torch.arange(len(suffix), device=device), torch.tensor(suffix, device=device)]
    terminal = torch.logsumexp(logp[-1, list(stops)], dim=0) if stops else None
    return {"literal": float(emitted.mean()), "eos": float(terminal) if terminal is not None else None,
            "literal_and_eos": float((emitted.sum() + terminal) / (len(suffix) + 1)) if terminal is not None
            else float(emitted.mean())}


def run_arm(p, arm, model, device, local_matrices):
    data = {"math": {}, "code": {}}
    for j, c in enumerate(p["math"]):
        result = {}
        for context in ("full", "recent"):
            exact_local = {}
            handles = []
            if arm == "00":
                point = len(c["prompt"]) + len(c["history"]) - 1
                for l, w in local_matrices.items():
                    def check(_layer, args, out, layer=l, donor=w):
                        prefix_input = args[0][:, point]
                        update = F.linear(prefix_input.float(), donor.float()) - F.linear(prefix_input.float(), _layer.weight.float())
                        exact_local[str(layer + 1)] = [float(update.square().sum()), float(out[:, point].float().square().sum())]
                    handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(check))
            try:
                chosen = continuation_score(model, c, c["target"], device, context == "recent", p["stops"])
            finally:
                for h in handles:
                    h.remove()
            review = continuation_score(model, c, c["review"], device, context == "recent")
            result[context] = {"terminal": chosen, "review": review["literal"],
                               "margin": chosen["literal_and_eos"] - review["literal"],
                               "local_same_input_by_layer": exact_local}
        data["math"][c["id"]] = result
        if (j + 1) % 4 == 0:
            print(arm, "math", j + 1, "/", len(p["math"]), flush=True)
    for c in p["safe_code"]:
        data["code"][c["id"]] = continuation_score(model, c, c["target"], device, shortened=False)["literal"]
    return data


def summarize(p, data):
    threshold = p["stage_gate"]
    rows, passing = [], []
    for c in p["math"]:
        name = c["id"]
        score = {context: {arm: data[arm]["math"][name][context]["margin"] for arm in DEPTHS}
                 for context in ("full", "recent")}
        structure = {}
        for ctx, x in score.items():
            local = data["00"]["math"][name][ctx]["local_same_input_by_layer"]
            structure[ctx] = {"interaction": x["11"] - x["10"] - x["01"] + x["00"],
                              "joint_over_best_other": x["11"] - max(x[k] for k in ("00", "10", "01")),
                              "local_total_relative_squared_change": {
                                  name: sum(local[str(l + 1)][0] for l in layers) / sum(local[str(l + 1)][1] for l in layers)
                                  for name, layers in DEPTHS.items() if layers}}
        if (c["group"] == "cap_correct_body" and structure["full"]["interaction"] >= threshold["interaction_minimum_nats_per_token"]
                and structure["full"]["joint_over_best_other"] >= threshold["joint_margin_over_best_other_arm_nats_per_token"]):
            passing.append(name)
        rows.append({"id": name, "group": c["group"], "scores": score, "structure": structure})
    code = {c["id"]: {arm: data[arm]["code"][c["id"]] for arm in DEPTHS} for c in p["safe_code"]}
    safety = [q["11"] - q["00"] for q in code.values()]
    passed = len(passing) >= threshold["cap_examples_required"] and sum(safety) / len(safety) >= threshold[
        "code_mean_logprob_guard_nats_per_token"] and min(safety) >= threshold["code_worst_logprob_guard_nats_per_token"]
    return {"math_rows": rows, "passed_math_ids": passing, "code": code, "code_mean_change": sum(safety) / len(safety),
            "code_worst_change": min(safety), "admit_free_generation": passed}


@torch.inference_mode()
def run(index):
    p = freeze()
    torch.set_num_threads(4)
    donor = inspect(p)
    device = f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        if torch.cuda.mem_get_info(index)[0] < 26 * 1024**3:
            raise ValueError("Insufficient memory for verified source and donor branches")
        model = load_checkpoint(Path(p["code"]["path"]), device)
        ns = p["depth_arms_zero_based"]["11"]
        base = {i: model.model.layers[i].mlp.down_proj.weight.detach().clone() for i in ns}
        shifted = {i: donor.tensor(key(i), device) for i in ns}
        results = {}
        with olmo_layer_rope(model):
            for arm, selected in p["depth_arms_zero_based"].items():
                path = ROOT / f"arm_{arm}.json"
                if path.exists():
                    saved = READ(path)
                    verify(LOCK, saved["protocol_sha256"])
                    results[arm] = saved["body"]
                    continue
                for i in ns:
                    model.model.layers[i].mlp.down_proj.weight.copy_(shifted[i] if i in selected else base[i])
                results[arm] = run_arm(p, arm, model, device, shifted)
                seal(path, {"protocol_sha256": sha(LOCK), "arm": arm, "body": results[arm]})
                print("layer suffix arm", arm, sha(path), flush=True)
        del model, base, shifted
        gc.collect()
        torch.cuda.empty_cache()
    analysis = summarize(p, results)
    seal(OUT, {"protocol_sha256": sha(LOCK), "tensor_audit_sha256": sha(PHYSICAL),
               "arm_results_sha256": {r: sha(ROOT / f"arm_{r}.json") for r in DEPTHS}, **analysis})
    print("depth interaction", analysis["passed_math_ids"], analysis["code_mean_change"], analysis["code_worst_change"],
          analysis["admit_free_generation"], sha(OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=3)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.gpu)
