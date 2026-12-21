"""Fit two existing output rows to first-token causal rescues."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_answer_entry_vs_eos as causal
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import measure_olmo31_premature_readout_separation as optimization
from scripts import probe_olmo31_premature_answer_readout as replay
from scripts.ifeval_run import sha, verify, write_json

REPORT = causal.REPORT / "physical"
WORK = replay.WORK / "entry_readout"
LOCK, CAPTURE, FIT = (REPORT / f for f in ("fit_protocol.json", "prefill_states.json", "fit.json"))
FEATURES, ARTIFACT = WORK / "prefill_states.pt", WORK / "rows.pt"
IDS = (33413, 16533)
read = replay.read


def checked():
    p = read(LOCK)
    for path, digest in p["sources"].items():
        verify(Path(path), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    entry, pre = causal.checked(), replay.checked()
    old_source, old_queue = replay.old.older.seed_cases()
    code = [{"id": r["row"]["id"], "prompt": r["input"], "kind": "code"}
            for r in old_queue if r["row"]["task"] != "gsm_diag"]
    math = [g | {"kind": "math_guard"} for g in pre["guards"]]
    short = [g for g in math if g["short"]]
    long = sorted((g for g in math if not g["short"]),
                  key=lambda g: sha256(f"olmo31-entry-protection-v1/{g['id']}".encode()).digest())
    training = short + long[::2] + code[::2]
    diagnostic = long[1::2] + code[1::2]
    if (len(short), len(code), len(training), len(diagnostic)) != (1, 8, 17, 16):
        raise ValueError("Unexpected archived guard count")
    files = (Path(__file__), causal.LOCK, replay.LOCK, replay.old.older.seed.LOCK,
             Path(optimization.__file__), Path(native.__file__), Path("src/drydistill/olmo_decode.py"))
    p = {
        "sources": {str(path): sha(path) for path in files}, "ids": list(IDS), "batch": entry["batch"],
        "context": entry["context"], "stops": entry["stops"], "model": entry["model"], "tokenizer": entry["tokenizer"],
        "targets": entry["cases"], "guard_fit": training, "guard_diagnostic": diagnostic,
        "minimum_causal_rescues_at_1024": 3, "minimum_rounded_decision_flips": 3,
        "desired_win_buffer": 0.125, "maximum_relative_row_l2": 0.15, "dose_relative_tolerance": 0.001,
        "method": "Use Code's native prompt-last hidden state only on diagnosed cases whose single donor token "
                  "restores a correct answer and EOS within 1024. Fit the minimum-norm opposite row shifts "
                  "that move the teacher token above both Code's Answer and the unchanged highest rival. "
                  "Preserve original first decisions on designated correct math and code references. The "
                  "same-dose mean comparison uses the unprotected mean of the same trigger features. "
                  "No target tokens are injected or routed at inference. Guard audit is not the blind 128.",
    }
    if old_source["settings"]["stops"] != p["stops"]:
        raise ValueError("Archived guard has different EOS semantics")
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("entry writeback protocol", sha(LOCK), flush=True)
    return p


@torch.inference_mode()
def capture(device):
    p = checked()
    if CAPTURE.exists():
        metadata = read(CAPTURE)
        verify(LOCK, metadata["protocol_sha256"])
        verify(FEATURES, metadata["features_sha256"])
        return
    directory = Path(p["model"]["path"])
    for file, digest in p["model"]["shards"].items():
        verify(directory / file, digest)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model = replay.old.older.load_model(directory, device)
    if sum(w.numel() for w in model.parameters()) != replay.independent.PARAMETERS:
        raise ValueError("Incorrect native Code model size")
    tokenizer = Tokenizer.from_file(p["tokenizer"])
    if tuple(tokenizer.decode([token]) for token in IDS) != ("Okay", "Answer"):
        raise ValueError("Output head IDs changed")
    records, features = [], []
    with decoder_layer_rope():
        dec, _ = native.graph_decoder(model, p)
        preflight = dec.verify(p["targets"][0]["prompt"][:48])
        if not all(preflight["top1"]):
            raise ValueError("Native decode parity check failed")
        state = {}

        def remember(_module, args):
            state["hidden"] = args[0].cpu().clone()

        handle = model.lm_head.register_forward_pre_hook(remember)
        try:
            targets = [r for case in p["targets"] for r in (case, case | {"shadow": True})]
            groups = [targets]
            for name in ("guard_fit", "guard_diagnostic"):
                rows = p[name]
                groups.extend(rows[i:i + 8] for i in range(0, len(rows), 8))
            total = 0
            for group in groups:
                ids = [r["prompt"] for r in group]
                total += sum(map(len, ids))
                logits = dec.prefill(ids, list(range(len(ids)))).cpu()
                for case, v, h in zip(group, logits, state["hidden"], strict=True):
                    if case.get("shadow"):
                        continue
                    outsiders = v.clone()
                    outsiders[list(IDS)] = -torch.inf
                    best = int(outsiders.argmax())
                    records.append({"id": case["id"], "top": int(v.argmax()), "outsider": best,
                                    "okay": float(v[IDS[0]]), "answer": float(v[IDS[1]]),
                                    "best_outsider": float(v[best]), "full_logits_sha256": replay.sha_tokens(v)})
                    features.append(h)
        finally:
            handle.remove()
    WORK.mkdir(parents=True, exist_ok=True)
    weights = model.lm_head.weight[list(IDS)].cpu().clone()
    torch.save({"hidden": torch.stack(features), "weights": weights}, FEATURES)
    write_json(CAPTURE, {"protocol_sha256": sha(LOCK), "features_sha256": sha(FEATURES),
                         "physical_prompt_tokens": total, "records": records, "preflight": preflight})
    print("fixed native prompt states", len(records), total, flush=True)


def guard_bounds(r, buffer):
    o, a, u = r["okay"], r["answer"], r["best_outsider"]
    if r["top"] == IDS[0]:
        eps = min(buffer, 0.5 * (o - max(a, u)))
        return max((a - o + eps) / 2, u - o + eps), np.inf
    if r["top"] == IDS[1]:
        eps = min(buffer, 0.5 * (a - max(o, u)))
        return -np.inf, min((a - o - eps) / 2, a - u - eps)
    eps = min(buffer, 0.5 * (u - max(o, a)))
    return a - u + eps, u - o - eps


def rounded(weight, direction):
    return torch.from_numpy(weight + np.stack((direction, -direction))).bfloat16()


def dose(weight, edited):
    return float(np.square(edited.double().numpy() - weight).sum())


def match_dose(weight, mean, goal):
    unit = mean / np.linalg.norm(mean)
    low, high = 0.0, 2 * np.sqrt(goal)
    best = None
    for _ in range(35):
        middle = (low + high) / 2
        edited = rounded(weight, unit * middle)
        energy = dose(weight, edited)
        if best is None or abs(energy - goal) < abs(best[0] - goal):
            best = energy, edited
        if energy < goal:
            low = middle
        else:
            high = middle
    return best


def fit():
    p = checked()
    if FIT.exists():
        existing = read(FIT)
        verify(LOCK, existing["protocol_sha256"])
        if existing["qualified"]:
            verify(ARTIFACT, existing["rows_sha256"])
        return
    evidence, attributes = read(causal.RESULT), read(CAPTURE)
    verify(causal.LOCK, evidence["protocol_sha256"])
    verify(LOCK, attributes["protocol_sha256"])
    verify(FEATURES, attributes["features_sha256"])
    proofs = evidence["rows"]["fusion_entry"]
    rescued = [x for x, r in proofs.items() if r["capped_1024"]["strict"]
               and len(r["full"]["tokens"]) < 1024]
    receipt = {"protocol_sha256": sha(LOCK), "capture_sha256": sha(CAPTURE),
               "physical_prompt_tokens": attributes["physical_prompt_tokens"],
               "causal_evidence_sha256": sha(causal.RESULT), "causal_rescues": rescued}
    if len(rescued) < p["minimum_causal_rescues_at_1024"]:
        write_json(FIT, receipt | {"qualified": False, "reason": "Too few strict one-token rescues"})
        return
    storage = torch.load(FEATURES, weights_only=True)
    weight = storage["weights"].double().numpy()
    rows = {r["id"]: (r, h.double().numpy())
            for r, h in zip(attributes["records"], storage["hidden"], strict=True)}
    rules = []
    for uid in rescued:
        r, h = rows[uid]
        if r["top"] != IDS[1] or r["full_logits_sha256"] != proofs[uid]["first"]["native_logits_sha256"]:
            raise ValueError(f"Captured first decision differs from the causal observation for {uid}")
        eps = p["desired_win_buffer"]
        minimum = max((r["answer"] - r["okay"] + eps) / 2, r["best_outsider"] - r["okay"] + eps)
        rules.append((-h, -minimum))
    for item in p["guard_fit"]:
        r, h = rows[item["id"]]
        low, high = guard_bounds(r, p["desired_win_buffer"])
        if np.isfinite(high):
            rules.append((h, high))
        if np.isfinite(low):
            rules.append((-h, -low))
    inequalities, limits = zip(*rules, strict=True)
    direction, overflow = optimization.minimum_decision_edit(np.stack(inequalities), np.asarray(limits))
    chosen = rounded(weight, direction)
    energy = dose(weight, chosen)
    if energy <= 0:
        raise ValueError("The treatment is not different from the anchor")
    control_energy, control = match_dose(weight, np.stack([rows[r][1] for r in rescued]).mean(0), energy)
    arms = {"candidate": chosen, "mean_control": control}
    methods = {}
    for role, w in arms.items():
        changes = w.double().numpy() - weight
        prox = []
        for uid, (r, h) in rows.items():
            scores = np.array((r["okay"], r["answer"], r["best_outsider"]))
            scores[:2] += changes @ h
            top = min(t for val, t in zip(scores, (*IDS, r["outsider"]), strict=True) if val == max(scores))
            prox.append({"id": uid, "before": r["top"], "after": top, "okay": float(scores[0]),
                         "answer": float(scores[1]), "best_outsider": float(scores[2])})
        methods[role] = {"predicted_first": prox, "dose": dose(weight, w),
                         "relative_row_l2": (np.linalg.norm(changes, axis=1) / np.linalg.norm(weight, axis=1)).tolist()}
    actual = {r["id"]: r for r in methods["candidate"]["predicted_first"]}
    flip = [x for x in rescued if actual[x]["after"] == IDS[0]]
    guard_flips = [r["id"] for r in p["guard_fit"] + p["guard_diagnostic"]
                   if actual[r["id"]]["before"] != actual[r["id"]]["after"]]
    relative = abs(control_energy / energy - 1)
    emit = (len(flip) >= p["minimum_rounded_decision_flips"] and not guard_flips
            and max(methods["candidate"]["relative_row_l2"]) <= p["maximum_relative_row_l2"]
            and relative <= p["dose_relative_tolerance"])
    result = receipt | {"qualified": emit, "rounded_trigger_flips": flip, "guard_decision_changes": guard_flips,
                        "control_dose_relative_difference": relative, "solver_constraint_overflow": overflow,
                        "readouts": methods}
    if emit:
        torch.save({"roles": arms, "source_spec": p["model"], "ids": list(IDS), "plan_sha256": sha(LOCK)}, ARTIFACT)
        result.update({"rows": str(ARTIFACT), "rows_sha256": sha(ARTIFACT)})
    write_json(FIT, result)
    print("weight readout fit", "qualified", emit, "trigger flips", flip, "guard flips", guard_flips,
          "relative dose difference", relative, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "capture", "fit"))
    parser.add_argument("device", nargs="?")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze()
    elif args.phase == "fit":
        fit()
    elif args.device:
        capture(args.device)
    else:
        parser.error("capture needs a CUDA device")
