"""Cross teacher inputs and FFN operators at execution-verified shared prefixes."""

import argparse
import fcntl
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_branch_replay import BranchBuffers, BranchReplayDecoder, BranchSplice, record_branches
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_natural_role_sources as dev
from scripts import eval_olmo31_code_writeback_confirmation as confirm
from scripts.ifeval_run import sha, verify, write_json

old = dev.old
REPLAY = old.REPLAY
REPORT = dev.REPORT / "ffn_factorial_replay"
WORK = dev.panel.WORK / "ffn_factorial_replay"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
ROLES = ("anchor", "code31")
LAYERS = (7, 15, 23, 31)
WINDOWS = (1, 4)
ARMS = ("joint", "weight", "state", "reversed_weight")


def make_case(current, key, cohort, recipient, donor, outcomes, cap, width, context):
    a, b = outcomes[recipient]["tokens"], outcomes[donor]["tokens"]
    pivot = REPLAY.first_difference(a, b)
    if pivot is None or pivot == 0:
        return None
    return {"case": current | {"id": key}, "original_id": current["id"], "cohort": cohort,
            "recipient": recipient, "donor": donor, "native": outcomes, "pivot": pivot, "common": a[:pivot],
            "cap": cap, "width": width, "context": context}


def freeze():
    base = dev.freeze()
    target = confirm.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    before = old.READ(dev.REPORT / "result.json")
    verify(dev.LOCK, before["protocol_sha256"])
    native = dev.load_natural()
    rows = old.READ(dev.panel.CASES)
    width = (max(len(q["input_ids"]) for q in rows) + 63) // 64 * 64
    cap = old.freeze()["limits"][old.GROUP]
    context = (width + cap + 127) // 128 * 128
    selected = []
    excluded = []
    for q in rows:
        key = q["id"]
        if key in before["by_prompt"]:
            local = {r: native[r][key] for r in ROLES}
            case = make_case(q, "dev/" + key, "natural_role", "anchor", "code31", local, cap, width, context)
            if case is not None:
                selected.append(case)
            else:
                excluded.append(key)
    roots = {"anchor": "math31", "code31": "code"}
    archive = confirm.READ(confirm.CASES)
    for group in ("code_signature", "code_alternate"):
        q_rows = archive[group]
        shape = target["shapes"][group]
        outcomes = {r: {} for r in ROLES}
        for i in range(0, len(q_rows), target["batch"]):
            for role, key in roots.items():
                packet = confirm.get(key, group, i, q_rows[i:i+target["batch"]])
                outcomes[role].update({r["id"]: r for r in packet})
        for row in q_rows:
            key = row["id"]
            local = {r: outcomes[r][key] for r in ROLES}
            if local["anchor"]["correct"] == local["code31"]["correct"]:
                continue
            donor = "anchor" if local["anchor"]["correct"] else "code31"
            receive = next(r for r in ROLES if r != donor)
            case = make_case(row, group + "/" + key, group, receive, donor, local, shape["cap"],
                             shape["prompt_width"], shape["context"])
            if case is not None:
                selected.append(case)
            else:
                excluded.append(group + "/" + key)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    old.SAVE(CASES, selected)
    pins = (Path(__file__), Path("src/drydistill/olmo_branch_replay.py"), dev.LOCK,
            dev.REPORT / "result.json", confirm.LOCK, confirm.REPORT / "results.json")
    plan = {"pins": {str(p): sha(p) for p in pins}, "cases_sha256": sha(CASES), "sources": base["sources"],
            "excluded_no_incremental_fork": excluded, "layers": LAYERS, "windows": WINDOWS, "arms": ARMS,
            "batch": 8, "stops": base["stops"], "parameters": base["parameters"],
            "physical_admission": "A fixed learned-operator arm and layer must restore execution in at least two "
                                  "distinct Code-only functions in the retrospective confirmation corpus. "
                                  "Two prompts of one function do not qualify twice; any weight candidate then "
                                  "needs independent new confirmation and general retention.",
            "scope": "All four previously verified Code-only programs and all teacher-asymmetric requests from the "
                     "sealed code-only confirmation corpus. Analyze both recipient directions and keep semantic "
                     "pairs under their actual prompts. Capture exact native normalized FFN branches at the last "
                     "one to four cached positions ending at their first shared-history fork. Compare the "
                     "recipient and donor MLP on both exact input states. One-window is unforced; for previous "
                     "three positions of the four-window arm, hold the already shared history before free release. "
                     "No held grade influences selection beyond retrospectively requiring natural teacher asymmetry."}
    write_json(LOCK, plan)
    print("frozen", len(selected), sha(LOCK), flush=True)
    return plan


def cohorts(cases):
    grouped = defaultdict(list)
    for q in cases:
        grouped[(q["cohort"], q["cap"], q["width"], q["context"])].append(q)
    for (name, cap, width, context), rows in grouped.items():
        yield name, cap, width, context, rows


def load_model(plan, role, device):
    spec = plan["sources"][role]
    path = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(path / name, digest)
    model = old.OLD.BASE.common.load_model(path, device)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Model is not the registered same-budget endpoint")
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


@torch.inference_mode()
def capture(plan, role, device):
    artifact = WORK / f"{role}_tape.pt"
    receipt = REPORT / f"{role}_tape.json"
    if receipt.exists():
        verify(LOCK, old.READ(receipt)["protocol_sha256"])
        verify(artifact, old.READ(receipt)["sha256"])
        return
    model, _ = load_model(plan, role, device)
    b = plan["batch"]
    tape = {}
    with ExitStack() as stack:
        stack.enter_context(decoder_layer_rope())
        watchers, outputs = record_branches(model, plan["layers"], stack)
        for name, _, width, context, rows in cohorts(old.READ(CASES)):
            dec = FixedShapeDecoder(model, batch=b, physical_batch=b, context=context, max_prompt=width)
            hidden = watchers.copy()
            branches = outputs.copy()
            for start in range(0, len(rows), b):
                batch = rows[start:start+b]
                prompts = [q["case"]["input_ids"] for q in batch]
                max_steps = max(q["pivot"] for q in batch)
                staging = dec.prefill(prompts, list(range(len(prompts))))
                zeros = [0] * (b - len(batch))
                for t in range(1, max_steps+1):
                    tokens = [q["common"][t-1] if t <= q["pivot"] else 0 for q in batch]
                    steps = [len(ids)+t-1 if t <= q["pivot"] else 0 for ids, q in zip(prompts, batch, strict=True)]
                    live = dec.step(tokens+zeros, steps+zeros)
                    for i, q in enumerate(batch):
                        if t > q["pivot"]:
                            continue
                        expected = q["native"][role]["tokens"][t]
                        if live[i] != expected:
                            raise ValueError(f"Unmatched native replay {role}/{q['case']['id']}/{t}")
                        if t >= max(1, q["pivot"]-max(WINDOWS)+1):
                            tape.setdefault(q["case"]["id"], {})[t] = {
                                k: {"x": hidden[k][i, 0].cpu(), "branch": branches[k][i, 0].cpu()}
                                for k in plan["layers"]}
                if staging.argmax(-1).tolist() != [q["native"][role]["tokens"][0] for q in batch]:
                    raise ValueError("Unmatched first teacher generation step")
            del dec
            print(role, name, "captured", len(rows), flush=True)
    target = artifact.with_suffix(".pending")
    torch.save(tape, target)
    target.replace(artifact)
    write_json(receipt, {"protocol_sha256": sha(LOCK), "sha256": sha(artifact), "count": len(tape), "role": role})


def tapes():
    out = {}
    for role in ROLES:
        file = WORK / f"{role}_tape.pt"
        receipt = old.READ(REPORT / f"{role}_tape.json")
        verify(LOCK, receipt["protocol_sha256"])
        verify(file, receipt["sha256"])
        out[role] = torch.load(file, weights_only=True)
    return out


@torch.inference_mode()
def counterfactual(plan, role, model, tape, device):
    live = {depth: model.model.layers[depth] for depth in plan["layers"]}
    source = ROLES[1] if role == ROLES[0] else ROLES[0]
    observed = tape[role]
    result = {case: {} for case in observed}
    scheduled = [(case, step) for case, positions in observed.items() for step in sorted(positions)]
    width = plan["batch"]
    exact = {}
    for layer_id, module in live.items():
        confirmed = 0
        for start in range(0, len(scheduled), width):
            slots = scheduled[start:start+width]
            for operand in (role, source):
                packed = torch.stack([tape[operand][key][step][layer_id]["x"] for key, step in slots]).to(device)
                x = F.pad(packed, (0, 0, 0, width-len(slots)))[:, None]
                y = module.post_feedforward_layernorm(module.mlp(x)).cpu()[:len(slots), 0]
                for v, (key, step) in zip(y, slots, strict=True):
                    native = observed[key][step][layer_id]["branch"]
                    if operand == role:
                        confirmed += int(torch.equal(v, native))
                    result[key].setdefault(step, {}).setdefault(layer_id, {})[operand] = v.clone()
        if confirmed != len(scheduled):
            raise ValueError(f"Self operator failed bitwise replay at layer {layer_id}: {confirmed}/{len(scheduled)}")
        exact[layer_id] = confirmed
    return result, exact


def transplanted(tape, swapped, case, window, layer, arm):
    key = case["case"]["id"]
    source, recipient = case["donor"], case["recipient"]
    place, relative = {}, []
    for t in range(max(1, case["pivot"]-window+1), case["pivot"]+1):
        own = tape[recipient][key][t][layer]["branch"]
        other = swapped[source][key][t][layer][recipient]
        if arm == "joint":
            value = tape[source][key][t][layer]["branch"]
        elif arm == "state":
            value = swapped[recipient][key][t][layer][source]
        elif arm == "reversed_weight":
            value = (2*own.float() - other.float()).to(own.dtype)
        else:
            value = other
        relative.append(float((value.float() - own.float()).norm() / own.float().norm().clamp_min(1e-20)))
        place[t] = (layer, value)
    return place, relative


def packed_trial(item):
    pivot = item["pivot"]
    own, other = (item["native"][r]["tokens"] for r in (item["recipient"], item["donor"]))
    return {"case": item["case"], "common": item["common"], "native_first": own[pivot],
            "donor_suffix": other[pivot:], "foil_suffix": []}


def direct_controls(model, tok, plan, rows, cap, width, context):
    b = plan["batch"]
    legacy = SpliceDecoder(model, batch=b, physical_batch=b, context=context, max_prompt=width)
    evaluation = {"batch": b, "limits": {old.GROUP: cap}, "stops": plan["stops"]}
    controls = {}
    for n in WINDOWS:
        ready = []
        for item in rows:
            q = packed_trial(item)
            accepted = item["native"][item["donor"]]["tokens"]
            t = item["pivot"]
            incomplete = tok.decode(accepted[:t+n], skip_special_tokens=False)
            if t+n <= len(accepted)//2 and not old.OLD.judge(old.GROUP, q["case"], incomplete)["correct"]:
                ready.append(q)
        outcomes = REPLAY.release(legacy, tok, ready, old.GROUP, evaluation, n)
        if any(len(x["applied"]) != n for x in outcomes.values()):
            raise ValueError("Positive token control failed to reach the requested fork")
        controls[str(n)] = {k: bool(x["correct"]) for k, x in outcomes.items()}
    return controls


@torch.inference_mode()
def cross(plan, role, device):
    file = WORK / f"{role}_operators.pt"
    seal = REPORT / f"{role}_operators.json"
    if seal.exists():
        verify(LOCK, old.READ(seal)["protocol_sha256"])
        verify(file, old.READ(seal)["sha256"])
        return
    model, _ = load_model(plan, role, device)
    result, exact = counterfactual(plan, role, model, tapes(), device)
    tmp = file.with_suffix(".pending")
    torch.save(result, tmp)
    tmp.replace(file)
    write_json(seal, {"protocol_sha256": sha(LOCK), "sha256": sha(file), "self_bitwise_count": exact})


def checked_operator_outputs():
    out = {}
    for role in ROLES:
        file = WORK / f"{role}_operators.pt"
        seal = old.READ(REPORT / f"{role}_operators.json")
        verify(LOCK, seal["protocol_sha256"])
        verify(file, seal["sha256"])
        out[role] = torch.load(file, weights_only=True)
    return out


@torch.inference_mode()
def run(plan, role, device):
    model, tok = load_model(plan, role, device)
    tape, swaps = tapes(), checked_operator_outputs()
    data = [q for q in old.READ(CASES) if q["recipient"] == role]
    report_dir = REPORT / role
    report_dir.mkdir(exist_ok=True)
    b = plan["batch"]
    for name, cap, width, context, rows in cohorts(data):
        done = report_dir / f"{name}_identity.json"
        bench = {"batch": b, "limits": {old.GROUP: cap}, "stops": plan["stops"]}
        with decoder_layer_rope():
            if done.exists():
                verify(LOCK, old.READ(done)["protocol_sha256"])
            else:
                controls = direct_controls(model, tok, plan, rows, cap, width, context)
            knobs = BranchBuffers(model, plan["layers"], b)
            decoder = BranchReplayDecoder(model, batch=b, physical_batch=b, context=context, max_prompt=width,
                                          controls=knobs)
            if not done.exists():
                with patch.object(REPLAY, "make_splice", lambda row, dose, foil: BranchSplice()):
                    natural = REPLAY.release(decoder, tok, [packed_trial(q) for q in rows], old.GROUP, bench)
                for q in rows:
                    key = q["case"]["id"]
                    native = q["native"][role]
                    if any(natural[key][field] != native[field] for field in ("tokens", "finish", "correct")):
                        raise ValueError("A disabled intervention failed exact archived identity")
                write_json(done, {"protocol_sha256": sha(LOCK), "exact_baselines": len(rows), "positive": controls})
            for layer in plan["layers"]:
                for window in plan["windows"]:
                    for arm in plan["arms"]:
                        path = report_dir / f"{name}_{layer}_{window}_{arm}.json"
                        if path.exists():
                            verify(LOCK, old.READ(path)["protocol_sha256"])
                            continue
                        splices, norms = {}, {}
                        for case in rows:
                            k = case["case"]["id"]
                            local, norms[k] = transplanted(tape, swaps, case, window, layer, arm)
                            pinned = case["pivot"] if window > 1 else 0
                            splices[k] = BranchSplice(tuple(case["common"]), pinned,
                                                      {t: (l, v.to(device)) for t, (l, v) in local.items()})
                        with patch.object(REPLAY, "make_splice",
                                          lambda row, dose, foil, bank=splices: bank[row["case"]["id"]]):
                            current = REPLAY.release(decoder, tok, [packed_trial(q) for q in rows], old.GROUP, bench)
                        detail = {}
                        for case in rows:
                            key = case["case"]["id"]
                            t = case["pivot"]
                            r = current[key]
                            first = len(r["tokens"]) > t and r["tokens"][t] == case["native"][case["donor"]]["tokens"][t]
                            if splices[key].matched_at != list(splices[key].patches):
                                raise ValueError("A registered FFN patch failed to meet its actual shared prefix")
                            detail[key] = {"matched_positions": splices[key].matched_at, "dose": norms[key],
                                           "followed_donor": first, "correct": bool(r["correct"]), "finish": r["finish"]}
                        write_json(path, {"protocol_sha256": sha(LOCK), "cases": detail})
                        print(role, name, layer, window, arm, sum(r["correct"] for r in detail.values()), flush=True)


def summarize(plan):
    cases = old.READ(CASES)
    evidence, results, matched = {}, {}, {}
    for role in ROLES:
        local = [q for q in cases if q["recipient"] == role]
        for name, _, _, _, rows in cohorts(local):
            stem = REPORT / role
            anchor = stem / f"{name}_identity.json"
            rec = old.READ(anchor)
            verify(LOCK, rec["protocol_sha256"])
            evidence[str(anchor)] = sha(anchor)
            result = {"identity": rec["exact_baselines"], "token_control": rec["positive"], "layers": {}}
            for depth in plan["layers"]:
                layers = result["layers"].setdefault(str(depth), {})
                for window in plan["windows"]:
                    windows = layers.setdefault(str(window), {})
                    for arm in plan["arms"]:
                        source = stem / f"{name}_{depth}_{window}_{arm}.json"
                        r = old.READ(source)
                        verify(LOCK, r["protocol_sha256"])
                        evidence[str(source)] = sha(source)
                        subset = r["cases"]
                        if set(subset) != {q["case"]["id"] for q in rows}:
                            raise ValueError("Registered intervention paired case set changed")
                        windows[arm] = {"passed": sum(q["correct"] for q in subset.values()),
                                        "followed_donor": sum(q["followed_donor"] for q in subset.values()),
                                        "questions": len(subset)}
                        if role == "anchor" and name != "natural_role" and arm == "weight":
                            retained = matched.setdefault((depth, window), set())
                            retained.update(q["original_id"] for q in rows if subset[q["case"]["id"]]["correct"])
            results[f"{role}/{name}"] = result
    candidates = [{"layer": layer, "window": window, "independent_functions": sorted(names)}
                  for (layer, window), names in matched.items() if len(names) >= 2]
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "evidence": evidence,
                                       "results": results, "physical_admission": candidates})
    print("Operator qualification", candidates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "report", "capture", "cross", "run"))
    cli.add_argument("--role", choices=ROLES, default=ROLES[0])
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "report":
            summarize(plan)
        else:
            with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                {"capture": capture, "cross": cross, "run": run}[action](plan, args.role, device)
