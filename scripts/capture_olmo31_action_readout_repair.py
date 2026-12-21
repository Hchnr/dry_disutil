"""Capture causal code repairs and successful math paths on the actual action student."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import capture_olmo31_projected_math_transport_guard as math_cases
from scripts import export_olmo31_qk_plane_exchange as action
from scripts import fit_olmo31_projected_math_margin_transport as old
from scripts import olmo31_long_math_guard as trace
from scripts import olmo31_verified_program_branch as code
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = action.REPORT / "causal_readout", action.WORK / "causal_readout"
LOCK = REPORT / "protocol.json"
DOMAINS = ("code", "math")
READ, SAVE = code.READ, code.SAVE


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(path, digest)
        return plan
    artifact = READ(action.RECEIPT)
    verify(action.SELECTION_LOCK, artifact["selection_protocol_sha256"])
    verify(action.c.MASKS, artifact["exchanges_sha256"])
    model = artifact["models"][action.c.SOURCE_ROLES[0]]
    provenance = old.REPORT / f"{old.ROLES[0]}.json"
    original = READ(provenance)
    verify(old.LOCK, original["protocol_sha256"])
    donor = Path(original["source_code_raw"])
    verify(donor, original["source_code_raw_sha256"])
    code_anchor = READ(code.LOCK)
    arithmetic = READ(math_cases.LOCK)
    verify(math_cases.CASES, arithmetic["cases_sha256"])
    inputs = (Path(__file__), action.RECEIPT, action.SELECTION_LOCK, code.LOCK, code.old.ROWS,
              provenance, donor, math_cases.LOCK, math_cases.CASES)
    plan = {"pins": {str(p): sha(p) for p in inputs}, "source": model, "code_donor": str(donor),
            "code_rows": str(code.old.ROWS), "math_rows": str(math_cases.CASES),
            "views": {"code": list(READ(donor)), "math": arithmetic["groups"]},
            "code": {k: code_anchor[k] for k in ("shape", "batch", "stops")},
            "math": {k: arithmetic[k] for k in ("shape", "batch", "stops")},
            "max_forced_choices_per_witness": 2, "max_proofs": 12, "max_mutable_rows": 24,
            "min_distinct_rescues": 2, "max_update_fraction": .034, "min_edit_margin": .03125,
            "near_margin_limit": .5, "retain_near_margin": .75,
            "scope": "Use only the old released development programs and old authored arithmetic. On failed "
                     "action-student code paths, intervene at no more than two first disagreements with the "
                     "archived successful teacher output, then allow native free generation. A witness is "
                     "admissible only if the whole resulting answer naturally ends and executes three times. "
                     "Record all decisions on proven paths and on original strict math and code successes. "
                     "The physical candidate must retain those successes and realize old verified rescues."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The frozen development scope changed")
        if not LOCK.exists():
            write_json(LOCK, plan)
    return plan


def load_source(plan, device):
    spec = plan["source"]
    folder = Path(spec["path"])
    for name, digest in (spec["metadata"] | spec["shards"]).items():
        verify(folder / name, digest)
    model = load_variable(folder, device)
    if sum(x.numel() for x in model.parameters()) != spec["parameters"]:
        raise ValueError("The exact action checkpoint changed parameter inventory")
    return model, Tokenizer.from_file(str(folder / "tokenizer.json"))


def rollout(decoder, rows, settings, forced=None):
    decoder.begin()
    n = len(rows)
    batch = settings["batch"]
    cap = settings["shape"]["cap"]
    stop = set(settings["stops"])
    prompts = [row["input_ids"] for row in rows]
    answer = [{"id": row["id"], "tokens": [], "finish": None, "interventions": []} for row in rows]
    logits = decoder.prefill(prompts, list(range(n)))
    for step in range(cap):
        winners = logits.argmax(-1).tolist()
        previous, offsets = [0]*batch, [0]*batch
        for slot, outcome in enumerate(answer):
            if outcome["finish"] is not None:
                continue
            pick = winners[slot]
            alternative = (forced or {}).get((slot, step))
            if alternative is not None and pick != alternative:
                outcome["interventions"].append({"position": step, "native": pick, "target": alternative})
                pick = alternative
            if pick in stop:
                outcome["finish"] = "eos"
            else:
                outcome["tokens"].append(pick)
                if step + 1 == cap:
                    outcome["finish"] = "length"
                else:
                    previous[slot], offsets[slot] = pick, len(prompts[slot]) + step
        if all(x["finish"] for x in answer):
            return answer
        decoder.step(previous, offsets)
        logits = decoder.decode_logits[:n]
    raise ValueError("Frozen decode cap did not close all lanes")


def witness(decoder, slot, result, cases, settings):
    native = torch.stack(decoder.decisions[slot])[:, -4].long().cpu()
    hidden = torch.stack(decoder.states[slot]).cpu()
    accepted = native.clone()
    for edit in result["interventions"]:
        p = edit["position"]
        if int(native[p]) != edit["native"]:
            raise ValueError("Recorded BF16 native action and intervention disagree")
        accepted[p] = edit["target"]
    path = accepted.tolist()
    if (result["finish"] != "eos" or path[:-1] != result["tokens"] or path[-1] not in settings["stops"]
            or len(accepted) != len(hidden) or cases[slot]["id"] != result["id"]):
        raise ValueError("The hidden-state tape did not reproduce the verified complete sequence")
    return hidden, native, accepted


def disagreements(rows, outcomes, donors, earlier):
    edits = dict(earlier)
    for slot, (row, result) in enumerate(zip(rows, outcomes, strict=True)):
        donor = donors[row["id"]]
        if not donor["strict"] or result["strict"]:
            continue
        target = donor["tokens"]
        point = code.first_divergence(result["tokens"], target)
        if point >= len(target) or point > len(result["tokens"]):
            continue
        edits[slot, point] = target[point]
    return edits


def capture_code(model, tokenizer, plan, decoder, settings):
    cases, donors = READ(plan["code_rows"]), READ(plan["code_donor"])
    records, states, raw = [], [], {}
    for group in plan["views"]["code"]:
        raw[group] = []
        by_id = {x["id"]: x for x in donors[group]}
        for lo in range(0, len(cases[group]), settings["batch"]):
            packet = cases[group][lo:lo + settings["batch"]]
            base = [code.stable_score(tokenizer, row, pred, 3) for row, pred in
                    zip(packet, rollout(decoder, packet, settings), strict=True)]
            raw[group].extend(base)
            for i, found in enumerate(base):
                if found["strict"]:
                    states.append(witness(decoder, i, found, packet, settings))
                    records.append({"view": group, "id": found["id"], "kind": "native", "length": len(states[-1][0])})
            observed, forced, rescued = base, {}, set()
            for _ in range(plan["max_forced_choices_per_witness"]):
                new = disagreements(packet, observed, by_id, forced)
                if new == forced:
                    break
                forced = new
                observed = [code.stable_score(tokenizer, row, pred, 3) for row, pred in
                            zip(packet, rollout(decoder, packet, settings, forced), strict=True)]
                for i, scored in enumerate(observed):
                    if base[i]["strict"] and (base[i]["tokens"], base[i]["finish"]) != (scored["tokens"], scored["finish"]):
                        raise ValueError("An intervention changed a different native lane in the same B8 packet")
                    if not base[i]["strict"] and scored["strict"] and scored["interventions"] and i not in rescued:
                        states.append(witness(decoder, i, scored, packet, settings))
                        rescued.add(i)
                        records.append({"view": group, "id": scored["id"], "kind": "repaired", "length": len(states[-1][0]),
                                        "interventions": scored["interventions"]})
            print("code", group, lo + len(packet), "native", sum(x["strict"] for x in base),
                  "witnesses", len(rescued), flush=True)
    return records, states, raw


def capture_math(model, tokenizer, plan, decoder, settings):
    cases = READ(plan["math_rows"])
    judge = math_cases.capture.public.public_math.evaluation.native.official.judge
    records, states, raw = [], [], {}
    for group in plan["views"]["math"]:
        raw[group] = []
        for lo in range(0, len(cases[group]), settings["batch"]):
            packet = cases[group][lo:lo + settings["batch"]]
            for i, (case, answer) in enumerate(zip(packet, rollout(decoder, packet, settings), strict=True)):
                text = tokenizer.decode(answer["tokens"], skip_special_tokens=False)
                exact = judge(group, case, text)["correct"]
                strict = exact and answer["finish"] == "eos"
                raw[group].append({"id": case["id"], "strict": strict, "finish": answer["finish"], "exact": exact})
                if strict:
                    states.append(witness(decoder, i, answer, packet, settings))
                    records.append({"view": group, "id": case["id"], "kind": "native", "length": len(states[-1][0])})
            print("math", group, lo + len(packet), len(states), flush=True)
    return records, states, raw


@torch.inference_mode()
def capture(plan, domain, gpu):
    receipt = REPORT / f"{domain}_capture.json"
    if receipt.exists():
        stored = READ(receipt)
        verify(LOCK, stored["protocol_sha256"])
        verify(stored["states"], stored["states_sha256"])
        return
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    settings = plan[domain]
    lease = math_cases.capture.public.public_math.evaluation.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as card:
        fcntl.flock(card, fcntl.LOCK_EX)
        model, tokenizer = load_source(plan, device)
        seen = []
        with decoder_layer_rope(), model.lm_head.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
            dec = trace.NativeTrajectoryCapture(model, settings["batch"], settings["shape"],
                                                 torch.empty(0, dtype=torch.long, device=device), seen)
            method = {"code": capture_code, "math": capture_math}[domain]
            records, states, observed = method(model, tokenizer, plan, dec, settings)
    if not states:
        raise ValueError("No verified paths were recovered for the exact compact source")
    states_path = WORK / f"{domain}.safetensors"
    save_file({k: torch.cat(xs) for k, xs in zip(("hidden", "native", "target"), zip(*states), strict=True)},
              str(states_path), metadata={"protocol_sha256": sha(LOCK)})
    states_path.chmod(0o600)
    score_path = WORK / f"{domain}_source_replay.json"
    SAVE(score_path, observed)
    write_json(receipt, {"protocol_sha256": sha(LOCK), "paths": records, "states": str(states_path),
                         "states_sha256": sha(states_path), "source_replay": str(score_path),
                         "source_replay_sha256": sha(score_path)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", *DOMAINS))
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    contract = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    else:
        if args.gpu is None:
            cli.error("Pass the GPU assigned to the captured domain")
        capture(contract, args.stage, args.gpu)
