"""Run the reserved APPS fit extension with strict native one-token support."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_fusion_branch_transport as forks
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT.with_name("branch_transport_extension")
WORK = trial.WORK.with_name("olmo31_fusion_branch_transport_extension")
LOCK, SUPPORT = REPORT / "protocol.json", REPORT / "support.json"
DATA = trial.EXPANSION / "cohorts.json"
DATA_SHA = "85447199584411b2d1a2e38b76cbe26cfe929559f896071dd83cb2fcef03aca0"
ROLES = ("fusion", "code")
GPU = {"fusion": "cuda:2", "code": "cuda:0"}
read = trial.previous.read


def log_path(role):
    return WORK / f"{role}.json"


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    if any(log_path(role).exists() for role in ROLES) or SUPPORT.exists():
        raise ValueError("Existing outcomes precede the extension protocol lock")
    verify(DATA, DATA_SHA)
    old = trial.checked()
    old_seed, old_fit = trial.split_plan("seed"), trial.split_plan("fit")
    codes = read(DATA)
    if tuple(len(codes[k]) for k in ("fit", "dev", "blind")) != (384, 64, 96):
        raise ValueError("Expected the exact expansion count")
    if [r["id"] for r in codes["fit"][:192]] != old_fit["id"]:
        raise ValueError("The first 192 fit tasks differ from the previous experiment")
    eligible = codes["fit"][192:384]
    # The dev/blind metadata is used only to prove isolation, never read as generated outcomes.
    for field in ("id", "prompt_sha256"):
        blocked = set(old_seed[field]) | set(old_fit[field])
        blocked |= {r[field] for r in codes["dev"] + codes["blind"]}
        exposed = {r[field] for r in eligible}
        if len(exposed) != 192 or blocked.intersection(exposed):
            raise ValueError(f"Extension overlaps a reserved split or repeats {field}")
    if Path(old["models"]["code"]["path"]).name != "olmo-code31" or not old["models"]["fusion"][
        "path"
    ].endswith("/fixed_masked"):
        raise ValueError("Expected the exact Code 3.1 and original fixed-column full fusion")
    tok = Tokenizer.from_file(old["tokenizer"])
    for c in eligible:
        fingerprint = hashlib.sha256(c["prompt"].encode()).hexdigest()
        if fingerprint != c["prompt_sha256"] or check(c["reference"], c["tests"]) != "pass":
            raise ValueError(f"The extension reference failed revalidation: {c['id']}")
        if len(tok.encode(c["prompt"], add_special_tokens=False).ids) + old["new_tokens"] > old["context"]:
            raise ValueError(f"Original context/continuation limits exceeded: {c['id']}")
    files = (
        Path(__file__),
        DATA,
        trial.LOCK,
        trial.split_lock("seed"),
        trial.split_lock("fit"),
        Path(trial.__file__),
        Path(trial.previous.__file__),
        Path(native.__file__),
        Path(forks.__file__),
        Path("scripts/compression_nll.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"),
        Path("scripts/math_rollout_transfer.py"),
        *(
            Path(spec["path"]) / n
            for spec in old["models"].values()
            for n in ("tokenizer.json", "config.json")
        ),
    )
    p = {
        "sources": {str(f): sha(f) for f in sorted(set(files))},
        "previous_protocol_sha256": sha(trial.LOCK),
        "source_slice_zero_based": [192, 384],
        "ids": [r["id"] for r in eligible],
        "row_prompt_hashes": {r["id"]: r["prompt_sha256"] for r in eligible},
        **{k: old[k] for k in ("models", "tokenizer", "stops", "batch", "context", "new_tokens", "files")},
        "gpu": GPU,
        "first_difference_limit": old["design"]["first_difference_limit"],
        "strict_rule": "Code3.1 passes and full fixed fusion fails their same native task. Earliest unequal emitted "
        "token exists on both trajectories, index <96. On original full fusion force one Code3.1 token "
        "after the exact common prefix or force its own control token. Strict support requires the own "
        "full emitted tokens and finish to match the original failure, Code-forced to execute successfully, "
        "its forced prefix alone not to pass, and the original whole-queue native replay target to match "
        "all original emitted tokens and finish. Read the original graph/pre-fill head tensors at that "
        "position and require B12 head re-computation to match them bit-for-bit. Do not edit weights or fit.",
        "artifact_schema": "Baselines preserve id/tokens/verdict/finish. Strict support shapes are BF16 hidden [4096] "
        "and full BF16 logits [vocab], two keys per 64-hex feature identifier. Any invalid native replay "
        "is logged without a support tensor. No development/official/older fit outcomes select tasks.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("extension frozen", sha(LOCK), len(eligible), flush=True)
    return p


def entries(plan, tokenizer):
    a, b = plan["source_slice_zero_based"]
    selected = read(DATA)["fit"][a:b]
    if [r["id"] for r in selected] != plan["ids"]:
        raise ValueError("The exact frozen source slice or order changed")
    return [
        (r, tokenizer.encode(r["prompt"], add_special_tokens=False).ids, plan["new_tokens"]) for r in selected
    ]


def results(plan, role):
    p = read(log_path(role))
    verify(LOCK, p["protocol_sha256"])
    if p["shards"] != plan["models"][role]["shards"] or Counter(r["id"] for r in p["rows"]) != Counter(
        plan["ids"]
    ):
        raise ValueError(f"Wrong checkpoint or mismatched ID coverage for {role}")
    return p


@torch.inference_mode()
def run(role, device):
    p = freeze()
    if device != p["gpu"][role]:
        raise ValueError(f"Wrong leased device for {role}")
    if log_path(role).exists():
        results(p, role)
        return
    start = monotonic()
    tokenizer = Tokenizer.from_file(p["tokenizer"])
    items = entries(p, tokenizer)
    model = trial.model_for(p, role, device)
    rows = trial.previous.generate(model, p, tokenizer, items, f"extension {role}")
    if Counter(row["id"] for row in rows) != Counter(p["ids"]):
        raise ValueError("Unpaired extension row coverage")
    write_json(
        log_path(role),
        {
            "protocol_sha256": sha(LOCK),
            "shards": p["models"][role]["shards"],
            "device": device,
            "elapsed_seconds_with_load": monotonic() - start,
            "prompt_tokens": sum(len(x) for _, x, _ in items),
            "generated_tokens": sum(len(x["tokens"]) for x in rows),
            "rows": rows,
        },
    )
    print("sealed baseline", role, sha(log_path(role)), dict(Counter(r["verdict"] for r in rows)), flush=True)


def select(p, items, result):
    a, b = ({r["id"]: r for r in result[role]["rows"]} for role in ROLES)
    supported, excluded = [], []
    pairs = Counter()
    for case, prompt, _ in items:
        key = case["id"]
        own, code = a[key], b[key]
        outcome = own["verdict"] == "pass", code["verdict"] == "pass"
        pairs[str(outcome)] += 1
        if outcome != (False, True):
            continue
        first = forks.first_difference(own["tokens"], code["tokens"])
        if first is None or first >= p["first_difference_limit"]:
            excluded.append(
                {"id": key, "first_difference": first, "reason": "no emitted divergence before 96"}
            )
            continue
        supported.append(
            {
                "case": case,
                "prompt": prompt,
                "fusion": own["tokens"][: first + 1],
                "code": code["tokens"][: first + 1],
                "first": first,
            }
        )
    return a, supported, excluded, dict(pairs)


def native_tape(decoder, graph, model, p, tok, items, forks_to_check):
    indexed = {f["case"]["id"]: f for f in forks_to_check}
    prompts = {tuple(ids): case["id"] for case, ids, _ in items}
    if len(prompts) != len(items):
        raise ValueError("Duplicate encoded extension prompts")
    states, slots, tape = {}, {}, []
    head = model.lm_head
    orig_prefill, orig_step = decoder.prefill, decoder.step
    calls = Counter()

    def bits(t):
        return t.view(torch.int16)

    def store(name, hidden_batch, scores_batch, row, slot, metadata):
        new = head(hidden_batch)[row]
        before = scores_batch[row]
        hidden, logits = hidden_batch[row].cpu().clone(), before.cpu().clone()
        if logits.dtype != torch.bfloat16 or hidden.dtype != torch.bfloat16:
            raise ValueError("Non-native BF16 head data")
        states[name] = {
            "hidden": hidden.contiguous(),
            "logits": logits.contiguous(),
            "site": metadata
            | {
                "slot": slot,
                "head_batch": len(hidden_batch),
                "native_prediction": int(before.argmax()),
                "same_shape_head_bitwise_exact": torch.equal(bits(new), bits(before)),
            },
        }

    def prefill(seqs, active_slots):
        calls["prefill"] += 1
        targets = []
        for row, (sequence, slot) in enumerate(zip(seqs, active_slots, strict=True)):
            name = prompts[tuple(sequence)]
            slots[slot] = name
            if name in indexed and indexed[name]["first"] == 0 and name not in states:
                targets.append((row, slot, name))
        if not targets:
            return orig_prefill(seqs, active_slots)
        capture = []
        handle = head.register_forward_pre_hook(lambda _m, args: capture.append(args[0]))
        try:
            logits = orig_prefill(seqs, active_slots)
        finally:
            handle.remove()
        if len(capture) != 1:
            raise ValueError("Missing direct native prefill head input")
        for row, slot, name in targets:
            store(
                name,
                capture[0],
                logits,
                row,
                slot,
                {"mode": "native_prefill", "prefill_call": calls["prefill"]},
            )
        return logits

    def step(tokens, lengths):
        calls["graph_step"] += 1
        out = orig_step(tokens, lengths)
        for slot, name in slots.items():
            if name not in indexed or name in states:
                continue
            first = indexed[name]["first"]
            if first > 0 and lengths[slot] == len(indexed[name]["prompt"]) + first - 1:
                store(
                    name,
                    graph["input"],
                    graph["logits"],
                    slot,
                    slot,
                    {
                        "mode": "native_graph",
                        "graph_step": calls["graph_step"],
                        "cache_length": lengths[slot],
                        "previous_token": tokens[slot],
                    },
                )
                if states[name]["site"]["native_prediction"] != out[slot]:
                    raise ValueError("A saved native graph row does not produce this actual step")
        return out

    witness = trial.previous.WitnessTokenizer(tok)
    with patch.object(decoder, "prefill", prefill), patch.object(decoder, "step", step):
        for case, text, count, finish in decoder.generate(items, p["stops"], witness, lambda _c, _t: False):
            ids = list(witness.ids)
            if len(ids) != count:
                raise ValueError("Runtime token witness count differs")
            tape.append(
                {
                    "id": case["id"],
                    "tokens": ids,
                    "finish": finish,
                    "verdict": trial.previous.verdict(case, text),
                }
            )
            if len(tape) % 32 == 0:
                print("extension native tape", len(tape), len(items), flush=True)
    if Counter(r["id"] for r in tape) != Counter(p["ids"]):
        raise ValueError("Native re-run does not cover the frozen extension")
    return tape, states, dict(calls)


def tensor_hash(t):
    return hashlib.sha256(t.view(torch.int16).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def support(device):
    p = freeze()
    if device != p["gpu"]["fusion"]:
        raise ValueError("Support capture must use the original fusion lease")
    if SUPPORT.exists():
        verify(LOCK, read(SUPPORT)["protocol_sha256"])
        return
    start = monotonic()
    tok = Tokenizer.from_file(p["tokenizer"])
    items = entries(p, tok)
    both = {role: results(p, role) for role in ROLES}
    baseline, eligible, omitted, pairs = select(p, items, both)
    print("extension baselines aligned", pairs, "eligible", len(eligible), flush=True)
    base_sha = {r: sha(log_path(r)) for r in ROLES}
    evidence = {
        "protocol_sha256": sha(LOCK),
        "raw_sha256": base_sha,
        "baseline_pass_patterns": pairs,
        "baseline_cost": {
            r: {k: x[k] for k in ("prompt_tokens", "generated_tokens")} for r, x in both.items()
        },
        "excluded_code_only": omitted,
        "eligible": len(eligible),
        "proof": "strict original native token replay",
    }
    if not eligible:
        write_json(SUPPORT, evidence | {"native_replay_executed": False, "strict_support": 0, "rows": []})
        return
    model = trial.model_for(p, "fusion", device)
    with decoder_layer_rope():
        decoder, graph = native.graph_decoder(model, p)
        tape, saved, calls = native_tape(decoder, graph, model, p, tok, items, eligible)
        own = forks.continuation(decoder, p, tok, eligible, "fusion")
        code = forks.continuation(decoder, p, tok, eligible, "code")
    replay = {r["id"]: r for r in tape}
    fields = ("tokens", "finish", "verdict")
    mismatches = {k: [r["id"] for r in tape if r[k] != baseline[r["id"]][k]] for k in fields}
    captured, support_tensors = [], {}
    weight_hash = p["models"]["fusion"]["shards"]["model.safetensors"]
    for f in eligible:
        name, i = f["case"]["id"], f["first"]
        a, b = own[name], code[name]
        target = saved.get(name)
        old, donor = f["fusion"][-1], f["code"][-1]
        native_exact = all(name not in mismatches[k] for k in fields)
        control_exact = all(a[k] == baseline[name][k] for k in fields)
        recorded = {
            "id": name,
            "zero_based_native_position": i,
            "fusion_token": old,
            "code_token": donor,
            "native_original_full_exact": native_exact,
            "forced_own_exact": control_exact,
            "forced_own_verdict": a["verdict"],
            "forced_code_verdict": b["verdict"],
            "forced_prefix_only_verdict": b["prefix_verdict"],
            "forced_own_finish": a["finish"],
            "forced_code_finish": b["finish"],
            "forced_own_tokens": a["tokens"],
            "forced_code_tokens": b["tokens"],
            "native_tape_token_count": len(replay[name]["tokens"]),
        }
        ok = (
            native_exact
            and control_exact
            and a["verdict"] != "pass"
            and b["verdict"] == "pass"
            and b["prefix_verdict"] != "pass"
            and target is not None
            and target["site"]["native_prediction"] == old
            and target["site"]["same_shape_head_bitwise_exact"]
        )
        recorded["strict_supported"] = ok
        if target is not None:
            recorded["native_site"] = target["site"]
            recorded["native_logits_summary"] = native.state_stats(target["logits"], old, donor)
        if ok:
            key = hashlib.sha256(f"{sha(LOCK)}/{weight_hash}/{name}/{i}".encode()).hexdigest()
            hidden_key, logits_key = f"{key}.hidden", f"{key}.logits"
            support_tensors[hidden_key] = target["hidden"]
            support_tensors[logits_key] = target["logits"]
            recorded |= {
                "feature_key": key,
                "tensor_sha256": {k: tensor_hash(support_tensors[k]) for k in (hidden_key, logits_key)},
            }
        captured.append(recorded)
    tape_path = WORK / "support.safetensors"
    partial = tape_path.with_suffix(".pending")
    save_file(support_tensors, partial)
    partial.replace(tape_path)
    write_json(
        SUPPORT,
        evidence
        | {
            "native_replay_executed": True,
            "replayed_cases": len(tape),
            "original_order_exact": [r["id"] for r in tape] == [r["id"] for r in both["fusion"]["rows"]],
            "native_replay_mismatches": mismatches,
            "native_replay_trace_sha256": native.trace_fingerprint(tape),
            "original_trace_sha256": native.trace_fingerprint(both["fusion"]["rows"]),
            "native_replay_generated_tokens": sum(len(r["tokens"]) for r in tape),
            "replay_counts": calls,
            "support_tensors": str(tape_path),
            "support_tensors_sha256": sha(tape_path),
            "strict_support": sum(r["strict_supported"] for r in captured),
            "rows": captured,
            "forced_prompt_tokens": 2 * sum(len(f["prompt"]) + len(f["code"]) for f in eligible),
            "forced_new_tokens": sum(
                len(r["tokens"]) - r["forced_input_tokens"] for g in (own, code) for r in g.values()
            ),
            "elapsed_seconds_with_load": monotonic() - start,
        },
    )
    print(
        "sealed extension support",
        sha(SUPPORT),
        [(r["id"], r["strict_supported"]) for r in captured],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze")
    baseline = actions.add_parser("run")
    baseline.add_argument("role", choices=ROLES)
    baseline.add_argument("device")
    actions.add_parser("support").add_argument("device")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        run(args.role, args.device)
    else:
        support(args.device)
