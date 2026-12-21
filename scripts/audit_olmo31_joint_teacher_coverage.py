"""Measure sparse head flips along the already-scored native reference trajectories."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import eval_olmo31_joint_teacher_target_rows as outcome
from scripts import fit_olmo31_joint_teacher_target_rows as fit
from scripts.ifeval_run import sha, verify, write_json

LOCK = fit.REPORT / "coverage_protocol.json"
OUT = fit.REPORT / "coverage.json"
VARIANTS = ("transport", "control")


def freeze():
    if LOCK.exists():
        plan = fit.read(LOCK)
        for name, checksum in plan["files"].items():
            verify(Path(name), checksum)
        return plan
    fit.checked()
    scores = fit.REPORT / "blind_scores.json"
    metrics = fit.read(scores)
    verify(fit.LOCK, metrics["protocol_sha256"])
    verify(fit.RECEIPT, metrics["export_sha256"])
    verify(trial.split_lock("blind"), metrics["split_sha256"])
    for role, digest in metrics["raw_sha256"].items():
        verify(outcome.result_path(role), digest)
    sources = (Path(__file__), Path(native.__file__), fit.LOCK, fit.RECEIPT, scores,
               trial.split_lock("blind"), *(outcome.result_path(role) for role in outcome.ROLES))
    plan = {
        "files": {str(path): sha(path) for path in sources},
        "scope": "Diagnostic after the single sealed blind comparison. The reference visits only the "
                 "unaltered fusion trajectory. Evaluate unchanged, target and control physical BF16 "
                 "heads at that same hidden state. A counterfactual is interpreted only up to its first flip.",
    }
    write_json(LOCK, plan)
    return plan


def load_heads(p, device):
    heads = {}
    for role in VARIANTS:
        identity = outcome.spec(p, role)
        path = Path(identity["path"]) / "model.safetensors"
        verify(path, identity["shards"][path.name])
        with safe_open(path, framework="pt", device="cpu") as handle:
            heads[role] = handle.get_tensor("lm_head.weight").to(device)
    return heads


@torch.inference_mode()
def run(device):
    freeze()
    if OUT.exists():
        raise FileExistsError(OUT)
    p = trial.checked()
    heads = load_heads(p, device)
    model = trial.model_for(p, "fusion", device)
    original = model.lm_head.weight
    candidate_rows = fit.read(fit.RECEIPT)["physical_output_rows"]
    ids = torch.tensor(candidate_rows, device=device)
    unchanged = torch.ones(len(original), device=device, dtype=torch.bool)
    unchanged[ids] = False
    if not all(torch.equal(head[unchanged], original[unchanged]) for head in heads.values()):
        raise ValueError("A supposedly localized physical head changes unregistered rows")
    del unchanged
    tokenizer = Tokenizer.from_file(p["tokenizer"])
    cases = trial.items(p, "blind", tokenizer)
    prompts = {tuple(seq): (case["id"], len(seq)) for case, seq, _ in cases}
    if len(prompts) != len(cases):
        raise ValueError("The evaluation requires unique tokenized prompts")
    active, events, floor = {}, {}, {}
    counts = {variant: 0 for variant in VARIANTS}
    replay = []
    with decoder_layer_rope():
        decoder, bound = native.graph_decoder(model, p)
        original_prefill, original_step = decoder.prefill, decoder.step

        def inspect(hidden, logits, slots, positions):
            top = logits.argmax(dim=1)
            limit = logits.gather(1, top[:, None]).float()
            near = (limit - logits[:, ids].float()).min(dim=1).values
            all_top = [top]
            deltas = []
            for role in VARIANTS:
                revised = F.linear(hidden, heads[role])
                all_top.append(revised.argmax(dim=1))
                deltas.append((revised[:, ids].float() - logits[:, ids].float()).abs().max(dim=1).values)
            records = torch.stack([near, *deltas, *all_top], dim=1).tolist()
            for i, (slot, pos) in enumerate(zip(slots, positions, strict=True)):
                if pos < 0 or slot not in active:
                    continue
                key = active[slot][0]
                distance, patch_delta, sham_delta, previous, patched, control = records[i]
                floor[key] = min(floor.get(key, float("inf")), distance)
                for role, choice, movement in zip(VARIANTS, (patched, control), (patch_delta, sham_delta), strict=True):
                    if previous != choice:
                        counts[role] += 1
                        events.setdefault(role, {}).setdefault(key, {
                            "first_reference_position": pos, "original": int(previous), "counterfactual": int(choice),
                            "min_target_logit_gap": distance, "max_target_logit_change": movement,
                        })

        def prefill(sequences, slots):
            for slot, tokens in zip(slots, sequences, strict=True):
                active[slot] = prompts[tuple(tokens)]
            inputs = []
            hook = model.lm_head.register_forward_pre_hook(lambda _module, values: inputs.append(values[0]))
            try:
                logits = original_prefill(sequences, slots)
            finally:
                hook.remove()
            inspect(inputs[0], logits, slots, [0] * len(slots))
            return logits

        def step(tokens, lengths):
            choices = original_step(tokens, lengths)
            slots = list(range(p["batch"]))
            positions = [length - active[slot][1] + 1 if length and slot in active else -1
                         for slot, length in enumerate(lengths)]
            inspect(bound["input"], bound["logits"], slots, positions)
            return choices

        witness = trial.previous.WitnessTokenizer(tokenizer)
        with patch.object(decoder, "prefill", prefill), patch.object(decoder, "step", step):
            for case, text, _, finish in decoder.generate(cases, p["stops"], witness, lambda _case, _text: False):
                replay.append({"id": case["id"], "tokens": list(witness.ids), "finish": finish,
                               "verdict": trial.previous.verdict(case, text)})
                if len(replay) % 16 == 0:
                    print("sealed-blind native margin audit", len(replay), len(cases), flush=True)
    expected = fit.read(outcome.result_path("fusion"))["rows"]
    if replay != expected:
        raise ValueError("The anchor could not reproduce the entire sealed blind trajectory")
    if set(floor) != {case["id"] for case, _, _ in cases}:
        raise ValueError("Incomplete prefix coverage")
    result = {
        "protocol_sha256": sha(LOCK), "exact_fusion_rows": len(replay), "target_rows": candidate_rows,
        "counterfactual_positions_by_role": counts, "first_event_by_case": events,
        "min_original_target_gap_by_case": floor, "anchored_generated_tokens": sum(len(row["tokens"]) for row in replay),
        "limitation": "The token comparisons use the reference hidden states before any alternative trajectory evolves.",
    }
    write_json(OUT, result)
    print("Coverage", counts, {role: len(rows) for role, rows in events.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    run(parser.parse_args().device)
