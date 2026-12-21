"""Compare the physical gate and down writes on identical prospective histories."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear, silu

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_sorting_readout_held_drift as drift
from scripts import eval_olmo31_sorting_gate_rounding as eval_gate
from scripts.ifeval_run import sha, write_json

original, fit, study = eval_gate.original, eval_gate.fit, eval_gate.study
OUT = eval_gate.REPORT / "same_history_gate_and_down.json"


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    registration = eval_gate.freeze()["registry"]
    program_path = Path(registration["prospective"])
    records = study.READ(program_path)
    fixed_file = eval_gate.REPORT / "fixed_masked_prospective.json"
    fixed = study.leases.pinned(fixed_file)["rows"]["1"]
    if [q["id"] for q in records] != [q["id"] for q in fixed]:
        raise ValueError("Frozen histories do not match the prospective prompt registry")
    down_role = original.control.prior.fitted.previous.ROLE
    fitted = study.leases.pinned(fit.OUT)
    gate_ref = fitted["model"]
    former = original.plans(down_role)["models"][down_role]
    actual, reconstruction, native_winners = [], 0, 0
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(original.plans("fixed_masked"), "fixed_masked", device)
        block = model.model.layers[-1]
        old_down = block.mlp.down_proj.weight
        gate = drift.checkpoint_matrix(gate_ref, gate_ref["altered_tensors"][0], device)
        new_down = drift.checkpoint_matrix(former, former["altered_tensors"][0], device)
        memory = {}

        def save_input(_, args):
            memory["input"] = args[0]

        def save_down(_, args, value):
            memory.update(swiglu=args[0], down=value)

        hooks = [block.mlp.register_forward_pre_hook(save_input), block.mlp.down_proj.register_forward_hook(save_down)]
        try:
            with olmo_layer_rope(model):
                for k in range(0, len(records), 4):
                    cohort, histories = records[k:k + 4], fixed[k:k + 4]
                    tokens, padding, position, row, step = drift.batch_inputs(
                        histories, cohort, device, model.config.pad_token_id
                    )
                    native = model.model(input_ids=tokens, attention_mask=padding, position_ids=position,
                                         use_cache=False).last_hidden_state[row, step]
                    mlp_input = memory["input"]
                    raw_down = memory["down"]
                    original_hidden = model.model.norm(mlp_input + block.post_feedforward_layernorm(raw_down))[row, step]
                    reconstruction += int((native == original_hidden).all(1).sum())
                    logits = model.lm_head(native).float()
                    probabilities = logits.double().softmax(1)
                    lanes = row.cpu().numpy()
                    for i, time, top in zip(lanes, position[row, step].tolist(), logits.argmax(1).tolist(), strict=True):
                        index = time + 1 - len(cohort[i]["input_ids"])
                        native_winners += int(top == histories[i]["tokens"][index])
                    up = block.mlp.up_proj(mlp_input)
                    ref_gate = silu(block.mlp.gate_proj(mlp_input)) * up
                    replaced_gate = silu(linear(mlp_input, gate)) * up
                    fixed_swiglu = memory["swiglu"]
                    moved_swiglu = (fixed_swiglu.float() + (replaced_gate.float() - ref_gate.float())).to(torch.bfloat16)
                    direct_down = linear(fixed_swiglu, old_down)
                    arms = {fit.ROLE: linear(moved_swiglu, old_down),
                            down_role: linear(fixed_swiglu, new_down)}
                    measured = {}
                    for role, scores in arms.items():
                        edited_down = (raw_down.float() + (scores.float() - direct_down.float())).to(torch.bfloat16)
                        compat = model.model.norm(mlp_input + block.post_feedforward_layernorm(edited_down))[row, step]
                        rebased = (native.float() + (compat.float() - original_hidden.float())).to(torch.bfloat16)
                        measured[role] = drift.digest(probabilities, logits, model.lm_head(rebased).float())
                    for i, case in enumerate(cohort):
                        select = lanes == i
                        per_arm = {role: {"kl": kl[select].tolist(), "flips": int(flips[select].sum())}
                                   for role, (kl, flips) in measured.items()}
                        actual.append({"id": case["id"], "mode": case["mode"], "count": int(select.sum()),
                                       "outcomes": per_arm})
                    print("same history gate vs down", len(actual), "/", len(records), flush=True)
        finally:
            for hook in hooks:
                hook.remove()
    summary = {}
    for role in (fit.ROLE, down_role):
        values = [q["outcomes"][role] for q in actual]
        summary[role] = {"mean_kl_nats": float(np.mean([kl for q in values for kl in q["kl"]])),
                         "flips": sum(q["flips"] for q in values)}
    refs = (Path(__file__), eval_gate.LOCK, fixed_file, fit.OUT, original.control.prior.fitted.previous.PROOF)
    result = {"pins": {str(p): sha(p) for p in refs}, "gpu": gpu, "scope": "Held fixed-fusion trajectory "
              "teacher-forced into one no-cache prefill. Add the physical gate/up/down or down-only difference "
              "back to original BF16 states at the normal boundaries; report greedy cache agreement separately.",
              "cases": actual, "n": sum(q["count"] for q in actual), "reconstruction_exact": reconstruction,
              "cached_winner_matches": native_winners, "summary": summary}
    write_json(OUT, result)
    print(summary, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    run(parser.parse_args().gpu)
