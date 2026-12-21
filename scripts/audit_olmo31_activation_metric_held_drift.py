"""Compare activation-metric writebacks on identical held MBPP histories."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_sorting_readout_held_drift as drift
from scripts import eval_olmo31_sorting_activation_guard as code
from scripts.ifeval_run import sha, write_json

study = code.study
OUT = code.REPORT / "held_activation_drift.json"


def compare_batch(model, cohort, histories, matrices, states, norm):
    ids, mask, position, i, j = drift.batch_inputs(histories, cohort, model.device, model.config.pad_token_id)
    hidden = model.model(input_ids=ids, attention_mask=mask, position_ids=position, use_cache=False)
    native = hidden.last_hidden_state[i, j]
    original = model.model.norm(states["skip"] + norm(states["down"]))[i, j]
    exact = int((native == original).all(1).sum())
    scores = model.lm_head(native).float()
    top = scores.topk(2).values
    gaps = (top[:, 0] - top[:, 1]).cpu().numpy()
    probabilities = scores.double().softmax(1)
    baseline = linear(states["z"], model.model.layers[-1].mlp.down_proj.weight)
    outcome = {}
    for role, matrix in matrices.items():
        shift = linear(states["z"], matrix).float() - baseline.float()
        moved = (states["down"].float() + shift).to(torch.bfloat16)
        h = model.model.norm(states["skip"] + norm(moved))[i, j]
        rebased = (native.float() + (h.float() - original.float())).to(torch.bfloat16)
        outcome[role] = drift.digest(probabilities, scores, model.lm_head(rebased).float())
    rows = i.cpu().numpy()
    records, native_matches = [], 0
    for lane, ordinal, winner in zip(rows, position[i, j].tolist(), scores.argmax(1).tolist(), strict=True):
        token = ordinal + 1 - len(cohort[lane]["input_ids"])
        native_matches += int(winner == histories[lane]["tokens"][token])
    for lane, task in enumerate(cohort):
        selected = rows == lane
        records.append({"id": task["id"], "gaps": gaps[selected].tolist(),
                        "arms": {r: {"kl": kl[selected].tolist(), "flips": f[selected].tolist()}
                                 for r, (kl, f) in outcome.items()}})
    return records, exact, native_matches


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    history_path = code.REPORT / "fixed_masked_fresh.json"
    history = study.leases.pinned(history_path)["rows"]["whole"]
    cases = study.READ(Path(code.freeze()["fresh"]))
    if [q["id"] for q in cases] != [q["id"] for q in history]:
        raise ValueError("Fixed histories and held tasks have different identities")
    prior_arm = code.onset_eval.fit.ROLE
    arms = (prior_arm, *code.fit.ARMS)
    records, exact, native_matches = [], 0, 0
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(code.plans("fixed_masked"), "fixed_masked", device)
        layer = model.model.layers[-1]
        name = f"model.layers.{model.config.num_hidden_layers - 1}.mlp.down_proj.weight"
        matrices = {role: drift.checkpoint_matrix(code.plans(role)["models"][role], name, device) for role in arms}
        states = {}

        def capture_skip(_, args):
            states["skip"] = args[0]

        def capture_down(_, args, out):
            states.update(z=args[0], down=out)

        hooks = [layer.mlp.register_forward_pre_hook(capture_skip), layer.mlp.down_proj.register_forward_hook(capture_down)]
        try:
            with olmo_layer_rope(model):
                for i in range(0, len(cases), 4):
                    data, rec, native = compare_batch(
                        model, cases[i:i + 4], history[i:i + 4], matrices, states, layer.post_feedforward_layernorm
                    )
                    exact += rec
                    native_matches += native
                    records.extend(data)
        finally:
            for hook in hooks:
                hook.remove()
    gaps = np.concatenate([q["gaps"] for q in records])
    summary = {}
    for label, chosen in (("all", np.ones(len(gaps), dtype=bool)), ("gap_le_025", gaps <= .25)):
        summary[label] = {"n": int(chosen.sum()), "arms": {}}
        for arm in arms:
            kl = np.concatenate([q["arms"][arm]["kl"] for q in records])[chosen]
            flips = np.concatenate([q["arms"][arm]["flips"] for q in records])[chosen]
            summary[label]["arms"][arm] = {"mean_kl": float(kl.mean()) if len(kl) else None,
                                          "top1_flips": int(flips.sum())}
    refs = (Path(__file__), code.LOCK, history_path, code.onset_eval.fit.OUT,
            *(code.REPORT / f"{arm}.json" for arm in code.fit.ARMS))
    record = {"pins": {str(p): sha(p) for p in refs}, "gpu": gpu, "positions": len(gaps),
              "reconstruction_exact": exact, "cached_winner_matches": native_matches, "cases": records,
              "summary": summary,
              "scope": "Teacher-forced no-cache batches sample up to ten positions per natural fixed-fusion "
                       "history. Numerical reconstruction and original cached argmax agreement are separate checks."}
    write_json(OUT, record)
    print(summary, flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    run(parser.parse_args().gpu)
