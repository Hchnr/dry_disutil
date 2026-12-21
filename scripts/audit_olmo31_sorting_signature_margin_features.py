"""Re-evaluate matching signatures in late MLP and output coordinates."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_sorting_signature_teacher_path as teacher
from scripts import certify_olmo31_sorting_signature_margin as dual
from scripts.ifeval_run import sha, write_json


suite, study, candidate = teacher.suite, teacher.study, teacher.candidate
REPORT = suite.REPORT / "margin_support_features.json"


def locate():
    plan = suite.freeze()
    source = study.READ(Path(plan["source"]))
    design = study.leases.pinned(candidate.LOCK)
    entries = study.leases.pinned(dual.REPORT)["result"]["with_cached_guards"]["last_certificate"]
    opposed = [(a, b) for a in entries for b in entries if a["label"] == "signature_change"
               and a["winner"] == b["loser"] and a["loser"] == b["winner"]]
    wanted = {r["position"]: r for pair in opposed for r in pair}
    index = {q["id"]: i for i, q in enumerate(source)}
    offset = study.leases.pinned(candidate.guard.REPORT / "fit_activations.json")["positions"]
    refs = [dual.REPORT, suite.LOCK, candidate.LOCK]
    found = {}
    for batch in design["batch_shapes"]:
        path = suite.REPORT / f"fixed_masked_source_b{batch}.json"
        refs.append(path)
        baseline = study.leases.pinned(path)["rows"]
        rows = [r for r in baseline if r["strict"]] + design["paths"][str(batch)]
        for r in rows:
            end = offset + len(r["tokens"])
            for pos, a in wanted.items():
                if offset <= pos < end:
                    step = pos - offset
                    group = (index[r["id"]] // batch) * batch
                    spec = {"step": step, "history": r["tokens"][:step], "target": a["winner"],
                            "original": a["loser"], "id": r["id"], "batch": batch, "rhs": a["rhs"]}
                    found[pos] = spec, index[r["id"]] - group, source[group:group + batch]
            offset = end
    if set(found) != set(wanted):
        raise ValueError("A matched signature support position was missing")
    return found, [(a["position"], b["position"]) for a, b in opposed], refs


@torch.inference_mode()
def run(gpu):
    found, pairs, refs = locate()
    plan = study.freeze()
    (native, _, _, _), extras = candidate.observed_rows(study.leases.pinned(candidate.LOCK))
    values, metadata = {}, {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(plan, "fixed_masked", device)
        block = model.model.layers[-1]
        tensors = {}
        modules = {"post_rms": model.lm_head, "pre_rms": model.model.norm,
                   "swiglu": block.mlp.down_proj, "mlp_input": block.mlp}
        hooks = []
        for name, module in modules.items():
            def capture(_, args, key=name):
                tensors[key] = args[0][:, -1, :].detach().clone()
            hooks.append(module.register_forward_pre_hook(capture))
        pad = model.config.pad_token_id
        try:
            with olmo_layer_rope(model):
                for position, (r, lane, cohort) in found.items():
                    width = max(len(q["input_ids"]) for q in cohort)
                    ids = [[pad] * (width - len(q["input_ids"])) + q["input_ids"] for q in cohort]
                    mask = [[0] * (width - len(q["input_ids"])) + [1] * len(q["input_ids"]) for q in cohort]
                    replay = teacher.Replay(width, {lane: r})
                    config = GenerationConfig(max_new_tokens=r["step"] + 1, do_sample=False,
                                              pad_token_id=pad, eos_token_id=plan["stops"], use_cache=True)
                    model.generate(input_ids=torch.tensor(ids, device=device),
                                   attention_mask=torch.tensor(mask, device=device),
                                   generation_config=config, logits_processor=[replay])
                    value = {name: tensor[lane].float().cpu().numpy() for name, tensor in tensors.items()}
                    if not np.array_equal(value["post_rms"], native[position]):
                        raise ValueError(f"BF16 feature A/A failed at {position}")
                    if replay.last[lane]["pupil_rival_margin"] != r["rhs"]:
                        raise ValueError(f"Native margin A/A failed at {position}")
                    values[position] = value
                    metadata[position] = {key: data for key, data in r.items() if key != "history"}
        finally:
            for handle in hooks:
                handle.remove()
    results = []
    for a, b in pairs:
        cos = {}
        for feature in modules:
            x, y = values[a][feature].astype(np.float64), values[b][feature].astype(np.float64)
            cos[feature] = -float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
        results.append({"positive": a, "protect": b, "signed_cosines": cos})
    archive = suite.WORK / "margin_support_features.npz"
    np.savez(archive, **{f"{index}_{key}": data for index, table in values.items() for key, data in table.items()})
    refs = (Path(__file__), *refs, *extras, archive)
    payload = {"pins": {str(p): sha(p) for p in refs}, "positions": metadata, "pairs": results,
               "gpu": gpu, "scope": "The small set of already-known opposing signature actions that support "
                                    "the lower bound. No new cases, no modification of model weights."}
    write_json(REPORT, payload)
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
