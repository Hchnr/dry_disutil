"""Compare complete-teacher likelihoods on the same verified pupil histories."""

import argparse
from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_sorting_signature_paths as current
from scripts.ifeval_run import sha, write_json


suite, study, candidate = current.suite, current.study, current.candidate


class Replay(LogitsProcessor):
    def __init__(self, width, local):
        self.width = width
        self.local = local
        self.last = {}

    def __call__(self, ids, scores):
        step = ids.shape[1] - self.width
        for lane, items in self.local.items():
            if step == items["step"]:
                if ids[lane, self.width:].tolist() != items["history"]:
                    raise ValueError("Teacher replay did not receive the exact pupil history")
                row = scores[lane].float()
                target = items["target"]
                order = row.argsort(descending=True, stable=True)
                self.last[lane] = dict(
                    target=target, winner=int(order[0]), rank=int((order == target).nonzero()[0]) + 1,
                    gap=float(row[order[0]] - row[target]), pupil_rival=int(items["original"]),
                    pupil_rival_margin=float(row[items["original"]] - row[target]),
                )
            elif step < items["step"]:
                token = items["history"][step]
                value = scores[lane, token].clone()
                scores[lane].fill_(-torch.inf)
                scores[lane, token] = value
        return scores


@torch.inference_mode()
def run(role, gpu):
    plan, rules = study.freeze(), suite.freeze()
    saved = study.leases.pinned(candidate.LOCK)
    cases = study.READ(Path(rules["source"]))
    results = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        model, tok = study.open_role(plan, role, device)
        with olmo_layer_rope(model):
            for shape in rules["batch"]:
                selected = {r["id"]: r for r in saved["paths"][str(shape)]}
                got = {}
                for start in range(0, len(cases), shape):
                    group = cases[start:start + shape]
                    local = {lane: selected[q["id"]] for lane, q in enumerate(group) if q["id"] in selected}
                    if not local:
                        continue
                    pad = model.config.pad_token_id
                    width = max(len(q["input_ids"]) for q in group)
                    ids = torch.tensor([[pad] * (width - len(q["input_ids"])) + q["input_ids"] for q in group],
                                       device=device)
                    mask = torch.tensor([[0] * (width - len(q["input_ids"])) + [1] * len(q["input_ids"]) for q in group],
                                        device=device)
                    steps = max(p["step"] for p in local.values()) + 1
                    config = GenerationConfig(max_new_tokens=steps, do_sample=False, pad_token_id=pad,
                                              eos_token_id=plan["stops"], use_cache=True)
                    replay = Replay(width, local)
                    model.generate(input_ids=ids, attention_mask=mask, generation_config=config,
                                   logits_processor=[replay])
                    if set(replay.last) != set(local):
                        raise ValueError("A matched teacher decision was not observed")
                    for lane, scores in replay.last.items():
                        identifier = group[lane]["id"]
                        got[identifier] = scores | {"pupil_gap": selected[identifier]["target_margin"]}
                results[str(shape)] = got
                print(role, shape, [(key, r["rank"], r["gap"], r["pupil_gap"]) for key, r in got.items()], flush=True)
    output = suite.REPORT / f"{role}_same_history.json"
    refs = (candidate.LOCK, suite.LOCK, study.LOCK, Path(__file__))
    write_json(output, {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "shapes": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=study.ROLES)
    parser.add_argument("--gpu", type=int, default=7)
    args = parser.parse_args()
    run(args.role, args.gpu)
