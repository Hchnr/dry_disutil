"""Compare frozen sources after an identical fenced Python signature prefill."""

import argparse
import ast
import fcntl
from pathlib import Path
import re

from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts.ifeval_run import sha, verify, write_json


LOCK = panel.REPORT / "closed_body_protocol.json"
GPUS = {panel.BASE: 1, "math31": 2, "code31": 3, "think": 7}
ENDING = re.compile(r"(?:\n|^)```\s*(?:\n|$)")


def freeze(plan):
    if LOCK.exists():
        data = panel.prior.READ(LOCK)
        for path, digest in data["pins"].items():
            verify(Path(path), digest)
        return data
    receipts = [panel.REPORT / f"{role}_adapt.json" for role in panel.ROLES]
    for role, receipt in zip(panel.ROLES, receipts, strict=True):
        verify(panel.output_path(role, "adapt"), panel.prior.READ(receipt)["raw_sha256"])
    tokenizer = Tokenizer.from_file(str(Path(plan["baseline"]["path"]) / "tokenizer.json"))
    cases = []
    for q in plan["cases"]["adapt"]:
        heading = q["prompt"].split("\nRequired function signature: ", 1)[1].split("\n", 1)[0].strip("`")
        node, = ast.parse(heading + "\n    pass\n").body
        if not isinstance(node, ast.FunctionDef) or node.name != q["function"]:
            raise ValueError(f"The proposed prefill signature is invalid for {q['id']}")
        fragment = f"```python\n{heading}\n"
        prompt = q["prompt"] + "\n\n" + fragment
        cases.append(q | {"prompt": prompt, "input_ids": tokenizer.encode(prompt, add_special_tokens=False).ids,
                          "prefill": fragment})
    data = {"pins": {str(p): sha(p) for p in (Path(__file__), panel.LOCK, *receipts)}, "cases": cases,
            "cap": 384, "batch": plan["batch"], "stops": plan["stops"], "gpus": GPUS,
            "scope": "ADAPT-only follow-up after observing raw-prompt truncations. Same opening fence and "
                     "already-requested signature for every role. Passing requires all assertions plus a generated "
                     "closing fence or EOS. This condition is separate from raw-prompt natural-EOS scores."}
    write_json(LOCK, data)
    return data


class ClosedFence(StoppingCriteria):
    def __init__(self, tokenizer, width):
        self.tokenizer = tokenizer
        self.width = width

    def __call__(self, input_ids, scores, **kwargs):
        tail = input_ids[:, max(self.width, input_ids.shape[1]-10):].tolist()
        closed = [bool(ENDING.search(self.tokenizer.decode(r, skip_special_tokens=False))) for r in tail]
        return torch.tensor(closed, dtype=torch.bool, device=input_ids.device)


@torch.inference_mode()
def evaluate(plan, protocol, role, gpu):
    model, tokenizer = panel.open_role(plan, role, torch.device(f"cuda:{gpu}"))
    stop_ids = set(protocol["stops"])
    pad = model.config.pad_token_id
    settings = GenerationConfig(max_new_tokens=protocol["cap"], do_sample=False, pad_token_id=pad,
                                eos_token_id=sorted(stop_ids), use_cache=True)
    rows = []
    cases = protocol["cases"]
    with olmo_layer_rope(model):
        for start in range(0, len(cases), protocol["batch"]):
            part = cases[start:start+protocol["batch"]]
            ids = [q["input_ids"] for q in part]
            if any(tokenizer.encode(q["prompt"], add_special_tokens=False).ids != i
                   for q, i in zip(part, ids, strict=True)):
                raise ValueError(f"Role {role} changed the common prefill tokenization")
            width = max(map(len, ids))
            padded = [[pad]*(width-len(i)) + i for i in ids]
            mask = [[0]*(width-len(i)) + [1]*len(i) for i in ids]
            output = model.generate(input_ids=torch.tensor(padded, device=model.device),
                                    attention_mask=torch.tensor(mask, device=model.device),
                                    generation_config=settings,
                                    stopping_criteria=StoppingCriteriaList([ClosedFence(tokenizer, width)])).tolist()
            for q, before, result in zip(part, padded, output, strict=True):
                if before != result[:width]:
                    raise ValueError(f"Source teacher changed prefill on {q['id']}")
                suffix = result[width:]
                end = next((j for j, t in enumerate(suffix) if t in stop_ids or t == pad), None)
                ended = end is not None and suffix[end] in stop_ids
                text = tokenizer.decode(suffix[:end], skip_special_tokens=False)
                fence = ENDING.search(text)
                completion = q["prefill"] + (text[:fence.end()] if fence else text)
                good, detail = panel.prior.CORE.panel.program_score(q, completion)
                rows.append({"id": q["id"], "strict": good and (bool(fence) or ended), "correct": good,
                             "score": detail, "real_eos": ended, "closed_fence": bool(fence),
                             "generated_tokens": len(suffix[:end]),
                             "tokens": tokenizer.encode(completion, add_special_tokens=False).ids})
            print(role, "fenced", len(rows), flush=True)
    out = panel.output_path(role, "closed_body")
    raw = {"protocol_sha256": sha(LOCK), "role": role, "gpu": gpu, "rows": rows}
    write_json(out, raw)
    counts = {k: sum(bool(r[k]) for r in rows) for k in ("strict", "correct", "real_eos", "closed_fence")}
    write_json(panel.REPORT / out.name, {k: v for k, v in raw.items() if k != "rows"} |
               {"n": len(rows), "counts": counts, "raw_sha256": sha(out)})
    print(role, counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *panel.ROLES))
    args = cli.parse_args()
    plan = panel.freeze()
    protocol = freeze(plan)
    if args.role != "freeze":
        gpu = protocol["gpus"][args.role]
        with (panel.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            evaluate(plan, protocol, args.role, gpu)
