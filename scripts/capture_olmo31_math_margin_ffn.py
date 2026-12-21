"""Capture three teachers' conditional math logits on the same checked reference prefixes."""

import argparse
import re
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_math_code_branch_rescue as math
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT / "math_margin_ffn"
WORK = trial.WORK / "math_margin_ffn"
LOCK = REPORT / "protocol.json"
ROLES = ("fusion", "code", "math")
read = trial.previous.read
MATH_TOKEN = re.compile(r"[0-9=+*/^<>-]|\\(?:boxed|frac|sqrt|cdot|times|pm|le|ge)")


def freeze():
    if LOCK.exists():
        return checked()
    references = trial.old_guard.checked()
    prior = trial.checked()
    donor = math.checked()
    models = {role: trial.spec(prior, role) for role in ("fusion", "code")}
    models["math"] = donor["model"] | {"parameters": trial.PARAMETERS}
    tokenizer_path = Path(prior["tokenizer"])
    alt_tokenizer = Path(models["math"]["path"]) / "tokenizer.json"
    tokenizer, _, mapping = math.token_remap(tokenizer_path, alt_tokenizer)
    reverse = {v: k for k, v in mapping.items()}
    cases = references["cases"]
    if any(token not in reverse for row in cases["math"] for token in row["input"]):
        raise ValueError("A mathematical prefix contains a non-shared token spelling")
    observed = {row["input"][position + 1] for row in cases["math"] for position in row["positions"]}
    semantic = sorted(token for token in observed if MATH_TOKEN.search(
        tokenizer.decode([token], skip_special_tokens=False)
    ))
    sources = (
        Path(__file__), Path(trial.old_guard.__file__), trial.old_guard.LOCK, trial.LOCK, math.LOCK,
        tokenizer_path, alt_tokenizer, Path("src/drydistill/olmo_rope.py"),
        *(Path(checkpoint["path"]) / "config.json" for checkpoint in models.values()),
    )
    protocol = {
        "files": {str(path): sha(path) for path in sources},
        "models": models, "tokenizer": str(tokenizer_path), "math_tokenizer": str(alt_tokenizer),
        "shared_tokens": len(mapping), "semantic_math_ids": semantic,
        "data": "Use the existing disjoint guarded-readout cohorts: 16 fit + 8 shadow author MATH solutions "
                "and 16 fit + 8 shadow verified MBPP programs. Every model receives the same full mathematical "
                "reference prefix in its native token-ID coordinates. Only the anchor observes code guard "
                "states. No new teacher completions or official evaluation labels are read.",
        "fit": {
            "necessary_anchor_margin": 0, "math_extra_margin": 0.125, "math_gold_rank_cap": 8,
            "max_selected_per_case": 8, "min_math_fit_positions": 12, "min_math_fit_cases": 6,
            "max_step_logit_gain": 0.75, "max_relative_down_response": 0.0075, "lambda": 0.08,
            "min_math_shadow_positions": 6, "min_math_shadow_cases": 3,
            "max_math_shadow_nll_increase": 0.01, "max_code_shadow_nll_increase": 0.003,
            "min_code_shadow_top1_fraction": 0.98, "max_sham_relative_bf16_square_dose_error": 0.05,
            "method": "Target numeric/operator tokens that the anchor currently loses, where Math ranks the "
                      "gold in its first eight and improves its margin against the native anchor winner by "
                      "at least one eighth logit over both anchor and Code. Take a bounded two-RMS "
                      "minimum-norm output change. Fit jointly in the last FFN down key space after removing "
                      "archived code fit directions. Sham rotates the same fitted Gram in the protected complement. "
                      "Only one BF16 state is tested per arm before model admission.",
        },
        "parameters": trial.PARAMETERS,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, protocol)
    print("frozen math-native comparison", sha(LOCK), len(semantic), flush=True)
    return protocol


def checked():
    protocol = read(LOCK)
    for filename, checksum in protocol["files"].items():
        verify(Path(filename), checksum)
    return protocol


def role_path(role):
    return WORK / f"{role}.pt"


def check_case_rows(cases, records):
    if set(records) != {case["id"] for case in cases}:
        raise ValueError("The teacher capture lacks an original reference case")
    for case in cases:
        row = records[case["id"]]
        expected = torch.tensor([case["input"][i + 1] for i in case["positions"]])
        if (not torch.equal(row["targets"], expected) or row["logits"].shape != (len(expected), 100278)
            or row["logits"].dtype != torch.bfloat16):
            raise ValueError("Reference states were not recorded at the original next-token positions")


@torch.inference_mode()
def capture(role, device):
    p = checked()
    output = role_path(role)
    if output.exists():
        raise FileExistsError(output)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    loader_plan = p | {"tokenizer": p["math_tokenizer"]} if role == "math" else p
    model = trial.model_for(loader_plan, role, device)
    all_cases = trial.old_guard.checked()["cases"]
    cases = all_cases["math"] + (all_cases["code"] if role == "fusion" else [])
    available = None
    if role == "math":
        _, _, mapping = math.token_remap(Path(p["tokenizer"]), Path(p["math_tokenizer"]))
        inverse = {v: k for k, v in mapping.items()}
        destination, source = [torch.tensor(values, device=device) for values in (list(mapping.values()), list(mapping))]
        available = (inverse, destination, source)
    state, hooks = {}, []
    last = model.model.layers[-1]
    if role == "fusion":
        hooks = [
            last.mlp.down_proj.register_forward_pre_hook(lambda _module, args: state.__setitem__("key", args[0])),
            last.mlp.down_proj.register_forward_hook(lambda _module, _args, result: state.__setitem__("down", result)),
            model.model.norm.register_forward_pre_hook(lambda _module, args: state.__setitem__("before_final", args[0])),
        ]
    records, costs = {}, Counter()
    try:
        with olmo_layer_rope(model):
            for case in cases:
                ids = case["input"] if available is None else [available[0][t] for t in case["input"]]
                context = torch.tensor(ids, device=device)[None]
                positions = torch.tensor(case["positions"], device=device)
                hidden = model.model(input_ids=context, use_cache=False).last_hidden_state[0, positions]
                logits = model.lm_head(hidden)
                if available is not None:
                    aligned = torch.full_like(logits, -torch.inf)
                    aligned[:, available[1]] = logits[:, available[2]]
                    logits = aligned
                records[case["id"]] = {
                    "targets": torch.tensor([case["input"][i + 1] for i in case["positions"]]),
                    "logits": logits.cpu(),
                }
                if role == "fusion":
                    stored = {name: value[0, positions].cpu() for name, value in state.items()}
                    records[case["id"]].update(stored | {"head": hidden.cpu()})
                costs[f"{case['domain']}.{case['subset']}"] += len(ids)
    finally:
        for hook in hooks:
            hook.remove()
    check_case_rows(cases, records)
    pending = output.with_suffix(".pending")
    torch.save({"protocol_sha256": sha(LOCK), "role": role, "shards": p["models"][role]["shards"],
                "costs": dict(costs), "records": records}, pending)
    pending.replace(output)
    write_json(REPORT / f"{role}_capture.json", {"protocol_sha256": sha(LOCK), "role": role,
               "actual_replay_input_tokens": dict(costs), "positions": sum(len(c["positions"]) for c in cases),
               "capture_sha256": sha(output), "rows": len(cases)})
    print(role, len(cases), costs, sha(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    inspect = stages.add_parser("capture")
    inspect.add_argument("role", choices=ROLES)
    inspect.add_argument("device")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        capture(args.role, args.device)
