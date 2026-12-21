"""Seal the small TF-OPD reference trajectories and capture grouped input rows."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as math_protocol
from scripts import math_delta_path_protocol as heldout
from scripts import math_phase_transfer as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json


REPORT = REPORTS / "tf_opd_low_data"
LOCK = REPORT / "plan.json"
CACHE = Path("/tmp/dry_disutil_20261218/tf_opd_low_data")
MATH = math_protocol.WORK / "discovery_math31.json"
CODE = REPORTS / "math_qk_verified_transfer_selection.json"
CODE_TRACE = Path("results/ifeval_fusion/math_qk_verified_transfer/pool_olmo-code.json")
TEACHER_DIRS = {"base": Path("data/models/olmo-base"), "code": Path("data/models/olmo-code"),
                "math31": Path("data/models/olmo-math31")}
PROJECTIONS = (
    ("qkv", "self_attn", ("q_proj", "k_proj", "v_proj")),
    ("o", "self_attn", ("o_proj",)),
    ("gate_up", "mlp", ("gate_proj", "up_proj")),
    ("down", "mlp", ("down_proj",)),
)


def sequences():
    math_lock = read_json(math_protocol.LOCK)
    math_traces = read_json(MATH)
    verify(math_protocol.LOCK, math_traces["lock_sha256"])
    verify(math_protocol.receipt("math31"), math_traces["checkpoint_sha256"])
    code_selection, emitted = read_json(CODE), read_json(CODE_TRACE)
    verify(CODE_TRACE, code_selection["source_trajectories_sha256"]["olmo-code"])
    verify(math_protocol.receipt("code"), emitted["model_sha256"])
    if code_selection["base_lock_sha256"] != emitted["lock_sha256"]:
        raise ValueError("The verified source trace belonged to a different pool")
    by_id = {x["id"]: x for x in emitted["rows"]}
    math_input = {x["row"]["id"]: x for x in math_lock["discovery"]}
    math, code = [], []
    for row in math_traces["rows"]:
        if row["correct"] and row["finish"] == "eos":
            source = math_input[row["id"]]
            if len(row["generated"]) != row["total_new"]:
                raise ValueError("Math continuation is not the recorded unpadded sequence")
            math.append({"row": source["row"], "input": source["input"], "completion": row["generated"],
                         "finish": row["finish"]})
    for item in code_selection["fit"]:
        task = item["row"]
        if task["task"] not in ("mbpp_diag", "humaneval"):
            continue
        native = by_id[task["id"]]
        prefix = item["ids"]
        continuation = item["ref_ids"][len(prefix):]
        if (not native["correct"] or native["verdict"] != "pass" or native["finish"] == "length"
                or not continuation or item["ref_ids"] != prefix + native["token_ids"][:len(continuation)]
                or len(continuation) != item["teacher_emitted_tokens"]):
            raise ValueError(f"The Code reference is not a slice of a verified native completion: {task['id']}")
        code.append({"row": task, "input": prefix, "completion": continuation, "finish": native["finish"],
                     "emitted_length_before_verified_prefix": len(native["token_ids"])})
    if (len(math), len(code)) != (6, 6):
        raise ValueError("The registered low-data sources must have six trajectories each")
    return {"math31": math, "code": code}


def tokenizer_alignment(trajectories, assessment):
    def id_table(folder):
        vocabulary = Tokenizer.from_file(str(folder / "tokenizer.json")).get_vocab(with_added_tokens=True)
        return {idx: token for token, idx in vocabulary.items()}

    tables = {role: id_table(folder) for role, folder in TEACHER_DIRS.items()}
    anchor = tables["code"]
    if any(set(anchor) != set(other) for other in tables.values()) or len(anchor) != 100_278:
        raise ValueError("The fixed models do not agree in vocabulary row IDs")
    differing = {str(i): {role: table[i] for role, table in tables.items()}
                 for i in anchor if any(i_value[i] != anchor[i] for i_value in tables.values())}
    used = {i for group in trajectories.values() for x in group for i in x["input"] + x["completion"]}
    tested = {i for x in assessment for i in x["input"]}
    expected = {int(i) for i, fields in differing.items()
                if fields["base"] == fields["math31"] and fields["base"].startswith("<|extra_id_")}
    if expected != set(map(int, differing)) or (used | tested) & expected:
        raise ValueError("An input uses an ambiguous vocabulary row")
    return differing


def freeze():
    trajectories = sequences()
    reference = read_json(heldout.LOCK)
    tests = reference["cohort"]["holdout"]
    overlap = diagnostic.overlap_audit([x["row"] for v in trajectories.values() for x in v], [x["row"] for x in tests])
    ids = {x["row"]["id"] for x in tests}
    if (len(tests) != 88 or any(x["row"]["id"] in ids for group in trajectories.values() for x in group)
            or any(v for k, v in overlap.items() if k != "pairs")):
        raise ValueError("Construction and final benchmark content must be disjoint")
    audit = read_json(phase.SOURCE)["sources"]
    parents = (math_protocol.LOCK, MATH, CODE, CODE_TRACE, heldout.LOCK, phase.SOURCE, diagnostic.LOCK)
    locked = {
        "paper": "https://arxiv.org/html/2610.22236v2", "alpha": 0.9, "teacher_weights": [1, 1],
        "protocol": "Use only the frozen six complete Math ASDiv and six executed Code references. Capture each native prompt and recorded accepted continuation without padding or synthetic EOS. Fit four grouped input moments per layer and independent output head. Use Float64 exact dual diagonal shrinkage with BF16 activations and one final BF16 rounding. Non-regressed weights are Math+Code-base. Preserve Code configuration, generation settings and vocabulary. Fixed 88-item eval.",
        "inputs": trajectories, "holdout_overlap": overlap, "vocabulary_semantic_aliases": tokenizer_alignment(trajectories, tests),
        "weights": {role: audit[role]["verified_weights_sha256"] for role in TEACHER_DIRS},
        "checksums": {str(p): sha(p) for p in (*parents, Path(__file__), Path("src/drydistill/regmean_dual.py"),
                                               Path("src/drydistill/olmo_rope.py"))},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and read_json(LOCK) != locked:
        raise ValueError("The reference protocol was already frozen")
    if not LOCK.exists():
        write_json(LOCK, locked)
    return locked


def checked_lock():
    lock = read_json(LOCK)
    for path, digest in lock["checksums"].items():
        verify(Path(path), digest)
    return lock


def groups():
    for index in range(32):
        for tag, parent, attrs in PROJECTIONS:
            yield f"{index:02d}.{tag}", tuple(f"model.layers.{index}.{parent}.{x}" for x in attrs)
    yield "head", ("lm_head",)


@torch.inference_mode()
def capture(role, device):
    settings = checked_lock()
    output = CACHE / f"{role}_inputs.safetensors"
    if output.exists():
        raise FileExistsError(output)
    CACHE.mkdir(parents=True, exist_ok=True)
    model = phase.load(role, device)
    pieces = {}
    witnesses = {}

    def setup(label, module, shared):
        def hook(_module, args):
            hidden = args[0]
            if shared:
                if witnesses[label] != hidden.data_ptr():
                    raise ValueError(f"{label} was expected to share its input tensor")
                return
            witnesses[label] = hidden.data_ptr()
            if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.dtype != torch.bfloat16:
                raise ValueError("Capture expects one unpadded native BF16 sequence")
            pieces.setdefault(label, []).append(hidden[0].cpu().contiguous())
        return module.register_forward_pre_hook(hook)

    with ExitStack() as contexts:
        contexts.enter_context(olmo_layer_rope(model))
        for label, paths in groups():
            if label == "head":
                continue
            for index, path in enumerate(paths):
                contexts.callback(setup(label, model.get_submodule(path), bool(index)).remove)
        for row in settings["inputs"][role]:
            sequence = torch.tensor([row["input"] + row["completion"]], dtype=torch.long, device=device)
            final = model.model(sequence, use_cache=False).last_hidden_state
            pieces.setdefault("head", []).append(final[0].cpu().contiguous())
    count = sum(len(x["input"]) + len(x["completion"]) for x in settings["inputs"][role])
    tensors = {group: torch.cat(rows) for group, rows in pieces.items()}
    if len(tensors) != 129 or any(t.shape[0] != count for t in tensors.values()):
        raise ValueError("Incomplete input capture")
    staged = output.with_suffix(".pending")
    save_file(tensors, staged)
    staged.replace(output)
    write_json(CACHE / f"{role}_inputs.json", {"plan_sha256": sha(LOCK), "weights": settings["weights"][role],
              "inputs_sha256": sha(output), "input_tokens": count, "groups": len(tensors)})
    print(role, count, len(tensors), sha(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture"))
    parser.add_argument("--role", choices=("math31", "code"))
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        item = freeze()
        print(sha(LOCK), {role: sum(len(x["input"]) + len(x["completion"]) for x in items) for role, items in item["inputs"].items()})
    elif args.role:
        capture(args.role, args.device)
    else:
        parser.error("capture requires --role")
