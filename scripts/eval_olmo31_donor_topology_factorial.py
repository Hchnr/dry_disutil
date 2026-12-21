"""Separate FFN and Q/K attenuation on the same frozen Code 3.1 donor merge."""

import argparse
import json
import sys
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from query_layered_frontier import write_student
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.generation import FORMAL
from drydistill.generation_report import bootstrap
from drydistill.query_compact import PROJECTION_CONFIGS, read_weights
from scripts import eval_native_fusion_trajectories as native
from scripts import eval_olmo31_donor_formal as parent_formal
from scripts import score_native_fusion_utility as native_utility
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "olmo31_donor_topology_factorial"
REPORT = REPORTS / NAME
WORK = Path("results/ifeval_fusion") / NAME
ART = native.ART.parent / NAME
LOCK = REPORT / "protocol.json"
PARAMETERS = native.PARAMETERS
FACTORS = {"ffn": [True, False], "qk": [False, True], "joint": [True, True]}
MODELS = {role: ART / role for role in FACTORS}
PARENT_RECEIPT = parent_formal.donor.RECEIPT
PARENT_RAW = parent_formal.RUN / (parent_formal.ROLE + ".json")
ORIGINAL = parent_formal.original
original = native.original


def receipt(role):
    return REPORT / f"{role}.json"


def freeze():
    if LOCK.is_file():
        plan = read_json(LOCK)
        for file, digest in plan["sources"].items():
            verify(Path(file), digest)
        return plan
    before = read_json(PARENT_RECEIPT)
    prior = parent_formal.freeze()
    previous_scores = parent_formal.REPORT / "scores.json"
    verify(PARENT_RAW, read_json(previous_scores)["rows_sha256"])
    verify(parent_formal.LOCK, read_json(PARENT_RAW)["protocol_sha256"])
    verify(PARENT_RECEIPT, read_json(PARENT_RAW)["checkpoint_sha256"])
    parent = Path(before["path"])
    tokenizer = Tokenizer.from_file(str(parent / "tokenizer.json"))
    _, prompt_hash, prompts = ORIGINAL.prompt_batches(prior["settings"], prior["expected_ids"])
    if prompt_hash != prior["prompt_sha256"] or any(
        ids != tokenizer.encode(text, add_special_tokens=False).ids for _, ids, _, text in prompts
    ):
        raise ValueError("The stock parent changed the formal input IDs")
    historical = native.freeze()
    mask = read_json(native.MASKS)
    compact = native.COMPACT / "config.json"
    verify(compact, mask["config_sha256"])
    verify(parent / "config.json", before["native_config_sha256"])
    verify(parent / "tokenizer.json", before["tokenizer_sha256"])
    resources = (Path(__file__), native.LOCK, native.MASKS, compact, PARENT_RECEIPT, PARENT_RAW,
                 previous_scores, parent_formal.LOCK, Path(ORIGINAL.__file__), Path(native.__file__),
                 Path(native_utility.__file__), parent / "config.json", parent / "tokenizer.json")
    proof = {"sources": {str(p): sha(p) for p in resources}, "controls": prior["controls"],
             "expected_ids": prior["expected_ids"], "settings": prior["settings"], "prompt_sha256": prompt_hash,
             "bootstrap": prior["bootstrap"], "parameters": PARAMETERS, "factors_in_ffn_qk_order": FACTORS,
             "weights": historical["weights"], "parent": before["path"], "parent_weights": before["weights_sha256"],
             "scope": "Keep the previously measured donor-only Math update. Apply individually or jointly the two "
                      "unchanged attenuation rules from the legacy stock-size proof. Use zero new fitting token positions. "
                      "The joint cell is the prespecified replication; all three cells receive full standard specialty and "
                      "general evaluation, with simultaneous intervals across the three latest-teacher comparisons. "
                      "The original test set has been used by past experiments and is not advertised as a new blind set."}
    return original.budget.energy.previous.seal(LOCK, proof)


def attenuate_ffn(state, scale):
    changes = []
    for row in read_json(native.MASKS)["ffn"]:
        key = f"model.layers.{row['layer']}.mlp.down_proj.weight"
        before = state[key]
        columns = torch.tensor(row["removed"], dtype=torch.long)
        old = before.index_select(1, columns)
        replacement = (old * scale).contiguous()
        state[key] = before.index_copy(1, columns, replacement)
        changes.append(native.summarize(key, before, state[key], old, replacement))
    return changes


def attenuate_qk(state, scale):
    changes = []
    compact = read_json(native.COMPACT / "config.json")
    for kind, group in PROJECTION_CONFIGS.items():
        for layer, scheme in enumerate(compact[group]):
            key = f"model.layers.{layer}.self_attn.{kind}_norm.weight"
            before = state[key]
            selected = torch.ones(before.numel(), dtype=torch.bool)
            selected[scheme["keep"]] = False
            after = before.clone()
            after[selected] *= scale
            state[key] = after
            changes.append(native.summarize(key, before, after, before[selected], after[selected]))
    return changes


@torch.inference_mode()
def export(role):
    plan = freeze()
    parent = Path(plan["parent"])
    target = MODELS[role]
    if receipt(role).is_file():
        proof = read_json(receipt(role))
        verify(LOCK, proof["protocol_sha256"])
        verify(target / "model.safetensors", proof["weights_sha256"])
        return
    start = monotonic()
    verify(parent / "model.safetensors", plan["parent_weights"])
    state = read_weights(parent)
    ffn, qk = FACTORS[role]
    changes = {}
    if ffn:
        changes["ffn"] = attenuate_ffn(state, plan["weights"]["ffn_deleted_column_scale"])
    if qk:
        changes["qk"] = attenuate_qk(state, plan["weights"]["qk_deleted_gain_scale"])
    if len(state) != 355 or sum(x.numel() for x in state.values()) != PARAMETERS:
        raise ValueError("Stock physical shape changed")
    digest = write_student(state, read_json(parent / "config.json"), parent, target)
    copyfile(parent / "chat_template.jinja", target / "chat_template.jinja")
    with safe_open(target / "model.safetensors", framework="pt", device="cpu") as f:
        if any(not torch.equal(v.view(torch.int16), f.get_tensor(k).view(torch.int16)) for k, v in state.items()):
            raise ValueError("Native BF16 weight round trip changed tensors")
    proof = {"protocol_sha256": sha(LOCK), "parent_sha256": sha(PARENT_RECEIPT), "weights_sha256": digest,
             "parameters": PARAMETERS, "config_sha256": sha(target / "config.json"),
             "tokenizer_sha256": sha(target / "tokenizer.json"), "calibration_tokens": 0, "forwards": 0,
             "backward": 0, "seconds": monotonic() - start, "tensor_changes": changes}
    write_json(receipt(role), proof)
    write_json(target / "fusion.json", proof)
    print(role, "exported", digest, flush=True)


def run(role, device):
    plan = freeze()
    proof = read_json(receipt(role))
    verify(LOCK, proof["protocol_sha256"])
    verify(MODELS[role] / "tokenizer.json", proof["tokenizer_sha256"])
    candidate = {"receipt_sha256": sha(receipt(role)), "weights_sha256": proof["weights_sha256"],
                 "config_sha256": proof["config_sha256"]}
    with patch.multiple(ORIGINAL, RUN=WORK, LOCK=LOCK, freeze=lambda: plan | {"candidates": {role: candidate}}), \
         patch.object(ORIGINAL.transfer, "ART", ART):
        ORIGINAL.run(role, device)


def label_rows(plan):
    rows, raw_files = {}, {}
    for role, paths in plan["controls"].items():
        for file, digest in paths.items():
            verify(Path(file), digest)
        path = next(Path(p) for p in paths if p.endswith("formal.jsonl"))
        rows[role] = [json.loads(s) for s in path.read_text().splitlines()]
        raw_files[role] = sha(path)
    rows["parent"] = read_json(PARENT_RAW)["rows"]
    raw_files["parent"] = sha(PARENT_RAW)
    for role in FACTORS:
        path = WORK / f"{role}.json"
        result = read_json(path)
        verify(LOCK, result["protocol_sha256"])
        verify(receipt(role), result["checkpoint_sha256"])
        if not all(result["verification"]["top1"]):
            raise ValueError(f"Physical preflight failed for {role}")
        rows[role] = result["rows"]
        raw_files[role] = sha(path)
    expected = {(task, i) for task, ids in plan["expected_ids"].items() for i in ids}
    indexed = {role: {(r["task"], r["id"]): r for r in raw} for role, raw in rows.items()}
    if any(set(idx) != expected or len(rows[role]) != len(expected) for role, idx in indexed.items()):
        raise ValueError("Formal IDs or coverage changed")
    return indexed, raw_files


def mode_report(plan, indexed, strict):
    names = list(indexed)
    outcomes = {}
    for task in FORMAL:
        outcomes[task] = np.array([[v[task, i]["correct"] and (not strict or task != "gsm8k"
                                    or v[task, i]["finish"] != "length") for i in plan["expected_ids"][task]]
                                   for v in indexed.values()], dtype=float)
    points, draws = bootstrap(outcomes, *plan["bootstrap"])
    references = [names.index(r) for r in ("code31", "math")]
    parent, f, q, j = [names.index(r) for r in ("parent", "ffn", "qk", "joint")]
    comparisons, factorial = {}, {}
    for metric, p in points.items():
        d = draws[metric]
        ql = 0.025 / len(FACTORS)
        comparisons[metric] = {}
        for role in FACTORS:
            i = names.index(role)
            best_draw = d[i] - d[references].max(0)
            comparisons[metric][role] = {
                "source_best": paired(p[i] - p[references].max(), best_draw) |
                {"familywise_95_pp": np.quantile(best_draw, [ql, 1 - ql]).tolist()},
                "donor_parent": paired(p[i] - p[parent], d[i] - d[parent]),
                "code31": paired(p[i] - p[references[0]], d[i] - d[references[0]]),
            }
        factorial[metric] = {
            "ffn": paired(((p[f]-p[parent]) + (p[j]-p[q])) / 2, ((d[f]-d[parent]) + (d[j]-d[q])) / 2),
            "qk": paired(((p[q]-p[parent]) + (p[j]-p[f])) / 2, ((d[q]-d[parent]) + (d[j]-d[f])) / 2),
            "interaction": paired(p[j]-p[f]-p[q]+p[parent], d[j]-d[f]-d[q]+d[parent]),
        }
    return {"counts": {t: dict(zip(names, map(int, v.sum(1)), strict=True)) for t, v in outcomes.items()},
            "comparisons": comparisons, "factorial_pp": factorial}


def report():
    plan = freeze()
    indexed, files = label_rows(plan)
    scores = {mode: mode_report(plan, indexed, strict) for mode, strict in (("raw", False), ("completed", True))}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "raw_sha256": files, "scores": scores})
    print({m: x["counts"] for m, x in scores.items()}, flush=True)


def utility(role, device=None):
    with patch.object(native_utility, "study", sys.modules["scripts." + Path(__file__).stem]):
        if device is None:
            native_utility.report(role)
        else:
            native_utility.evaluate(role, device)


if __name__ == "__main__":
    # Keep the module available under the same identity for the reused evaluator.
    sys.modules["scripts." + Path(__file__).stem] = sys.modules[__name__]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "run", "report", "utility", "utility-report"))
    parser.add_argument("--role", choices=FACTORS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "report":
        report()
    elif not args.role:
        parser.error("select a factor cell")
    elif args.action == "build":
        export(args.role)
    elif args.action == "run":
        run(args.role, args.device)
    else:
        utility(args.role, args.device if args.action == "utility" else None)
