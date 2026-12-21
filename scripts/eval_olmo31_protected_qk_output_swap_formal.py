"""Run the one verified output-swap artifact on the exact original 1483 questions."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_protected_qk_output_swap as swap
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

base = swap.oracle.protected
REPORT = swap.REPORT / "formal"
RAW = base.RAW / "output_swap"
LOCK, PRE = REPORT / "protocol.json", REPORT / "native_preflight.json"
ROLE = swap.ART.name
read = swap.read


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for file, digest in p["sources"].items():
            verify(Path(file), digest)
        return p
    if (RAW / "formal" / f"{ROLE}.json").exists():
        raise ValueError("Formal results exist before this protocol")
    prior = base.freeze_formal()
    proof = read(swap.RECEIPT)
    physical = swap.REPORT / "support_audit.json"
    verify(swap.RECEIPT, read(physical)["checkpoint_receipt_sha256"])
    gate = read(swap.SCORES)
    verify(swap.RECEIPT, gate["checkpoint_receipt_sha256"])
    verify(swap.LOCK, gate["protocol_sha256"])
    if not gate["gate_passed"] or proof["parameters"] != prior["parameters"]:
        raise ValueError(
            "Only the exact same-parameter candidate passing independent verification may advance"
        )
    verify(swap.ART / "tokenizer.json", proof["tokenizer_sha256"])
    verify(swap.ART / "config.json", proof["config_sha256"])
    previous_scores = base.FORMAL / "scores.json"
    verify(base.FORMAL_LOCK, read(previous_scores)["protocol_sha256"])
    previous_raw = base.RAW / "formal" / f"{base.NAME}.json"
    verify(previous_raw, read(previous_scores)["raw_sha256"][base.NAME])
    verify(base.FORMAL_LOCK, read(previous_raw)["protocol_sha256"])
    verify(base.BUILD, read(previous_raw)["checkpoint_sha256"])
    _, digest, cases = base.official.prompt_batches(prior["settings"], prior["expected_ids"])
    tokenizer = Tokenizer.from_file(str(swap.ART / "tokenizer.json"))
    if (
        digest != prior["prompt_sha256"]
        or len(cases) != 1483
        or any(ids != tokenizer.encode(text, add_special_tokens=False).ids for _, ids, _, text in cases)
    ):
        raise ValueError("Exact original prompts and limits changed")
    local = (
        Path(__file__),
        swap.LOCK,
        swap.FIT,
        swap.RECEIPT,
        swap.SCORES,
        physical,
        base.FORMAL_LOCK,
        base.BUILD,
        previous_raw,
        previous_scores,
        swap.ART / "config.json",
        swap.ART / "tokenizer.json",
    )
    p = prior | {
        "sources": prior["sources"] | {str(x): sha(x) for x in local},
        "candidates": {
            ROLE: {
                "receipt_sha256": sha(swap.RECEIPT),
                "weights_sha256": proof["weights_sha256"],
                "config_sha256": proof["config_sha256"],
            }
        },
        "same_parameter_original": {
            "path": str(previous_raw),
            "sha256": sha(previous_raw),
            "weights_sha256": read(base.BUILD)["weights_sha256"],
        },
        "scope": "No candidate fit on formal items. Exact same original B24 native dynamic processing, "
        "1319 GSM8K / 164 HumanEval, raw and true EOS, same full fused source and original teachers. "
        "Same-physical-parameter d97b baseline paired directly as an additional control.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("locked verified candidate on exact original formal 1483", sha(LOCK), flush=True)
    return p


def preflight(device):
    with patch.multiple(
        base, ART=swap.ART, BUILD=swap.RECEIPT, PRE=PRE, FORMAL_LOCK=LOCK, freeze_formal=freeze
    ):
        base.preflight(device)


def run(device):
    p = freeze()
    witness = read(PRE)
    verify(LOCK, witness["formal_lock_sha256"])
    verify(swap.RECEIPT, witness["checkpoint_sha256"])
    if not witness["primary_original_preflight_passes"]:
        raise ValueError("Original native preflight did not pass")
    with (
        patch.multiple(base.official, RUN=RAW / "formal", LOCK=LOCK, freeze=lambda: p),
        patch.object(base.official.transfer, "ART", swap.ART.parent),
    ):
        base.official.run(ROLE, device)


def report():
    p = freeze()
    with patch.multiple(
        base, NAME=ROLE, RAW=RAW, FORMAL=REPORT, FORMAL_LOCK=LOCK, BUILD=swap.RECEIPT, freeze_formal=freeze
    ):
        base.report_formal()
    data = read(REPORT / "scores.json")
    control = p["same_parameter_original"]
    verify(Path(control["path"]), control["sha256"])
    f = RAW / "formal" / f"{ROLE}.json"
    verify(f, data["raw_sha256"][ROLE])
    indexed = [{(r["task"], r["id"]): r for r in read(path)["rows"]} for path in (f, Path(control["path"]))]
    summaries = {}
    for mode in ("raw", "true_eos"):
        truth = {}
        for task, ids in p["expected_ids"].items():
            items = [
                [
                    (
                        rows[task, i]["correct"]
                        and (task != "gsm8k" or mode == "raw" or rows[task, i]["finish"] == "eos")
                    )
                    for i in ids
                ]
                for rows in indexed
            ]
            truth[task] = np.asarray(items, dtype=bool)
        point, draw = bootstrap({k: v.astype(float) for k, v in truth.items()}, *p["bootstrap"])
        summaries[mode] = {k: paired(v[0] - v[1], draw[k][0] - draw[k][1]) for k, v in point.items()}
        for task, z in truth.items():
            summaries[mode][task].update(
                {
                    "candidate_correct": int(z[0].sum()),
                    "baseline_correct": int(z[1].sum()),
                    "candidate_only": int((z[0] & ~z[1]).sum()),
                    "baseline_only": int((~z[0] & z[1]).sum()),
                }
            )
    write_json(
        REPORT / "vs_same_parameter.json",
        {
            "protocol_sha256": sha(LOCK),
            "scores_sha256": sha(REPORT / "scores.json"),
            "baseline_raw_sha256": control["sha256"],
            "results": summaries,
        },
    )
    print("paired against same-parameter d97b", summaries, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "preflight", "run", "report"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.stage in ("preflight", "run"):
        {"preflight": preflight, "run": run}[args.stage](args.device)
    else:
        {"freeze": freeze, "report": report}[args.stage]()
