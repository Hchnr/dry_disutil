"""Freeze execution-witnessed development data and score native rollback checkpoints."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.generation import early_stop, prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_math500_teacher_complementarity as m500
from scripts import eval_olmo31_donor_only as donor
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.olmo_math_code_middle_transport import WitnessTokenizer
from scripts.report_math_code_channel_formal import paired

NAME = "olmo31_execution_delta_restore"
REPORT = REPORTS / NAME
LOCK = REPORT / "protocol.json"
WORK = Path("results/ifeval_fusion") / NAME
ART = donor.sweep.ART.parent / NAME
TEACHERS = donor.sweep.SOURCE
ROLES = ("code31", "math31", "donor_only", "restore", "uniform")


def receipt(role):
    if role in TEACHERS:
        return TEACHERS[role] / "source.json"
    if role == "donor_only":
        return donor.RECEIPT
    return REPORT / f"{role}.json"


def folder(role):
    if role in TEACHERS:
        return TEACHERS[role]
    if role == "donor_only":
        return donor.ART / donor.NAME
    return ART / role


def fresh_math():
    verify(m500.DATA, m500.DATA_SHA256)
    for line in m500.DATA.read_text().splitlines():
        row = json.loads(line)
        answer = row["answer"].strip()
        box = m500.REFERENCE_BOX.match(row["solution"], row["solution"].rfind(r"\boxed{"))
        if (row["level"] in (3, 4, 5) and m500.LABEL.fullmatch(answer) and box
                and Fraction(box.group("value").replace(",", "")) == Fraction(answer.replace(",", ""))):
            yield {"id": row["unique_id"], "task": "gsm_diag", "question": row["problem"], "answer": answer}


def checked():
    plan = read_json(LOCK)
    for name, digest in plan["sources"].items():
        verify(Path(name), digest)
    return plan


def freeze():
    if LOCK.is_file():
        return checked()
    donor.freeze()
    blocked, prior = pools.banned_rows()
    catalogs = sorted(REPORTS.glob("*/plan.json"))
    for path in catalogs:
        blocked.extend(pools.row_fields(read_json(path)))
    training = pools.take("execution-donor-rollback-20261219-train", pools.mbpp_rows(601, 974, "train"), 40, blocked, True)
    blocked.extend(x["question"] for x in training)
    test_code = pools.take("execution-donor-rollback-20261219-code", pools.mbpp_rows(11, 510, "test"), 28, blocked, True)
    blocked.extend(x["question"] for x in test_code)
    test_math = pools.take("execution-donor-rollback-20261219-math", fresh_math(), 28, blocked)
    previous = read_json(donor.sweep.LOCK)
    settings = previous["settings"] | {"batch_size": 14}
    code = Tokenizer.from_file(settings["tokenizer"])
    math_tok = Tokenizer.from_file(str(TEACHERS["math31"] / "tokenizer.json"))

    def pack(rows):
        cases = []
        for row in rows:
            text, limit = prompt(row, settings)
            ids = code.encode(text, add_special_tokens=False).ids
            if ids != math_tok.encode(text, add_special_tokens=False).ids:
                raise ValueError(f"Unequal ordinary token IDs on {row['id']}")
            cases.append({"row": row, "ids": ids, "limit": 1536 if row["task"] == "gsm_diag" else limit})
        return cases

    files = (Path(__file__), donor.LOCK, donor.sweep.LOCK, donor.sweep.FIT,
             receipt("code31"), receipt("math31"), receipt("donor_only"),
             Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
             Path(settings["tokenizer"]), TEACHERS["math31"] / "tokenizer.json",
             Path("data/diagnostics/mbpp_author_full.jsonl"), m500.DATA, *prior, *catalogs)
    layers = list(range(16, 32))
    plan = {"sources": {str(p): sha(p) for p in set(files)}, "settings": settings, "train": pack(training),
            "blind": pack(test_code + test_math), "layers_zero_based": layers,
            "construction": "Code 3.1 execution passes on newly frozen MBPP train where the unmodified Math-delta "
                            "student actually fails. Collect down inputs along up to eight true lost Code traces "
                            "from the first emitted divergence for 48 positions, and four shared-success guards. "
                            "Remove a rank-16 protection subspace of Code-donor mathematical trajectories before "
                            "finding the top 24 code directions. Attenuate the real BF16 Math delta on that subspace "
                            "by 0.65; compare an actual per-matrix BF16 energy matched uniform rollback.",
            "admission": "Strict math and code actual execution equally weighted, strictly positive paired 95% "
                         "lower bound over maximum Code or Math teacher, and positive point against both unmodified "
                         "donor and equal-dose uniform. Full project test separate.",
            "bootstrap": [10_000, 20261219], "max_lost": 8, "max_shared": 4, "min_lost": 2,
            "branch_width": 48, "math_tail": 48, "math_rank": 16, "code_rank": 24, "restore_coefficient": 0.65,
            "parameters": donor.sweep.PARAMETERS}
    return donor.sweep.topology.budget.energy.previous.seal(LOCK, plan)


def raw(stage, role):
    return WORK / f"{stage}_{role}.json"


@torch.inference_mode()
def run(stage, role, device):
    if stage == "train" and role not in ("code31", "donor_only"):
        raise ValueError("Training witness generation requires the preregistered Code and donor pair")
    plan = freeze()
    output = raw(stage, role)
    if output.exists():
        done = read_json(output)
        verify(LOCK, done["protocol_sha256"])
        verify(receipt(role), done["checkpoint_sha256"])
        return
    if role in ("donor_only", "restore", "uniform"):
        verify(folder(role) / "model.safetensors", read_json(receipt(role))["weights_sha256"])
    torch.cuda.set_device(device)
    model = load_checkpoint(folder(role), device)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Different model size for the native rollback experiment")
    cfg = plan["settings"]
    tok = WitnessTokenizer(Tokenizer.from_file(cfg["tokenizer"]))
    items = [(c["row"], c["ids"], c["limit"]) for c in plan[stage]]
    context = 64 * math.ceil(max(len(ids) + limit for _, ids, limit in items) / 64)
    pending = []
    start = monotonic()
    with decoder_layer_rope(), ThreadPoolExecutor(max_workers=4) as judges:
        decoder = Decoder(model, batch=cfg["batch_size"], context=context)
        check = decoder.verify(items[0][1][:40])
        print(stage, role, "ready", len(items), check, flush=True)
        for row, text, count, finish in decoder.generate(
            items, cfg["stops"], tok, lambda r, t: r["task"] == "mbpp_diag" and early_stop(r, t)
        ):
            if len(tok.ids) != count:
                raise ValueError("The exact native ID witness disagrees with the decoder")
            result = {"id": row["id"], "task": row["task"], "text": text, "generated": list(tok.ids),
                      "total_new": count, "finish": finish}
            if row["task"] == "gsm_diag":
                result["explicit_correct"] = m500.explicit_answer(text, finish == "eos") == Fraction(row["answer"].replace(",", ""))
            pending.append((result, judges.submit(score, row, text)))
        rows = [row | f.result() for row, f in pending]
    if not all(check["top1"]) or {r["id"] for r in rows} != {r["id"] for r, _, _ in items} or len(rows) != len(items):
        raise ValueError("Native paired generation preflight or coverage failed")
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(output, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
                        "rows": rows, "preflight": check, "seconds": monotonic() - start})
    print(stage, role, len(rows), sha(output), flush=True)


def checked_rows(stage, role):
    path = raw(stage, role)
    content = read_json(path)
    verify(LOCK, content["protocol_sha256"])
    verify(receipt(role), content["checkpoint_sha256"])
    return {r["id"]: r for r in content["rows"]}


def report():
    plan = freeze()
    ids = {task: [x["row"]["id"] for x in plan["blind"] if x["row"]["task"] == task]
           for task in ("gsm_diag", "mbpp_diag")}
    arms = {role: checked_rows("blind", role) for role in ROLES}
    if any(set(rows) != set(ids["gsm_diag"] + ids["mbpp_diag"]) for rows in arms.values()):
        raise ValueError("Different blind prompt coverage")
    target = ROLES.index("restore")
    metrics = {}
    for kind in ("strict_eos", "raw"):
        outcome = {
            "math": np.array([[r[q]["explicit_correct"] and r[q]["finish"] == "eos"
                               if kind == "strict_eos" else r[q]["correct"] for q in ids["gsm_diag"]]
                               for r in arms.values()], dtype=float),
            "code": np.array([[r[q]["correct"] for q in ids["mbpp_diag"]] for r in arms.values()], dtype=float),
        }
        p, d = bootstrap(outcome, *plan["bootstrap"])
        metrics[kind] = {
            "counts": {k: dict(zip(ROLES, map(int, v.sum(1)), strict=True)) for k, v in outcome.items()},
            "strict_or_raw_specialty_percent": dict(zip(ROLES, p["specialty"].tolist(), strict=True)),
            "vs_best_teacher": paired(p["specialty"][target] - p["specialty"][:2].max(),
                                      d["specialty"][target] - d["specialty"][:2].max(axis=0)),
            "restore_minus": {role: {k: paired(v[target] - v[i], d[k][target] - d[k][i]) for k, v in p.items()}
                              for i, role in enumerate(ROLES) if role != "restore"},
        }
    result = {"protocol_sha256": sha(LOCK), "raw_sha256": {role: sha(raw("blind", role)) for role in ROLES},
              "metrics": metrics}
    s = metrics["strict_eos"]
    result["admitted"] = s["vs_best_teacher"]["paired_95_pp"][0] > 0 and all(
        s["restore_minus"][role]["specialty"]["estimate_pp"] > 0 for role in ("uniform", "donor_only"))
    write_json(REPORT / "scores.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "train", "blind", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "report":
        report()
    elif args.role:
        run(args.action, args.role, args.device)
    else:
        parser.error("native generation requires --role")
