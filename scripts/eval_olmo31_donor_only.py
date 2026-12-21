"""Complete the column-suppression by Math-donor diagnostic."""

import argparse
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np
import torch
from query_layered_frontier import write_student
from safetensors import safe_open

from drydistill.generation_report import bootstrap
from drydistill.query_compact import read_weights
from scripts import olmo31_sequence_weight_balance as sweep
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "donor_only"
REPORT = sweep.REPORT / NAME
LOCK = REPORT / "protocol.json"
RECEIPT = REPORT / "construction.json"
ART = sweep.ART / "components"
RUN = sweep.RUN / "components"


def freeze():
    plan = sweep.freeze()
    receipt = sweep.candidate_manifest("balanced_fit")
    combined = read_json(receipt)
    verify(sweep.LOCK, combined["protocol_sha256"])
    verify(sweep.FIT, combined["fit_sha256"])
    score_file = sweep.REPORT / "scores.json"
    observed = read_json(score_file)
    verify(sweep.LOCK, observed["protocol_sha256"])
    files = (Path(__file__), Path(sweep.__file__), sweep.LOCK, sweep.FIT, receipt, score_file)
    proof = {"sources": {str(p): sha(p) for p in files}, "primary_sweep": plan,
             "combined_weights_sha256": combined["weights_sha256"],
             "expected_donor_energy": combined["deployment"]["actual_energy"][1],
             "results_hashes": observed["raw_sha256"], "scope": "Follow-up after the first three reused diagnostic "
                      "arms. Preserve the actual BF16 donor updates and restore the original Code suppression "
                      "columns. Repeat the same diagnostic prompts for the fourth cell without refitting."}
    return sweep.topology.budget.energy.previous.seal(LOCK, proof)


@torch.inference_mode()
def export():
    plan = freeze()
    source = sweep.SOURCE["code31"]
    candidate = sweep.ART / "balanced_fit"
    verify(candidate / "model.safetensors", plan["combined_weights_sha256"])
    sweep.topology.verify_source("code31", sweep.topology.freeze())
    original, combined = read_weights(source), read_weights(candidate)
    donor, suppression = 0.0, 0.0
    for i, channels in enumerate(plan["primary_sweep"]["coordinates"]):
        key = sweep.MATRIX.format(i)
        old, merged = original[key], combined[key]
        restored = torch.tensor(channels)
        mask = torch.ones(old.shape[1], dtype=torch.bool)
        mask[restored] = False
        keep = mask.nonzero().flatten()
        diff = old.index_select(1, keep).float() - merged.index_select(1, keep).float()
        donor += float(diff.square().sum(dtype=torch.float64))
        diff = old.index_select(1, restored).float() - merged.index_select(1, restored).float()
        suppression += float(diff.square().sum(dtype=torch.float64))
        combined[key] = merged.clone().index_copy_(1, restored, old.index_select(1, restored))
    if abs(donor - plan["expected_donor_energy"]) > 1e-5:
        raise ValueError("Changed the registered BF16 donor updates")
    count = sum(tensor.numel() for tensor in combined.values())
    if len(combined) != 355 or count != sweep.PARAMETERS:
        raise ValueError("Wrong stock parameter budget")
    for key, tensor in combined.items():
        if ".mlp.down_proj.weight" not in key and not torch.equal(tensor.view(torch.int16), original[key].view(torch.int16)):
            raise ValueError(f"Unexpected non-down change: {key}")
    folder = ART / NAME
    digest = write_student(combined, read_json(source / "config.json"), source, folder)
    copyfile(source / "chat_template.jinja", folder / "chat_template.jinja")
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as f:
        if any(not torch.equal(v.view(torch.int16), f.get_tensor(k).view(torch.int16)) for k, v in combined.items()):
            raise ValueError("Round trip failed")
    data = {"protocol_sha256": sha(LOCK), "fit_sha256": sha(sweep.FIT), "path": str(folder),
            "parameters": count, "weights_sha256": digest, "actual_donor_energy": donor,
            "restored_suppression_energy": suppression, "native_config_sha256": sha(folder / "config.json"),
            "tokenizer_sha256": sha(folder / "tokenizer.json"), "new_fitting_positions": 0,
            "new_teacher_inference": 0, "new_backward": 0}
    write_json(RECEIPT, data)
    print(data, flush=True)


def run(device):
    plan = freeze()
    with patch.multiple(sweep, LOCK=LOCK, ART=ART, RUN=RUN, freeze=lambda: plan["primary_sweep"],
                        candidate_manifest=lambda _: RECEIPT):
        sweep.evaluate(NAME, device)


def report():
    frozen = freeze()
    plan = frozen["primary_sweep"]
    paths = {role: Path(info["baseline"]) for role, info in plan["teachers"].items()}
    paths |= {role: sweep.RUN / f"{role}.json" for role in sweep.ROLES}
    rows = {}
    for role, path in paths.items():
        verify(path, frozen["results_hashes"][role])
        rows[role] = {r["id"]: r for r in read_json(path)["rows"]}
    output = RUN / f"{NAME}.json"
    result = read_json(output)
    verify(LOCK, result["protocol_sha256"])
    verify(RECEIPT, result["candidate_sha256"])
    rows[NAME] = {r["id"]: r for r in result["rows"]}
    ids = {task: [c["row"]["id"] for c in plan["reused_diagnostic"] if c["row"]["task"] == task]
           for task in ("gsm_diag", "mbpp_diag")}
    if any(set(d) != set(ids["gsm_diag"] + ids["mbpp_diag"]) for d in rows.values()):
        raise ValueError("Different prompt coverage across factorial arms")
    names = list(rows)
    index = {name: names.index(name) for name in names}
    a, b, c, d = (index[r] for r in (NAME, "code31", "balanced_fit", "suppression_only"))
    scored = {}
    for metric in ("raw", "strict_eos"):
        tasks = {
            "math": np.asarray([[r[q]["explicit_correct"] and r[q]["finish"] == "eos"
                                 if metric == "strict_eos" else r[q]["correct"] for q in ids["gsm_diag"]]
                                 for r in rows.values()], dtype=float),
            "code": np.asarray([[r[q]["correct"] for q in ids["mbpp_diag"]] for r in rows.values()], dtype=float),
        }
        p, q = bootstrap(tasks, *plan["bootstrap"])
        scored[metric] = {
            "counts": {k: dict(zip(names, map(int, v.sum(1)), strict=True)) for k, v in tasks.items()},
            "donor_only_minus": {role: {k: paired(v[a] - v[i], q[k][a] - q[k][i]) for k, v in p.items()}
                                for role, i in index.items() if i != a},
            "donor_suppression_interaction": {
                k: paired(v[c] + v[b] - v[d] - v[a], q[k][c] + q[k][b] - q[k][d] - q[k][a])
                for k, v in p.items()
            },
        }
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "rows_sha256": sha(output), "results": scored})
    print(scored, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "run", "report"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "export":
        export()
    elif args.action == "run":
        run(args.device)
    else:
        report()
