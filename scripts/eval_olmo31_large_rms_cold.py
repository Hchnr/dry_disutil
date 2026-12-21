"""Cold-check the admitted same-budget Q/K RMS calibration on fixed native cases."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.width_search import load_variable
from scripts import olmo31_large_compact_rms_calibration as radial
from scripts import olmo31_role_readout_fit_first_margin as large_fit
from scripts import report_olmo31_role_readout_fit_first_margin as summary
from scripts import report_olmo31_static_body_sensitive_compact as quality
from scripts.ifeval_run import sha, verify, write_json

READ, SOURCE = radial.READ, radial.source
REPORT, WORK = radial.REPORT/"cold", radial.WORK/"cold"
LOCK = REPORT/"protocol.json"
PROJECTION = "_proj.weight"
PARTS = ("code", "signature", *radial.GROUPS)


def freeze():
    selected = READ(radial.REPORT/"comparison.json")
    proof = READ(radial.REPORT/"physical_audit.json")
    transfer = READ(large_fit.PHYSICAL)
    verify(radial.LOCK, selected["protocol_sha256"])
    verify(radial.LOCK, proof["protocol_sha256"])
    verify(large_fit.LOCK, transfer["protocol_sha256"])
    if selected["selected"] != "radial_scale" or proof["physical_parameters"] != transfer["physical_parameters"]:
        raise ValueError("This cold comparison requires the admitted scalar recalibration and its exact budget")
    sources = (Path(__file__), radial.LOCK, radial.REPORT/"comparison.json", radial.REPORT/"physical_audit.json",
               large_fit.LOCK, large_fit.PHYSICAL, SOURCE.held.LOCK, SOURCE.held.ROWS, SOURCE.overlay.PUBLIC_LOCK)
    plan = {
        "pins": {str(f): sha(f) for f in sources},
        "candidate": proof, "same_head_body_control": transfer | {"checkpoint": str(large_fit.DEST)},
        "scope": "Candidate frozen on calibration and old-development decisions only. The released 48-task math "
                 "panel and released code endpoints are mechanical transfer tests. Ordinary BF16 cold loading; "
                 "compare the unchanged 1.6124% structure and output head to the original PCA repair.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("The cold recalibration's frozen scope changed")
    if not LOCK.exists():
        write_json(LOCK, plan)
    return plan


def check_physical(plan):
    candidate, control = plan["candidate"], plan["same_head_body_control"]
    final, old = (Path(p["checkpoint"]) for p in (candidate, control))
    paths = (final/"model.safetensors", old/"model.safetensors")
    for path, meta in zip(paths, (candidate, control), strict=True):
        verify(path, meta["model_sha256"])
    configs = [READ(path/"config.json") for path in (final, old)]
    keys = {f"model.layers.{i}.self_attn.{s}{PROJECTION}": len(option["keep"])
            for s, key in (("q","compact_query"), ("k","compact_key"))
            for i, option in enumerate(configs[0][key]) if option is not None}
    for key in ("compact_query", "compact_key"):
        if configs[0][key] != configs[1][key]:
            raise ValueError("Radial rescaling changed a layout rather than the existing PCA weights")
    unchanged, changed, report = 0, 0, []
    with safe_open(paths[0], framework="pt", device="cpu") as a, safe_open(
            paths[1], framework="pt", device="cpu") as b:
        names = set(a.keys())
        if names != set(b.keys()):
            raise ValueError("The independent model has another tensor inventory")
        for name in sorted(names):
            x, y = (f.get_tensor(name).view(torch.int16) for f in (a,b))
            if x.shape != y.shape:
                raise ValueError("Parameter count/shape changed in the matched control")
            if name in keys:
                cut = keys[name]
                if not torch.equal(x[:cut], y[:cut]):
                    raise ValueError("A real Q/K coordinate was changed rather than a compensation row")
                delta = int(torch.count_nonzero(x[cut:]!=y[cut:]))
                changed += delta
                report.append({"name": name, "changed_coordinates": delta, "retained_rows": cut})
            elif not torch.equal(x, y):
                raise ValueError(f"Unexpected change outside PCA rows: {name}")
            unchanged += x.numel()
    slip = {"protocol_sha256": sha(LOCK), "checked_parameters": unchanged,
            "changed_bf16_coordinates": changed, "head_bitwise_equal": True, "projections": report,
            "control_sha256": control["model_sha256"], "calibrated_sha256": candidate["model_sha256"]}
    write_json(REPORT/"physical_difference.json", slip)
    print("exact radial package difference", unchanged, changed, flush=True)


@torch.inference_mode()
def run(plan, device, stages):
    c = plan["candidate"]
    root = Path(c["checkpoint"])
    verify(root/"model.safetensors", c["model_sha256"])
    verify(root/"tokenizer.json", c["tokenizer_sha256"])
    net = load_variable(root, device)
    if sum(p.numel() for p in net.parameters()) != c["physical_parameters"]:
        raise ValueError("The cold path did not load the admitted physical model")
    tok = Tokenizer.from_file(str(root/"tokenizer.json"))
    with patch.multiple(SOURCE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, load_selected=lambda *_: (net,tok,c)):
        for stage in stages:
            receipt = REPORT/f"{stage}.json"
            if receipt.exists():
                old = READ(receipt)
                verify(LOCK, old["protocol_sha256"])
                verify(old["raw"], old["raw_sha256"])
                if old["model_sha256"] != c["model_sha256"]:
                    raise ValueError("The cold score used another physical model")
            else:
                SOURCE.evaluate(plan, device, stage)


def compare(plan, part):
    control, candidate = (plan[key]["model_sha256"] for key in ("same_head_body_control", "candidate"))
    evidence, results = {}, {}
    phases = radial.GROUPS if part == "math" else ("code", "signature")
    for stage in phases:
        latest = summary.scored(REPORT/f"{stage}.json", LOCK, "raw_sha256", "model_sha256", candidate, evidence)
        previous = summary.scored(large_fit.REPORT/f"{stage}.json", large_fit.LOCK, "raw_sha256", "model_sha256",
                                  control, evidence)
        if part == "math":
            metrics = {stage: "strict"}
        else:
            _, public, archive = SOURCE.overlay.public.freeze()
            metrics = {g: spec[4] for g,spec in SOURCE.overlay.public.cases(public, archive, stage).items()}
        if set(latest) != set(metrics) or set(latest) != set(previous):
            raise ValueError("Mismatched native stage cases")
        results[stage] = (latest, previous, metrics)
    def pair(values):
        a, b, metrics = ({k: v for triple in values for k, v in triple[i].items()} for i in range(3))
        refs = {"old_pca_same_head": b}
        if part == "math":
            base, probe = SOURCE.held.freeze()
            seed, draws, limit = (probe[key] for key in ("seed", "resamples", "noninferiority_lower_pp"))
            refs["math_forward"] = {
                g: summary.scored(SOURCE.held.REPORT/f"math_forward_{g}.json", SOURCE.held.LOCK, "sha256",
                                  "checkpoint", base["models"]["math_forward"]["shards"], evidence)
                for g in metrics
            }
        else:
            seed, draws, limit = 87201, 30_000, -5
        outcome = quality.summarize(a, refs, tuple(metrics), metrics, seed, draws, limit)
        outcome["trajectories"] = {role: summary.exact_forks(a, v, metrics, ()) for role, v in refs.items()}
        return outcome

    panels = {"math": pair(list(results.values()))} if part == "math" else {
        k: pair([v]) for k, v in results.items()
    }
    write_json(REPORT/f"{part}_comparison.json", {"protocol_sha256": sha(LOCK), "paired_receipts": evidence,
                                                  "results": panels})
    print(part, {name: (r["counts"], r["paired"]) for name,r in panels.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stages", nargs="+", choices=(*PARTS, "freeze", "physical", "compare_code", "compare_math"))
    cli.add_argument("--device", type=int, choices=range(8), default=2)
    cmd = cli.parse_args()
    plan = freeze()
    if cmd.stages == ["freeze"]:
        print(sha(LOCK), flush=True)
    elif cmd.stages == ["physical"]:
        check_physical(plan)
    elif cmd.stages in (["compare_code"], ["compare_math"]):
        compare(plan, cmd.stages[0].removeprefix("compare_"))
    else:
        if set(cmd.stages).difference(PARTS):
            cli.error("Run native stages together or one reporting action")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", cmd.device)
        torch.cuda.set_device(device)
        lease = large_fit.OVERLAY.author.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{cmd.device}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            run(plan, device, cmd.stages)
