"""Cold native comparison of the whole-body teacher tangent with matched arms."""

import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_fusion_independent_domains as sealed
from scripts import olmo31_global_teacher_tangent as build
from scripts.ifeval_run import sha, verify, write_json

LOCK = build.REPORT / "evaluation_protocol.json"
OUT = build.WORK / "independent_native_rows"
ROLES = sealed.ROLES + build.ARMS
SEED, DRAWS = 202612201613, 20000


def freeze():
    if LOCK.exists():
        plan = build.read(LOCK)
        for path, digest in plan["tangent_runs"]["pins"].items():
            verify(Path(path), digest)
        return plan
    original = sealed.checked()
    checkpoint_file = build.REPORT / "checkpoints.json"
    receipt = build.read(checkpoint_file)
    verify(build.LOCK, receipt["protocol_sha256"])
    for path, digest in receipt["captures"].items():
        verify(Path(path), digest)
    models = {k: receipt["model_specs"][k]["model"] for k in build.ARMS}
    pins = (Path(__file__), build.LOCK, sealed.LOCK, checkpoint_file)
    plan = original | {
        "models": original["models"] | models,
        "tangent_runs": {"pins": {str(p): sha(p) for p in pins}, "roles": list(ROLES),
                         "scope": "Original independent MATH-500 and LBPP populations, prompts, EOS and native "
                                  "settings. Match BF16 physical candidates cold against the fixed-size fusion "
                                  "anchor and both source teachers. No output feeds the build."},
    }
    write_json(LOCK, plan)
    return plan


def run(role, gpu):
    plan = freeze()
    with (build.TMP / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(sealed, LOCK=LOCK, RESULTS=OUT, checked=lambda: plan):
            sealed.run(role, f"cuda:{gpu}")


@torch.inference_mode()
def replay(role, gpu):
    """Measure actual physical loss on the source check histories without fitting."""
    plan = freeze()
    source = build.freeze()
    output = build.REPORT / f"{role}_source_replay.json"
    if output.is_file():
        verify(LOCK, build.read(output)["protocol_sha256"])
        return
    reference = {}
    for p in sorted(build.REPORT.glob("jacobian_part_*.json")):
        data = build.read(p)
        verify(build.LOCK, data["protocol_sha256"])
        reference.update({q["id"]: q for q in data["rows"]})
    rows = []
    with (build.TMP / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.cuda.set_device(gpu)
        model = build.load(plan["models"][role], torch.device(f"cuda:{gpu}"))
        with olmo_layer_rope(model):
            for case in source["cases"]:
                left, labels = build.positions(case["prompt_ids"], case["tokens"], model.device,
                                              source["token_positions_per_case"])
                ids = torch.tensor([case["prompt_ids"] + case["tokens"]], device=model.device)
                features = model.model(input_ids=ids,use_cache=False).last_hidden_state[0,left]
                logp = model.lm_head(features).float().log_softmax(-1)
                body = float(-logp[:-1].gather(1,labels[:,None]).mean())
                end = float(-torch.logsumexp(logp[-1,source["stops"]],dim=0))
                loss = source["body_nll_weight"] * body + source["stop_variants_weight"] * end
                prior = reference[case["id"]]
                rows.append({**{key:case[key] for key in ("id","domain","kind","fold")},
                             "new_loss": loss,"old_loss": prior["loss"],"difference": loss-prior["loss"],
                             "new_body":body,"old_body":prior["body_nll"],"new_end":end,"old_end":prior["eos_nll"]})
    aggregated = {f"{fold}/{domain}/{kind}": float(np.mean(
        [q["difference"] for q in rows if q["fold"]==fold and q["domain"]==domain and q["kind"]==kind]))
        for fold in ("train","calibration") for domain in ("math","code")
        for kind in ("promotion","protection")}
    write_json(output, {"protocol_sha256":sha(LOCK),"rows":rows,"mean_observed_nll_change":aggregated})
    print(role, aggregated, flush=True)


def summarize(domain_arrays):
    rng = np.random.default_rng(SEED)
    points = {k:a.mean(1) for k,a in domain_arrays.items()}
    draws = {}
    for domain, arr in domain_arrays.items():
        samples = rng.integers(arr.shape[1], size=(DRAWS,arr.shape[1]))
        draws[domain] = arr[:, samples].mean(2)
    points["specialty"] = (points["math"] + points["code"]) / 2
    draws["specialty"] = (draws["math"] + draws["code"]) / 2

    def effect(difference, samples):
        return {"delta_pp": float(100*difference), "ci95_pp": (100*np.quantile(samples,[.025,.975])).tolist()}

    results = {}
    for domain in ("math","code","specialty"):
        p, d = points[domain], draws[domain]
        one = {r:float(s)*100 for r,s in zip(ROLES,p,strict=True)}
        record = {"score_pct": one, "directed_vs_fixed": effect(p[3]-p[0], d[3]-d[0]),
                  "reverse_vs_fixed": effect(p[4]-p[0], d[4]-d[0]),
                  "directed_vs_reverse": effect(p[3]-p[4], d[3]-d[4]),
                  "directed_vs_best_complete_teacher": effect(p[3]-max(p[1:3]), d[3]-d[1:3].max(0))}
        if domain != "specialty":
            a = domain_arrays[domain]
            record["passed"] = {r:int(c) for r,c in zip(ROLES,a.sum(1),strict=True)}
            record["n"] = a.shape[1]
        results[domain] = record
    return results


def report():
    plan = freeze()
    original = sealed.checked()
    outcomes, refs = {}, {str(LOCK): sha(LOCK), str(sealed.LOCK): sha(sealed.LOCK)}
    for role in ROLES:
        outcomes[role] = {}
        for domain in sealed.CAPS:
            if role in build.ARMS:
                with patch.multiple(sealed, LOCK=LOCK, RESULTS=OUT):
                    rows, checksum = sealed.scored(plan, role, domain)
                source = OUT / f"{role}_{domain}.json"
            else:
                rows, checksum = sealed.scored(original, role, domain)
                source = sealed.RESULTS / f"{role}_{domain}.json"
            outcomes[role][domain] = rows
            refs[str(source)] = checksum
    def primary(row, domain, require_code_end):
        return bool(row["primary"] and (domain == "math" or not require_code_end or row["finish"] == "eos"))
    views = {}
    for label, strict in (("project_primary", False),("both_require_natural_end", True)):
        arrays = {domain: np.array([[primary(q,domain,strict) for q in outcomes[arm][domain]]
                                    for arm in ROLES], dtype=float) for domain in sealed.CAPS}
        views[label] = summarize(arrays)
        for domain, arrn in arrays.items():
            labels = [q["id"] for q in outcomes["fixed_masked"][domain]]
            if any(labels != [q["id"] for q in outcomes[r][domain]] for r in ROLES):
                raise ValueError(f"Unpaired comparison: {domain}")
            delta = arrn[3]-arrn[0]
            views[label][domain]["directed_gains"] = [k for k,d in zip(labels,delta,strict=True) if d > 0]
            views[label][domain]["directed_losses"] = [k for k,d in zip(labels,delta,strict=True) if d < 0]
    result = {"pins": refs, "roles": ROLES, "statistics": views, "per_item": outcomes}
    write_json(build.REPORT / "independent_scores.json", result)
    print(json.dumps(views,ensure_ascii=False,indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run","replay","report"))
    cli.add_argument("--role",choices=build.ARMS)
    cli.add_argument("--gpu",type=int,choices=(2,3),default=2)
    args = cli.parse_args()
    if args.action == "freeze":
        print(sha(LOCK) if LOCK.exists() else freeze()["tangent_runs"]["scope"])
    elif args.action in ("run","replay"):
        if args.role is None:
            cli.error("run and replay require --role")
        (run if args.action == "run" else replay)(args.role,args.gpu)
    else:
        report()
