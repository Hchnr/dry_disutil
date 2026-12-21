"""Evaluate the complete original teachers on the common frozen fresh panel."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_guarded_coupled_ov_fresh as fresh
from scripts import eval_olmo3_think_complementarity as prior
from scripts import eval_olmo3_think_reserved_panel as archive
from scripts import olmo3_rope_rms_preserving_fusion as plane
from scripts import report_olmo3_orthogonal_qk_fresh as joint_report
from scripts.ifeval_run import sha, verify, write_json

LOCK = plane.REPORT / "fresh_teacher_protocol.json"
ROLES = ("think", "math31", "code31")
DOMAINS = ("code", "math")


def freeze():
    p = fresh.panel()
    if LOCK.exists():
        plan = prior.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan
    official = prior.read(archive.LOCK)["models"]
    sources = {r: official[r] for r in ROLES}
    paths = [Path(__file__), archive.LOCK, fresh.LOCK, fresh.REVIEW, joint_report.LOCK, Path(prior.__file__)]
    for spec in sources.values():
        paths.extend(Path(spec["path"]) / f for f in ("config.json", "tokenizer.json"))
        paths.append(Path(spec["receipt"]))
    plan = {"pins": {str(f): sha(f) for f in paths}, "models": sources,
            "params": p["params"], "scored_teacher_roles": list(ROLES), "bootstrap_draws": p["draws"],
            "bootstrap_seed": p["seed"],
            "scope": "All three complete teachers score identical inputs with native greedy generation. "
                     "Verify prompt tokens and stop-token meanings on each tokenizer. Recompute the "
                     "best complete teacher by equal-weight strict macro in each bootstrap draw."}
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan, role, gpu):
    p = fresh.panel()
    spec = plan["models"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    canonical = Tokenizer.from_file(str(Path(p["plain"]["path"]) / "tokenizer.json"))
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    cases = prior.read(fresh.CASES)
    if any(tok.id_to_token(i) != canonical.id_to_token(i) for i in p["stops"]):
        raise ValueError("Teacher stop token semantics differ from the panel")
    for domain, rows in cases.items():
        for row in rows:
            if tok.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Teacher tokenization differs at {domain}/{row['id']}")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    with (plane.WORK.parent.parent / f"cuda{gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        model = prior.common.load_model(root, device)
        if sum(t.numel() for t in model.parameters()) != plan["params"]:
            raise ValueError("Teacher physical size differs from the fused model")
        for d in DOMAINS:
            path = plane.WORK / f"fresh_teacher_{role}_{d}.json"
            public = plane.REPORT / f"fresh_teacher_{role}_{d}_completion.json"
            if public.exists():
                receipt = prior.read(public)
                verify(LOCK, receipt["protocol_sha256"])
                verify(path, receipt["sealed_output_sha256"])
                continue
            print("teacher native start", role, d, len(cases[d]), flush=True)
            output = prior.generate(model, tok, p | {"rows": cases}, role, d, "shared")
            if len(output) != len(cases[d]) or {q["id"] for q in output} != {q["id"] for q in cases[d]}:
                raise ValueError("The complete teacher did not cover the panel")
            archive.write_private(path, {"protocol_sha256": sha(LOCK), "role": role, "domain": d, "rows": output})
            write_json(public, {"protocol_sha256": sha(LOCK), "sealed_path": str(path),
                                "sealed_output_sha256": sha(path), "n": len(output)})
            print("teacher native complete", role, d, flush=True)


def summarize(plan):
    candidates = joint_report.freeze()
    rng = np.random.default_rng(plan["bootstrap_seed"])
    counts, draws, points = {}, {}, {}
    for d in DOMAINS:
        actual = {}
        for role in ROLES:
            receipt = prior.read(plane.REPORT / f"fresh_teacher_{role}_{d}_completion.json")
            verify(LOCK, receipt["protocol_sha256"])
            path = Path(receipt["sealed_path"])
            verify(path, receipt["sealed_output_sha256"])
            actual[role] = {r["id"]: r for r in prior.read(path)["rows"]}
        actual.update({r: joint_report.sealed(candidates, r, d)[0] for r in candidates["aliases"]})
        ids = [q["id"] for q in prior.read(fresh.CASES)[d]]
        if any(set(ids) != set(a) for a in actual.values()):
            raise ValueError("The fused and teacher outputs use different case sets")
        idx = rng.integers(0, len(ids), size=(plan["bootstrap_draws"], len(ids)))
        counts[d] = {}
        for role, lookup in actual.items():
            rows = [lookup[i] for i in ids]
            strict = np.array([q["strict"] for q in rows], dtype=float)
            counts[d][role] = {"n": len(rows), "strict": int(strict.sum()), "raw": sum(q["correct"] for q in rows),
                               "eos": sum(q["finish"] == "eos" for q in rows)}
            draws[role] = draws.get(role, 0) + strict[idx].mean(1) / 2
            points[role] = points.get(role, 0.) + strict.mean() / 2
    best = np.maximum.reduce([draws[r] for r in ROLES])
    best_point = max(points[r] for r in ROLES)
    comparisons = {r: {"macro_pp": float((points[r] - best_point) * 100),
                       "ci95_pp": joint_report.interval(draws[r] - best)} for r in candidates["aliases"]}
    report = {"protocol_sha256": sha(LOCK), "per_domain": counts,
              "strict_macro_pct": {r: float(v * 100) for r, v in points.items()},
              "best_complete_teacher": max(ROLES, key=points.get), "against_best_teacher": comparisons}
    write_json(plane.REPORT / "fresh_complete_teacher_paired_results.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "summarize", *ROLES))
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    protocol = freeze()
    if args.action == "summarize":
        summarize(protocol)
    elif args.action in ROLES:
        if args.gpu is None:
            parser.error("Pass the physical CUDA index with --gpu")
        run(protocol, args.action, args.gpu)
