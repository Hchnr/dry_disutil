"""Test a matched-width rank-1 K denominator repair only after an archive check."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import math
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import olmo32b_k_orphan_energy as diagonal
from audit_olmo32b_rank_role_exchange import remaining_tensors, verified_checkpoint

base, shared, first, anchors = diagonal.base, diagonal.shared, diagonal.first, diagonal.anchors
PARENT, PARENT_REPORT = diagonal.PARENT, diagonal.PARENT_REPORT
REPORT = diagonal.REPORT.with_name("k_orphan_rank1")
OUT = diagonal.OUT.with_name(REPORT.name)
ROLE = "archive_checked_rank1"
REFERENCE = diagonal.ROLES[0]
INDEPENDENT_RELATIVE_IMPROVEMENT = 0.10
MIN_LAYERS = 8
MIN_DOMAIN_MSE_IMPROVEMENT = 0.05
BIAS_TOLERANCE = 1e-5


def freeze(devices):
    reference_lock = diagonal.REPORT / "protocol.json"
    construction = diagonal.REPORT / "construction.json"
    reference = base.read(reference_lock)
    copied = base.read(construction)
    if copied["protocol_sha256"] != shared.sha256(reference_lock):
        raise ValueError("Source diagonal arms do not have the frozen original repair")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    source = base.read(diagonal.tiles.C4_ARCHIVE)["train"]["c4_matched"]
    held = {
        "pg19_train": [{"id": r["id"], "source_sha256": r["source_sha256"],
                        "ids": r["ids"][256:256 + diagonal.PREFIX]}
                       for r in base.read(diagonal.tiles.PG_ARCHIVE)["training"]["books"]],
        "c4_train": [{"id": r["id"], "source_sha256": r["original_source_sha256"], "host": r["canonical_host"],
                      "ids": tokenizer.encode(r["text"], add_special_tokens=False).ids[:diagonal.PREFIX]}
                     for r in source[:2]],
    }
    if (any(len(r["ids"]) != diagonal.PREFIX for v in held.values() for r in v) or
            {r["host"] for r in held["c4_train"]} & {r["host"] for r in reference["archive"]["c4_train"]} or
            {r["source_sha256"] for r in held["c4_train"]} &
            {r["source_sha256"] for r in reference["archive"]["c4_train"]}):
        raise ValueError("Archived C4 train examples must be separate documents and PG prefixes separate offsets")
    sources = [Path(__file__), Path(diagonal.__file__), reference_lock, construction, diagonal.tiles.C4_ARCHIVE,
               diagonal.tiles.PG_ARCHIVE, PARENT / diagonal.MANIFEST, PARENT/"overlay.json",
               *(diagonal.OUT / r / diagonal.MANIFEST for r in diagonal.ROLES)]
    lock = {
        "sources_sha256": {str(p): shared.sha256(p) for p in sources}, "devices": [str(d) for d in devices],
        "physical_parameters": diagonal.TARGET, "k_rows_removed": reference["k_rows_removed"],
        "fit": reference["archive"], "separate_train_check": held, "new_corpus_scans": 0,
        "model_input_positions": 2048, "gradient_or_teacher_calls": 0,
        "selection": "Select upper eigendirection of removed K rows under isotropic Gram. "
                     "Analytically threshold the best one-direction Gaussian energy approximation at "
                     "25% MSE reduction vs a trace-preserving diagonal. Fit only its squared scale on the previously "
                     "used PG and C4 archived windows, after BF16 realization. In completely separate archived "
                     "training windows, require each domain to improve that layer's relative RMS energy error "
                     "by at least 10% vs the fixed archived-fit diagonal and absolute bias to grow by no more than "
                     "1e-5 relative energy units. Keep the fixed diagonal fallback elsewhere. Before any original "
                     "dev access, require at least eight rank1 layers and each domain's total MSE across all 27 "
                     "layers to decline at least 5%.",
        "independent_and_utility": "Original developer and independent gates and 60 Wiki plus 5,934 utility "
                                    "in original order. Archive-check success alone does not qualify.",
    }
    path = REPORT / "protocol.json"
    if path.exists():
        if base.read(path) != lock:
            raise ValueError("The archival rank-1 control changed")
    else:
        shared.save(path, lock)
    return lock


def basis(removed):
    values, eigen = torch.linalg.eigh(removed @ removed.T)
    highest = values[-1].clamp_min(1e-12)
    trace = values.sum()
    square = values.square().sum()
    trace_diag_mse = 2 * (square - removed.square().sum(0).square().sum()).clamp_min(1e-16)
    power = (2 * highest + trace) / 3
    rank_mse = 2 * (square - 2 * power * highest + power.square()) + (trace - power).square()
    axis = (eigen[:, -1] @ removed / highest.sqrt())
    axis *= torch.where(axis[axis.abs().argmax()] < 0, -1, 1)
    return (axis * power.sqrt()).bfloat16(), float(highest / trace), float(1 - rank_mse / trace_diag_mse)


def capture(model, choices, windows, modes, measurement):
    active = [None]
    with ExitStack() as scope:
        def hook(i, args, output):
            row = choices[i]
            x = args[0]
            raw = output.float()
            target = raw.index_select(-1, row["ids"]).square().sum(-1)
            denom = raw.square().sum(-1).clamp_min(diagonal.EPS)
            current = {"target": (target / denom).double()}
            if "static" in modes and row["iso_improvement"] >= 0.25:
                base = torch.nn.functional.linear(x, row["direction"][None]).float().squeeze(-1)
                current["static"] = (base.square() / denom).double()
            if "chosen" in modes:
                diag = x.float().square() @ row["fallback"].float().square()
                current["fallback"] = (diag / denom).double()
                if "rank1" in row:
                    value = torch.nn.functional.linear(x, row["rank1"][None]).float().squeeze(-1)
                    current["rank1"] = (value.square() / denom).double()
            measurement[i][active[0]] = current
        for i, row in choices.items():
            scope.callback(row["attn"].k_proj.register_forward_hook(lambda _, a, o, layer=i: hook(layer, a, o)).remove)
        for domain, items in windows.items():
            active[0] = domain
            ids = torch.tensor([r["ids"] for r in items], device=model.get_input_embeddings().weight.device)
            model.model(input_ids=ids, use_cache=False)
            print("K rank1 archived replay", modes, domain, ids.numel(), flush=True)


def prepare(plan, devices):
    model = anchors.load(PARENT, devices)
    choices, projections = diagonal.make_widths(model, plan)
    previous = diagonal.OUT / REFERENCE
    idx = base.read(previous / first.INDEX)["weight_map"]
    for i, row in choices.items():
        projection = row["attn"].k_proj
        active = projection.keep.to(projection.weight.device)
        removed = projection.weight[:len(active)][torch.isin(active, row["ids"])].float()
        row["direction"], row["trace_share"], row["iso_improvement"] = basis(removed)
        key, _ = diagonal.names(i)
        with safe_open(previous / idx[key], framework="pt", device="cpu") as shard:
            row["fallback"] = shard.get_tensor(key)[-1].to(removed.device)

    train = {i: {} for i in choices}
    check = {i: {} for i in choices}
    with shared.olmo_layer_rope(model):
        capture(model, choices, plan["fit"], ("static",), train)
        for i, row in choices.items():
            if row["iso_improvement"] >= 0.25:
                xy = sum(float((v["target"] * v["static"]).mean()) for v in train[i].values())
                xx = sum(float(v["static"].square().mean()) for v in train[i].values())
                row["fit_scale"] = min(4.0, max(0.25, xy / max(xx, 1e-16)))
                row["rank1"] = (row["direction"].float() * math.sqrt(row["fit_scale"])).bfloat16()
        capture(model, choices, plan["separate_train_check"], ("chosen",), check)
    outcomes, switched = {}, []
    for i, row in choices.items():
        by_domain = {}
        for domain, payload in check[i].items():
            target = payload["target"]
            by_domain[domain] = {}
            for key in ("fallback", "rank1"):
                if key in payload:
                    d = payload[key] - target
                    by_domain[domain][key] = {"mse": float(d.square().mean()), "bias": float(d.mean())}
        keep_rank1 = all("rank1" in d and
                         d["rank1"]["mse"] <= (1 - INDEPENDENT_RELATIVE_IMPROVEMENT) ** 2 * d["fallback"]["mse"] and
                         abs(d["rank1"]["bias"]) <= abs(d["fallback"]["bias"]) + BIAS_TOLERANCE
                         for d in by_domain.values())
        if keep_rank1:
            switched.append(i)
        outcomes[str(i)] = {"top_trace_share": row["trace_share"], "analytic_relative_improvement": row["iso_improvement"],
                            "fit_scale": row.get("fit_scale"), "switch": keep_rank1, "held": by_domain}
    improvements = {}
    for domain in plan["separate_train_check"]:
        a = sum(r["held"][domain]["fallback"]["mse"] for r in outcomes.values())
        b = sum(r["held"][domain]["rank1" if r["switch"] else "fallback"]["mse"] for r in outcomes.values())
        improvements[domain] = 1 - b/a
    passed = len(switched) >= MIN_LAYERS and all(v >= MIN_DOMAIN_MSE_IMPROVEMENT for v in improvements.values())
    shared.save(REPORT / "archive_check.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "predevelopment_proxy_passed": passed, "relative_mse_reduction": improvements,
        "rank1_layers": switched, "layers": outcomes,
    })
    print("Predevelopment rank1 proxy", passed, switched, improvements, flush=True)
    if not passed:
        return None
    widths = [l.mlp.intermediate_size for l in model.model.layers]
    weights = {}
    for i, row in choices.items():
        key, gain = diagonal.names(i)
        use_rank = i in switched
        projections["k"][i]["diagonal"] = not use_rank
        row_weight = row["rank1" if use_rank else "fallback"].cpu()
        weights[key] = torch.cat((row["retained_and_sketch"].cpu(), row_weight[None])).contiguous()
        weights[gain] = row["gain"]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.object(diagonal, "OUT", OUT):
        result = diagonal.export(ROLE, weights, widths, projections)
    record = {"role": ROLE, "building": result, "rank1_layers": switched,
              "archive_check_sha256": shared.sha256(REPORT / "archive_check.json")}
    shared.save(REPORT / "construction.json", record)
    return record


def audit(record):
    candidate = OUT / ROLE
    with ExitStack() as scope, patch.object(diagonal.prior.previous, "PARENT", PARENT):
        parent = verified_checkpoint(PARENT, scope)
        current = verified_checkpoint(candidate, scope)
        same, count = remaining_tensors(candidate, parent, current, record["building"])
        if current.parameter_count() != diagonal.TARGET:
            raise ValueError("Wrong rank1 physical parameter count")
        ref = verified_checkpoint(diagonal.OUT / REFERENCE, scope)
        for key in record["building"]["changed_tensors"]:
            a, b = current.tensor(key), ref.tensor(key)
            if "_proj." in key and int(key.split(".")[2]) in record["rank1_layers"]:
                a, b = a[:-1], b[:-1]
            if not diagonal.exact(a, b):
                raise ValueError("Unexpected BF16 values outside the replacement rank1 sketch rows")
    shared.save(REPORT / "physical_audit.json", {"parameters": diagonal.TARGET, "same_files": same,
                                              "unchanged_non_target_tensors": count,
                                              "rank1_layers": record["rank1_layers"]})


@torch.inference_mode()
def run(plan, devices):
    path = REPORT / "construction.json"
    if path.exists():
        record = base.read(path)
    elif (REPORT / "archive_check.json").exists() and not base.read(REPORT / "archive_check.json")["predevelopment_proxy_passed"]:
        record = None
    else:
        record = prepare(plan, devices)
    if not record:
        shared.save(REPORT / "outcome.json", {"selected": None, "archive_proxy": False, "finished": True})
        return
    if (record["archive_check_sha256"] != shared.sha256(REPORT / "archive_check.json") or
            record["building"]["manifest_sha256"] != shared.sha256(OUT / ROLE / diagonal.MANIFEST)):
        raise ValueError("A frozen archive-qualified candidate changed")
    package, here = OUT / ROLE, REPORT / ROLE
    if not (REPORT / "physical_audit.json").exists():
        audit(record)
    tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
    scoring = base.read(shared.REPORT / "protocol.json")
    model = anchors.load(package, devices)
    with shared.olmo_layer_rope(model):
        if not (here / "admission.json").exists():
            with patch.object(diagonal.prior.evaluator, "REPORT", REPORT):
                diagonal.prior.evaluator.native_development(model, ROLE, tokenizer, scoring)
        admitted = base.read(here / "admission.json")["admitted"]
        held = {}
        if admitted:
            if not (here / "holdout.json").exists():
                with patch.object(shared, "REPORT", REPORT):
                    shared.save(here / "holdout.json", shared.evaluate(model, tokenizer, scoring, ROLE, "holdout"))
            held = base.read(here / "holdout.json")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    development = {}
    for task in (*shared.TASKS, "fresh_c4"):
        name = Path("development") / f"{task}.jsonl" if task != "fresh_c4" else Path("fresh_c4.jsonl")
        development[task] = {peer: shared.compare(path / name, here / name) for peer, path in
                             {"parent": PARENT_REPORT, **{r: diagonal.REPORT / r for r in diagonal.ROLES}}.items()}
    shared.save(REPORT / "paired_language.json", {"development": development})
    passed = len(held) == 3 and all(r["passes_2pct"] for r in held.values())
    qualification = None
    if passed:
        with patch.multiple(diagonal.prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            diagonal.prior.evaluator.prior.reference.utility([ROLE], devices)
        qualification = base.read(here / "original_utility/quality_gate_decisions.json")[ROLE]["qualification"]
    shared.save(REPORT / "outcome.json", {"selected": ROLE if admitted else None, "archive_proxy": True,
                          "independent_pass": passed, "original_utility": qualification, "finished": True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    stage = cli.parse_args().stage
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = freeze(devices)
    print("Frozen rank1 K witness", shared.sha256(REPORT / "protocol.json"), flush=True)
    if stage == "run":
        with ExitStack() as stack:
            for d in devices:
                lease = stack.enter_context((base.ROOT.parent / f"cuda{d.index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)
