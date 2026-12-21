"""Physically remove rank192 K rows with zero Q support, preserving an energy sketch."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import olmo32b_vo_nonlinear_tiles as tiles
from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint
from olmo32b_gqa_bounded_axes import axis_views, plane_views

ranked, prior = tiles.ranked, tiles.prior
base, shared, first, anchors = ranked.base, ranked.shared, ranked.first, ranked.anchors
PARENT, PARENT_REPORT, MANIFEST = tiles.PARENT, tiles.PARENT_REPORT, ranked.MANIFEST
REPORT = tiles.REPORT.with_name("k_orphan_energy")
OUT = tiles.OUT.with_name(REPORT.name)
ROLES = ("archived_fit_energy", "weight_trace_energy")
EPS = 1e-8
PREFIX = 256
COST = 5120
EXPECTED_ERASED, EXPECTED_SKETCHES = 141, 27
TARGET = ranked.TARGET - COST * (EXPECTED_ERASED - EXPECTED_SKETCHES)
PARENT_INDEX = first.INDEX


def names(layer):
    prefix = f"model.layers.{layer}.self_attn."
    return prefix + "k_proj.weight", prefix + "k_norm.weight"


def read_support(projections):
    removed = []
    for side, width, rank, diag in (("q", 5120, 17, True), ("k", 1024, 16, False)):
        entries = projections[side]
        absent = torch.ones((64, width), dtype=torch.bool)
        if len(entries) != 64 or any(entry["rank"] != rank or entry["diagonal"] != diag for entry in entries):
            raise ValueError("The native parent Q/K projection layout changed")
        for i, entry in enumerate(entries):
            absent[i, entry["keep"]] = False
        removed.append(absent)
    q, k = plane_views(*removed, 64, 40, 8, 128)
    missing_query = q.all(dim=(-2, -1))
    orphan = (~k) & missing_query[..., None]
    orphans = axis_views(q, orphan)[1]
    return {i: torch.where(mask)[0].tolist() for i, mask in enumerate(orphans) if mask.any()}


def freeze(devices):
    predecessor = ranked.REPORT / "outcome.json"
    if (base.read(predecessor) != {"selected": ranked.ROLES[1], "independent_pass": True,
                                 "original_utility": "pass", "finished": True} or
            base.read(PARENT / MANIFEST)["physical_parameters"] != ranked.TARGET):
        raise ValueError("A fully qualified rank192 parent is required")
    projections = base.read(PARENT / "overlay.json")["projections"]
    orphan = read_support(projections)
    choice = {i: js for i, js in orphan.items() if len(js) >= 2}
    if (sum(map(len, orphan.values())) != 144 or len(orphan) != 30 or
            sum(map(len, choice.values())) != EXPECTED_ERASED or len(choice) != EXPECTED_SKETCHES):
        raise ValueError("Unexpected physical capacity of the zero-support constraint")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    pg = [{"id": r["id"], "source_sha256": r["source_sha256"], "ids": r["ids"][768:768 + PREFIX]}
          for r in base.read(tiles.PG_ARCHIVE)["training"]["books"]]
    source = base.read(tiles.C4_ARCHIVE)["train"]["c4_matched"]
    c4 = [{"id": r["id"], "source_sha256": r["original_source_sha256"], "host": r["canonical_host"],
           "ids": tokenizer.encode(r["text"], add_special_tokens=False).ids[:PREFIX]} for r in source[2:4]]
    if (len(pg) != 2 or len(c4) != 2 or len({r["host"] for r in c4}) != 2 or
            any(len(r["ids"]) != PREFIX for r in pg + c4) or
            any(not r["id"].startswith("official-c4-en-train-00000/") for r in c4)):
        raise ValueError("Expected fixed PG train IDs and disjoint official C4 train sources")
    sources = [Path(__file__), Path(tiles.__file__), Path(ranked.__file__), Path(prior.previous.exporter.__file__),
               Path(anchors.__file__), Path("src/drydistill/query_compact.py"), tiles.PG_ARCHIVE, tiles.C4_ARCHIVE,
               PARENT / MANIFEST, PARENT / "overlay.json", PARENT / PARENT_INDEX, PARENT / "tokenizer.json",
               predecessor, ranked.REPORT / "physical_axis_audit.json", shared.REPORT / "protocol.json",
               first.accepted.GLOBAL / "protocol.json"]
    lock = {
        "devices": [str(d) for d in devices], "parent": str(PARENT), "role_precedence": list(ROLES),
        "sources_sha256": {str(p): shared.sha256(p) for p in sources},
        "available_k_rows": {str(i): js for i, js in orphan.items()},
        "k_rows_removed": {str(i): js for i, js in choice.items()},
        "actual_physical_parameters": TARGET, "physical_rows_saved": EXPECTED_ERASED - EXPECTED_SKETCHES,
        "new_train_corpus_scans": 0, "new_training_texts": 0, "teacher_or_gradient_calls": 0,
        "archived_student_input_positions_replayed": (len(pg) + len(c4)) * PREFIX,
        "archive": {"pg19_train": pg, "c4_train": c4},
        "precision": "BF16 native inference, original parent tokens, 40 Q heads, 8 KV groups of width 128.",
        "support": "Certify an eligible key axis against all five sharing Q heads and both coordinates of "
                   "its RoPE plane. Drop all 141 eligible rows from the 27 layers with >=2 eligible rows, "
                   "register zero gain at removed K axes, and reserve one additional K energy row per such layer. "
                   "Keep every old retained K weight row and all 16 old K sketch rows bit-identical.",
        "weight_trace": "Use an isotropic diagonal approximation to the added removed-row Gram. "
                        "Per input coordinate store sqrt(sum_i W_removed[i,j]^2) in BF16.",
        "fit": "Use the same diagonal design, scale its squared energy once per layer by a factor in "
               "[0.25,4] minimizing mean squared error relative to the parent's exact removed raw K energy "
               "divided by actual total K energy, equal by train domain, no CE labels. Return sqrt(scale) "
               "times the pre-rounded diagonal row and round to BF16. Estimate coefficient using the "
               "unrounded diagonal energy; report realized BF16 differences on the original archived inputs.",
        "gate": "Strictly reload both physical candidates through the original anchored bundle loader "
                "and run unchanged three development panels and native parity. The first passing role "
                "enters the original independent language and original 60 Wiki plus 5,934 utility only "
                "after the unchanged preceding decisions.",
    }
    path = REPORT / "protocol.json"
    if path.exists():
        if base.read(path) != lock:
            raise ValueError("Frozen dead-K protocol changed")
    else:
        shared.save(path, lock)
    return lock


def make_widths(model, plan):
    choices = {}
    probes = base.read(PARENT / "overlay.json")["projections"]
    for key, js in plan["k_rows_removed"].items():
        i = int(key)
        attn = model.model.layers[i].self_attn
        k, q = attn.k_proj, attn.q_proj
        width = k.keep.numel()
        device = k.weight.device
        ids = torch.tensor(js, device=device)
        keep = k.keep.to(device)
        remove = torch.isin(keep, ids)
        if int(remove.sum()) != len(ids) or k.rank != 16 or k.diagonal:
            raise ValueError("An orphan K row was not physically retained")
        qo, _ = plane_views(attn.q_norm.weight.detach().cpu()[None], torch.zeros(1, 1024), 1, 40, 8, 128)
        for j in js:
            group, axis = divmod(j, 128)
            if torch.count_nonzero(qo[0, group, axis % 64]):
                raise ValueError("A supposedly orphaned key axis affects an active RoPE query")
        k_old = k.weight.detach()
        diagonal = k_old[:width][remove].float().square().sum(0).sqrt()
        k_new = torch.cat((k_old[:width][~remove], k_old[width:])).contiguous()
        gain = attn.k_norm.weight.detach().clone()
        gain.index_fill_(0, ids, 0)
        choices[i] = {"attn": attn, "ids": ids, "diag": diagonal, "retained_and_sketch": k_new,
                      "gain": gain.cpu().contiguous(), "measurements": {}}
        probes["k"][i] = {"keep": keep[~remove].tolist(), "rank": 17, "diagonal": True}
    return choices, probes


def fit_energy(model, plan, choices):
    active = [None]
    with ExitStack() as scopes:
        def measure(layer, _module, args, output):
            row = choices[layer]
            hidden = args[0].float()
            raw = output.float()
            source = raw.index_select(-1, row["ids"]).square().sum(-1)
            denom = raw.square().sum(-1).clamp_min(EPS)
            desired = (source / denom).double()
            design = (hidden.square() @ row["diag"].square() / denom).double()
            data = row["measurements"]
            if active[0] in data:
                raise ValueError("A fixed train archive was seen more than once")
            data[active[0]] = {"desired": desired, "design": design, "hidden_square": hidden.square(),
                               "denominator": denom}
        for i, row in choices.items():
            scopes.callback(row["attn"].k_proj.register_forward_hook(
                lambda m, a, o, layer=i: measure(layer, m, a, o)).remove)
        for domain, windows in plan["archive"].items():
            active[0] = domain
            tokens = torch.tensor([w["ids"] for w in windows], device=model.get_input_embeddings().weight.device)
            model.model(input_ids=tokens, use_cache=False)
            print("Replay archived K denominator", domain, tokens.numel(), flush=True)

    receipts = {}
    for i, row in choices.items():
        data = row.pop("measurements")
        cross = sum(float((r["desired"] * r["design"]).mean()) for r in data.values())
        square = sum(float(r["design"].square().mean()) for r in data.values())
        if not math.isfinite(cross) or not math.isfinite(square) or not square > 0:
            raise ValueError("Invalid domain-equal K sketch fit")
        scale = min(4.0, max(0.25, cross / square))
        diagonal = {"archived_fit_energy": (row["diag"] * math.sqrt(scale)).bfloat16(),
                    "weight_trace_energy": row["diag"].bfloat16()}
        metrics = {}
        for role, d in diagonal.items():
            metrics[role] = {}
            for bucket, r in data.items():
                pred = r["hidden_square"] @ d.float().square() / r["denominator"]
                error = pred - r["desired"]
                metrics[role][bucket] = {"rms_relative_squared_k_energy_error": float(error.square().mean().sqrt()),
                                         "mean_signed_relative_squared_k_energy_error": float(error.mean()),
                                         "target_relative_mean": float(r["desired"].mean())}
        row["diagonal"] = {k: x.cpu().contiguous() for k, x in diagonal.items()}
        row["retained_and_sketch"] = row["retained_and_sketch"].cpu().contiguous()
        receipts[str(i)] = {"fit_scale": scale, "archived_energy_metrics": metrics}
    return receipts


def export(role, weights, widths, projections):
    exporter = prior.previous.exporter
    stage = OUT / ".k_staging"
    dest = OUT / role
    if not dest.exists():
        staging = stage / role
        if not staging.exists():
            with patch.multiple(exporter, PARENT=PARENT, OUT=stage, ROLE=role):
                exporter.export({"parameters": TARGET}, weights, widths)
        overlay = base.read(staging / "overlay.json")
        shared.save(staging / "overlay.json", overlay | {"projections": projections})
        manifest = base.read(staging / MANIFEST)
        manifest["files"]["overlay.json"] = shared.sha256(staging / "overlay.json")
        shared.save(staging / MANIFEST, manifest)
        staging.rename(dest)
    index = base.read(dest / PARENT_INDEX)["weight_map"]
    for key, value in weights.items():
        with safe_open(dest / index[key], framework="pt", device="cpu") as shard:
            if not exact(value, shard.get_tensor(key)):
                raise ValueError("Saved K rows or gains disagree with the frozen probe")
    if base.read(dest / "overlay.json")["projections"] != projections:
        raise ValueError("Saved projection metadata disagree with the frozen probe")
    return {"manifest_sha256": shared.sha256(dest / MANIFEST), "changed_tensors": sorted(weights),
            "rewritten_shards": sorted({index[key] for key in weights})}


def build(plan, devices):
    model = anchors.load(PARENT, devices)
    choices, projections = make_widths(model, plan)
    with shared.olmo_layer_rope(model):
        metrics = fit_energy(model, plan, choices)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    summary = {}
    for role in ROLES:
        weights = {}
        for i, row in choices.items():
            key, gain = names(i)
            weights[key] = torch.cat((row["retained_and_sketch"], row["diagonal"][role][None])).contiguous()
            weights[gain] = row["gain"]
        summary[role] = export(role, weights, widths, projections)
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                                             "roles": summary, "metrics": metrics})


def audit(plan, build):
    result = {}
    previous = base.read(PARENT / "overlay.json")["projections"]
    with ExitStack() as context, patch.object(prior.previous, "PARENT", PARENT):
        parent = verified_checkpoint(PARENT, context)
        for role, receipt in build["roles"].items():
            package = OUT / role
            manifest = package / MANIFEST
            if shared.sha256(manifest) != receipt["manifest_sha256"]:
                raise ValueError("Incorrect native physical candidate")
            projection = base.read(package / "overlay.json")["projections"]
            if projection["q"] != previous["q"]:
                raise ValueError("Q projection metadata changed")
            with ExitStack() as scope:
                candidate = verified_checkpoint(package, scope)
                count = candidate.parameter_count()
                if count != TARGET:
                    raise ValueError("The frozen physical savings were not realized")
                same, unaffected = remaining_tensors(package, parent, candidate, receipt)
                for key, indices in plan["k_rows_removed"].items():
                    i = int(key)
                    old = previous["k"][i]["keep"]
                    new = [j for j in old if j not in indices]
                    if projection["k"][i] != {"keep": new, "rank": 17, "diagonal": True}:
                        raise ValueError("Loaded K support and denominator differ from the frozen compact plan")
                    w, gain = names(i)
                    old_weight, new_weight = parent.tensor(w), candidate.tensor(w)
                    rows = torch.tensor([j not in indices for j in old] + [True] * 16)
                    if not exact(old_weight[rows], new_weight[:-1]):
                        raise ValueError("An active K row or original K sketch row changed")
                    expected = parent.tensor(gain).clone()
                    expected[indices] = 0
                    if not exact(expected, candidate.tensor(gain)):
                        raise ValueError("BF16 K gain changed outside the certified orphan support")
                result[role] = {"physical_parameters": count, "removed_k_rows": EXPECTED_ERASED,
                                "new_diagonal_energy_rows": EXPECTED_SKETCHES,
                                "saved_parameters": parent.parameter_count() - count,
                                "manifest_sha256": receipt["manifest_sha256"],
                                "nontarget_tensors_in_written_shards_bit_exact": unaffected,
                                "inherited_same_files": same}
    shared.save(REPORT / "physical_audit.json", {"construction_sha256": shared.sha256(REPORT / "construction.json"),
                                              "roles": result})


def comparisons(protocol, selected, held):
    dev, holdout = {}, {}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("development") / f"{task}.jsonl" if task != "fresh_c4" else Path("fresh_c4.jsonl")
        dev[task] = {role: shared.compare(PARENT_REPORT / rel, REPORT / role / rel) for role in ROLES}
        dev[task]["fit_vs_weight_trace"] = shared.compare(REPORT / ROLES[1] / rel, REPORT / ROLES[0] / rel)
    if held:
        for task in protocol["holdout_settings"]:
            rel = Path("holdout") / f"{task}.jsonl"
            holdout[task] = shared.compare(PARENT_REPORT / rel, REPORT / selected / rel)
    shared.save(REPORT / "paired_language.json", {"development": dev, "independent": holdout})


@torch.inference_mode()
def run(plan, devices, stage):
    record = REPORT / "construction.json"
    outcome = REPORT / "outcome.json"
    if stage == "audit":
        audit(plan, base.read(record))
        return
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    if not record.exists():
        build(plan, devices)
    construction = base.read(record)
    if (construction["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or
            any(entry["manifest_sha256"] != shared.sha256(OUT / role / MANIFEST)
                for role, entry in construction["roles"].items())):
        raise ValueError("The locked candidate changed before development")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    scoring = base.read(shared.REPORT / "protocol.json")
    for role in ROLES:
        if (REPORT / role / "admission.json").exists():
            continue
        model = anchors.load(OUT / role, devices)
        with shared.olmo_layer_rope(model), patch.object(prior.evaluator, "REPORT", REPORT):
            prior.evaluator.native_development(model, role, tokenizer, scoring)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    selected = next((role for role in ROLES if base.read(REPORT / role / "admission.json")["admitted"]), None)
    lock = {"selected": selected, "admission_sha256": {r: shared.sha256(REPORT / r / "admission.json") for r in ROLES}}
    target = REPORT / "selection.json"
    if target.exists() and base.read(target) != lock:
        raise ValueError("The earlier development selection changed")
    if not target.exists():
        shared.save(target, lock)
    held = {}
    if selected:
        path = REPORT / selected / "holdout.json"
        if not path.exists():
            model = anchors.load(OUT / selected, devices)
            with patch.object(shared, "REPORT", REPORT), shared.olmo_layer_rope(model):
                shared.save(path, shared.evaluate(model, tokenizer, scoring, selected, "holdout"))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        held = base.read(path)
    comparisons(scoring, selected, held)
    passed = len(held) == 3 and all(v["passes_2pct"] for v in held.values())
    qualification = None
    if passed:
        with patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([selected], devices)
        qualification = base.read(REPORT / selected / "original_utility/quality_gate_decisions.json")[selected]["qualification"]
    shared.save(outcome, {"selected": selected, "independent_pass": passed,
                          "original_utility": qualification, "finished": True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    stage = cli.parse_args().stage
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = freeze(devices)
    print("Frozen orphan K", shared.sha256(REPORT / "protocol.json"), "physical parameters", TARGET, flush=True)
    if stage == "audit":
        torch.set_num_threads(4)
        run(plan, devices, stage)
    elif stage == "run":
        with ExitStack() as session:
            for where in [REPORT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)]:
                lease = session.enter_context(where.open("a"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices, stage)
