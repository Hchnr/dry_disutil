"""Transfer the validated gain mask to the unchanged Math3.1 positive-readout body."""

import argparse
from contextlib import nullcontext
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.query_compact import query_weights
from scripts import olmo31_math_forward_length_aligned_qk as exact
from scripts.ifeval_run import sha, verify, write_json
from scripts.prepare_olmo31_math_forward_gain_transfer import REPORT, OUT as CORPUS
from scripts.transfer_qk_plane_mask import STRUCTURE


prior, old, READ = exact.prior, exact.old, exact.READ
WORK = exact.WORK.with_name(REPORT.name)
ROLE = "math_forward_gain_transfer"
OUT, LOCK = WORK / ROLE, REPORT / "protocol.json"
SOURCE = Path("reports/query_compact/query_key_freeze.json")
SOURCE_EVIDENCE = Path("reports/query_compact/frontier_layer_rope.md")
GAIN = 1e-6
SEED, BOOTSTRAP = 48039971, 20000
ARMS = ("seed_support_r16", "full_plane_guard_r32_diag")
THRESHOLDS = {"ppl_interval_upper_pct": 2.0, "fit_max_page_nll": .05, "fit_mean_kl": .002,
              "independent_max_page_nll": .08, "independent_mean_kl": .004}


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for key, digest in p["pins"].items():
            verify(Path(key), digest)
        return p
    first = exact.freeze()
    current = READ(exact.REPORT / "physical_audit.json")
    if not READ(exact.REPORT / "public_quality.json")["qualified_public"]:
        raise ValueError("Need the prior accepted exact-scope checkpoint for comparison")
    source = READ(SOURCE)
    config = Path(source["student"]["folder"]) / "config.json"
    verify(config, source["student"]["hashes"]["config.json"])
    target = Path(first["source"]["path"]) / "config.json"
    verify(target, first["source_metadata"]["config.json"])
    a, b = READ(config), READ(target)
    failures = [k for k in STRUCTURE if a.get(k) != b.get(k)]
    if failures:
        raise ValueError(f"Target differs from original supported architectural axes: {failures}")
    if sha(config.with_name("tokenizer.json")) != first["source_metadata"]["tokenizer.json"]:
        raise ValueError("Both checkpoints must use the same tokenizer")
    files = [Path(__file__), SOURCE, SOURCE_EVIDENCE, config, target, CORPUS, exact.LOCK,
             exact.REPORT / "physical_audit.json", exact.REPORT / "public_quality.json",
             Path("scripts/prepare_olmo31_math_forward_gain_transfer.py")]
    corpus = READ(CORPUS)
    p = first | {"pins": first["pins"] | {str(f): sha(f) for f in files},
                 "fit": corpus["fit"], "check": corpus["check"], "source_mask": str(config),
                 "source_mask_parameters": source["student"]["parameters"], "source_gain_limit": GAIN,
                 "anchor": {"offline_cold_reload": {"parameters": current["physical_parameters"]},
                            "path": current["checkpoint"], "sha256": current["model_sha256"]},
                 "ppl_bootstrap": BOOTSTRAP, "ppl_seed": SEED, "arms": list(ARMS), "gates": THRESHOLDS,
                 "design": "Move the validated 2.691% Q/K gain-only coordinates, not any master weights. Verify gain on "
                           "the exact dense Math3.1 positive-readout teacher and recompute every sketch there. First "
                           "arm copies the support and 16-row uncentered RMS PCA. Second arm uses only complete same-side "
                           "RoPE planes, protects each side's four candidate planes with the largest actual row norm, "
                           "uses sixteen-row alignment and a 32-direction PCA plus analytic diagonal RMS residual. "
                           "Both leave the full Math3.1 positive readout and all other body weights untouched. The arms "
                           "are deterministic, with zero text used to compute weights. Use only new fit books/hosts for "
                           "selection, requiring 2% physical savings, both PPL upper endpoints <= +2%, and fixed worst-page "
                           "and KL buffers. Select the highest physical cut passing FIT. Strict short-doc equality is the "
                           "previous release's metric; this experiment is approximate. Cold-load one standalone pack, "
                           "reproduce FIT and test previously untouched books and hosts with separately frozen long-text "
                           "criteria. Original paired public math/code gates are held until admission."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def options(model, plan):
    config = READ(plan["source_mask"])
    arms = {k: {} for k in ARMS}
    audit = []
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for s, name in exact.sided.SIDE_NAMES.items():
            keep = config[name][i]["keep"]
            w, g = (getattr(attn, f"{s}_{k}").weight for k in ("proj", "norm"))
            possible = exact.sided.erased(keep, w.device) & (g.float().abs() < GAIN)
            pairs = possible.reshape(32, 2, 64).all(1).flatten()
            weights = w.float().square().sum(1)
            norm = weights.reshape(32, 2, 64).amax(1).flatten()
            by_risk = torch.argsort(norm, stable=True)
            permitted = by_risk[pairs[by_risk]]
            additional = permitted[:max(0, len(permitted) - 4) // 8 * 8]
            guarded = torch.zeros_like(pairs)
            guarded[additional] = True
            pm = guarded.reshape(32, 1, 64).expand(32, 2, 64).reshape(-1)
            for name, drop, rank, diagonal in ((ARMS[0], possible, 16, False), (ARMS[1], pm, 33, True)):
                if int(drop.sum()) <= rank:
                    raise ValueError(f"Unprofitable frozen projection {i} {s} {name}")
                v, ng, active = query_weights(w, g, drop, rank, 20261218 + i, diagonal)
                arms[name].setdefault(i, {})[s] = (v, ng, active, rank)
                audit.append({"candidate": name, "layer": i, "projection": s,
                              "deleted_axis_count": int(drop.sum()), "compensation_rows": rank,
                              "diagonal": diagonal, "max_removed_gain": float(g[drop].abs().max()),
                              "raw_weight_energy_removed_fraction": float(weights[drop].sum() / weights.sum())})
    return arms, audit


def activate(model, recipes, name):
    from contextlib import ExitStack

    ctx = ExitStack()
    diagonal = name == ARMS[1]
    for i, sides in recipes.items():
        layer = model.model.layers[i].self_attn
        for s, (weight, gain, keep, rank) in sides.items():
            projection = prior.CompactProjection(weight.shape[1], gain.numel(), keep.tolist(), rank,
                                                 model.device, weight.dtype, diagonal)
            projection.weight = torch.nn.Parameter(weight, requires_grad=False)
            ctx.enter_context(patch.object(layer, f"{s}_proj", projection))
            norm = getattr(layer, f"{s}_norm")
            ctx.enter_context(patch.object(norm, "weight", torch.nn.Parameter(gain, requires_grad=False)))
    return ctx


def aggregate(rows, plan, split):
    gates = plan["gates"]
    result = {}
    for domain in ("pg19_train", "c4_train"):
        docs = [r for r in rows.values() if r["domain"] == domain]
        rng = np.random.default_rng(plan["ppl_seed"])
        index = rng.integers(len(docs), size=(plan["ppl_bootstrap"], len(docs)))
        n = np.array([r["tokens"] for r in docs], dtype=np.int64)
        d = np.array([r["nll_delta_nats"] for r in docs])
        k = np.array([r["kl_nats"] for r in docs])
        simulations = 100 * np.expm1((d * n)[index].sum(1) / n[index].sum(1))
        center = float(100 * np.expm1(np.dot(d, n) / n.sum()))
        band = np.quantile(simulations, [0.025, 0.975]).tolist()
        max_nll, avg_kl = float(d.max()), float(np.dot(k, n) / n.sum())
        result[domain] = {"documents": len(docs), "scored_tokens": int(n.sum()), "ppl_delta_pct": center,
                          "paired_ppl_95_pct": band, "mean_kl": avg_kl, "max_doc_nll": max_nll,
                          "pass": band[1] <= gates["ppl_interval_upper_pct"] and
                                  max_nll <= gates[f"{split}_max_page_nll"] and avg_kl <= gates[f"{split}_mean_kl"]}
    return {"passed": all(r["pass"] for r in result.values()), "domains": result, "documents": rows}


def paired(primary, candidate, data):
    records = {}
    with old.olmo_layer_rope(primary), old.olmo_layer_rope(candidate):
        for r in data:
            a, y = old.language(primary, r)
            b, yy = old.language(candidate, r)
            if not torch.equal(y, yy):
                raise ValueError("Different scored target positions")
            delta = a - b
            records[r["id"]] = {"domain": r["domain"], "tokens": y.numel(),
                                "nll_delta_nats": float(delta.gather(-1, y).double().mean()),
                                "kl_nats": float((a.exp() * delta).sum(-1, dtype=torch.float64).mean())}
    return records


def physical(plan, name, bank):
    # The shared sided exporter encodes one diagonal row whenever rank is nonzero.
    # Override only this encoding and its audited tensor rows for the legacy pure PCA arm.
    source = Path(plan["source"]["path"])
    from safetensors import safe_open
    from safetensors.torch import save_file
    from shutil import copyfile
    from drydistill.query_compact import read_weights

    partial = OUT.with_name(OUT.name + ".partial")
    partial.mkdir()
    raw = read_weights(source)
    saved = dict(raw)
    config = READ(source / "config.json")
    changed, diagonal = {}, name == ARMS[1]
    for s, key in exact.sided.SIDE_NAMES.items():
        shape = []
        for i in range(len(config["layer_types"])):
            w, gain, keep, rank = bank[i][s]
            root = f"model.layers.{i}.self_attn.{s}"
            wp, gp = root + "_proj.weight", root + "_norm.weight"
            if not torch.equal(w[:len(keep)].view(torch.int16), raw[wp][keep].view(torch.int16)):
                raise ValueError("A retained Q/K coefficient changed")
            if not torch.equal(gain[keep].view(torch.int16), raw[gp][keep].view(torch.int16)):
                raise ValueError("A retained Q/K gain changed")
            saved[wp], saved[gp] = w, gain
            changed[wp] = {"old_rows": 4096, "stored_rows": len(w), "active_rows": len(keep), "rank": rank}
            changed[gp] = {"norm_weight": True}
            shape.append({"keep": keep.tolist(), "rank": rank, "diagonal": diagonal})
        config[key] = shape
    for f in set(plan["source_metadata"]) - {"config.json", "model.safetensors.index.json"}:
        copyfile(source / f, partial / f)
    write_json(partial / "config.json", config)
    save_file(saved, partial / "model.safetensors", metadata={"format": "pt"})
    with safe_open(partial / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            if not torch.equal(f.get_tensor(key).view(torch.int16), saved[key].view(torch.int16)):
                raise ValueError(f"Exported tensor {key} differs")
    count = sum(w.numel() for w in saved.values())
    cut = exact.sided.anchor.change_size(bank)
    if count != plan["source"]["parameters"] - cut or "lm_head.weight" in changed:
        raise ValueError("Unexpected physical weight budget or readout difference")
    result = {"checkpoint": str(OUT), "physical_parameters": count, "parameters_removed": cut,
              "selected_role": name, "whole_output_head_bit_exact": True,
              "tokenizer_sha256": sha(partial / "tokenizer.json"), "protocol_sha256": sha(LOCK),
              "model_sha256": sha(partial / "model.safetensors"), "tensor_changes": changed}
    write_json(partial / "mapping.json", result | {"checkpoint": "."})
    partial.rename(OUT)
    result["directory_bytes"] = sum(p.stat().st_size for p in OUT.iterdir())
    write_json(REPORT / "physical_audit.json", result)
    return result


@torch.inference_mode()
def build(plan, device):
    path = Path(plan["source"]["path"])
    for f, v in plan["source"]["shards"].items():
        verify(path / f, v)
    parent = prior.compression_nll.load_checkpoint(path, device)
    arms, audit = options(parent, plan)
    results = {}
    with old.olmo_layer_rope(parent):
        gold, _ = old.baseline(parent, plan["fit"], False)
        for name in ARMS:
            used = exact.sided.anchor.change_size(arms[name])
            if used / plan["source"]["parameters"] < .02:
                raise ValueError(f"The proposed {name} skip falls below 2% physical reduction")
            with activate(parent, arms[name], name):
                scores = old.measure(parent, plan["fit"], gold, {}, {}, {})
            results[name] = aggregate(scores, plan, "fit") | {"parameters_removed": used}
            print("Approximate mask FIT", name, used, results[name]["passed"], results[name]["domains"], flush=True)
    eligible = [k for k in ARMS if results[k]["passed"]]
    winner = max(eligible, key=lambda k: results[k]["parameters_removed"]) if eligible else None
    write_json(REPORT / "qualification.json", {"protocol_sha256": sha(LOCK), "models": results,
               "selected_role": winner, "weight_diagnostics": audit})
    del gold
    if not winner:
        write_json(REPORT / "admission.json", {"qualification_pass": False, "independent_pass": False})
        return
    bank = {i: {s: (v.cpu(), g.cpu(), k.cpu(), r) for s, (v, g, k, r) in grp.items()} for i, grp in arms[winner].items()}
    del arms
    result = physical(plan, winner, bank)
    del bank
    gc.collect()
    torch.cuda.empty_cache()
    student = prior.load_variable(OUT, device)
    if sum(p.numel() for p in student.parameters()) != result["physical_parameters"]:
        raise ValueError("Native cold load did not keep frozen physical shapes")
    cold = aggregate(paired(parent, student, plan["fit"]), plan, "fit")
    warm = results[winner]["documents"]
    matches = all(abs(a[k] - warm[key][k]) < 1e-13 for key, a in cold["documents"].items()
                  for k in ("nll_delta_nats", "kl_nats"))
    write_json(REPORT / "cold_qualification.json", cold | {"model_sha256": result["model_sha256"],
               "cold_scores_match_native_fit": matches, "physical_parameters": result["physical_parameters"]})
    if not (cold["passed"] and matches):
        raise ValueError("Cold numerical FIT differs from in-memory selection")
    check = aggregate(paired(parent, student, plan["check"]), plan, "independent")
    write_json(REPORT / "independent_text.json", check | {"model_sha256": result["model_sha256"]})
    write_json(REPORT / "admission.json", {"qualification_pass": True, "independent_pass": check["passed"],
               "selected_role": winner, "model_sha256": result["model_sha256"],
               "physical_parameters": result["physical_parameters"]})
    print("Approximate calibrated-text independent", check["passed"], check["domains"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "build", "math", "code", "report"))
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    else:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        device = torch.device("cuda", args.device)
        if args.stage != "report":
            torch.cuda.set_device(device)
        lease = old.archive.base.ROOT.parent / f"cuda{args.device}.lease"
        with (lease.open("a") if args.stage != "report" else nullcontext()) as lease_file:
            if lease_file is not None:
                fcntl.flock(lease_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.multiple(prior, REPORT=REPORT, WORK=WORK, OUT=OUT, LOCK=LOCK, ROLE=ROLE), patch.object(
                prior, "Tokenizer", Tokenizer, create=True,
            ):
                if args.stage == "build":
                    build(plan, device)
                elif args.stage == "report":
                    prior.final(plan)
                else:
                    prior.suite(plan, args.stage, device)
