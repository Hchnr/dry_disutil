"""Evaluate a separate approximate OLMo B2 K-padding runtime and public-text quality."""

import argparse
import fcntl
import hashlib
import itertools
import json
import random
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import confirm_olmo_b2_rms_long_requests as inherited
import numpy as np
import probe_olmo_b2_k_output_padding as isolated
import torch
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_padded_k import ALIGNMENT, PREFILL_SHAPE, CompactOlmo3PaddedKPrefillPairs
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

old, current, prior = inherited.old, inherited.current, inherited.earlier
anchor = prior.anchor
ROOT = inherited.ROOT.parent / "matched_b2_approximate_padded_k"
LOCK = ROOT / "protocol.json"
ARMS = ("teacher", "original", "grouped")
LENGTH = PREFILL_SHAPE[1]
SEED = 202612191837
DOCUMENTS_PER_COHORT = 32
QUALITY = {"mean_native_to_candidate_kl_nats": 0.002, "p95_native_to_candidate_kl_nats": 0.01,
           "stable_margin": 0.50, "allowed_stable_argmax_changes": 0,
           "maximum_relative_ppl_added_ci_upper_percent": 0.25, "maximum_ppl_vs_dense_ci_upper_percent": 2.0}


def quality_cases(origin):
    excluded, known_windows, sources = current.known_runtime_inputs()
    for blob in (origin["cases"], inherited.scalar.freeze()["cases"]):
        for case in blob.values():
            for row in case["requests"]:
                excluded.add(row["id"])
                known_windows.update(prior.windows(row["ids"]))
    compressed = set(current.prior.read(current.prior.ROOT / "plan.json")["selected_ids"])
    archive = current.prior.read(prior.C4_LOCK)
    manifest = current.prior.read(prior.PG_MANIFEST)["wiki_pg19_test"]
    current.prior.verify(current.PG, manifest["sha256"])
    tok = Tokenizer.from_file(str(Path(origin["models"]["teacher"]["path"]) / "tokenizer.json"))
    pools = {"c4": archive["fresh_c4"]["records"] + archive["previous_c4"]["records"],
             "pg19": list(read_jsonl(current.PG))}
    result = {}
    for name, rows in pools.items():
        selected, families = [], set()
        ordered = sorted(rows, key=lambda r: hashlib.sha256(f"olmo-b2-padded-k-quality/{name}/{r['id']}".encode()).digest())
        for row in ordered:
            if row["id"] in excluded:
                continue
            if name == "c4":
                source = {"host": row["host"], "text_sha256": row["text_sha256"]}
                family = row["host"]
            else:
                source = manifest["books"][row["id"]]
                family = source["source"]
            ids = (row.get("ids") or tok.encode(row["text"], add_special_tokens=False).ids)[:LENGTH]
            fragments = set(prior.windows(ids))
            positions = [i for i, token in enumerate(ids) if token in compressed]
            if len(ids) != LENGTH or family in families or not fragments.isdisjoint(known_windows) or not positions:
                continue
            selected.append({"id": row["id"], "ids": ids, "source": source, "compressed_positions": positions})
            families.add(family)
            known_windows.update(fragments)
            excluded.add(row["id"])
            if len(selected) == DOCUMENTS_PER_COHORT:
                break
        if len(selected) != DOCUMENTS_PER_COHORT:
            raise ValueError(f"Unable to pin {DOCUMENTS_PER_COHORT} matched-length {name} documents")
        result[name] = selected
    return result, sources


def freeze():
    if LOCK.exists():
        result = current.prior.read(LOCK)
        for p, digest in result["sources_sha256"].items():
            current.prior.verify(Path(p), digest)
        return result
    origin = inherited.freeze()
    _, padding = isolated.freeze()
    documents, archives = quality_cases(origin)
    files = (Path(__file__), Path("src/drydistill/olmo3_b2_padded_k.py"), inherited.LOCK, isolated.LOCK,
             isolated.ROOT / "result.json", Path(isolated.__file__), prior.C4_LOCK, prior.PG_MANIFEST, current.PG)
    rounds = [{"kind": "real", "order": list(p + p[::-1])} for p in itertools.permutations(ARMS)] * 2
    warmup = rounds[:2]
    rounds += [{"kind": "sham", "order": list(p)} for p in ("ABBA", "BAAB")] * 2
    random.Random(SEED).shuffle(rounds)
    result = {"sources_sha256": origin["sources_sha256"] | archives | {str(p): sha256(p) for p in files},
              "parent_sha256": sha256(inherited.LOCK), "padding_probe_sha256": sha256(isolated.LOCK),
              "models": origin["models"], "policy": origin["policy"], "cases": origin["cases"],
              "documents": documents, "shape": list(PREFILL_SHAPE), "alignment": ALIGNMENT,
              "prior_local_layers": padding["layers"], "quality_guard": QUALITY,
              "readiness": origin["readiness"], "delivery": origin["delivery"],
              "request_upper_limit_percent": 5.0, "rounds": rounds, "warmup": warmup,
              "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
              "scope": "Separate approximate runtime for B2x1280 only. Pad compact K to 64 rows, read native "
                       "logical coordinates through the padded output's physical stride, retain fixed coordinate "
                       "and normalization kernels. Teacher and original require native eager bitwise parity. "
                       "Under forced and mirror-forced suffixes check native-to-approx and approx eager-to-graph "
                       "full logits before profiling. On natural greedy sequences report ID agreement "
                       "empirically with no reference-implementation or task-correctness claim. "
                       "Independent public text holdout takes first 1280 tokens per distinct document, "
                       "first token unscored. Run the same B2 prefill geometry for each role and calculate "
                       "next-token NLL on all other positions before any quality claim."}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, result)
    return result


def forced_metrics(reference, candidate, eos_token_id):
    a, b = (x["logits"].flatten(0, -2).to(torch.float32) for x in (reference, candidate))
    finite = bool(a.isfinite().all() and b.isfinite().all())
    identical_shape = a.shape == b.shape and (reference["prefix_length"], reference["final_length"]) == (
        candidate["prefix_length"], candidate["final_length"])
    if not finite or not identical_shape:
        return {"finite": finite, "shape_and_lengths": identical_shape, "guard": False}
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    kl = (log_a.exp() * (log_a - log_b)).sum(-1).clamp_min_(0)
    for index in eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]:
        if index is not None:
            a[:, index] = b[:, index] = -torch.inf
    top = a.topk(2, dim=-1)
    margin = top.values[:, 0] - top.values[:, 1]
    other = b.gather(-1, top.indices)
    change = (margin - (other[:, 0] - other[:, 1])).abs()
    stable = margin >= QUALITY["stable_margin"]
    stable_disagree = int((stable & (top.indices[:, 0] != b.argmax(-1))).sum())
    result = {"finite": finite, "shape_and_lengths": identical_shape, "count": int(kl.numel()),
              "mean_kl_nats": float(kl.mean()), "p95_kl_nats": float(kl.quantile(.95)), "max_kl_nats": float(kl.max()),
              "p95_abs_logit_margin_change": float(change.quantile(.95)),
              "stable_margin_count": int(stable.sum()), "stable_argmax_changes": stable_disagree,
              "all_argmax_changes": int((top.indices[:, 0] != b.argmax(-1)).sum())}
    result["guard"] = (result["mean_kl_nats"] <= QUALITY["mean_native_to_candidate_kl_nats"]
                       and result["p95_kl_nats"] <= QUALITY["p95_native_to_candidate_kl_nats"]
                       and stable_disagree <= QUALITY["allowed_stable_argmax_changes"])
    return result


def make_graphs(t, s, cpu, mirror, policy):
    result = {"teacher": anchor.HandoffGraph(t, cpu, mirror, policy, attached=True)}
    for name, runtime in (("original", CompactOlmo3RMSScalarWritePairs), ("grouped", CompactOlmo3PaddedKPrefillPairs)):
        with patch.object(anchor, "CompactOlmo3B2Pairs", runtime):
            result[name] = anchor.HandoffGraph(s, cpu, mirror, policy, attached=True)
        print("captured", name, flush=True)
    return result


def equivalence(graphs, cpu, mirror, forced, length):
    evidence = {r: {} for r in ARMS}
    comparisons = {}
    tagged = (("forced", cpu, forced), ("mirror_forced", mirror, forced.flip(1).contiguous()),
              ("free", cpu, None))
    for name, inputs, suffix in tagged:
        for keys in (("teacher",), ("original", "grouped")):
            weight = graphs[keys[0]].w
            dev = weight.model.device
            tokens = old.prior.common.upload(inputs, dev)
            weight.install(False)
            eager = old.prior.native_trace(weight.model, tokens, suffix)
            eager_padded = None
            if len(keys) > 1 and suffix is not None:
                with graphs["grouped"].compact.active():
                    eager_padded = old.prior.native_trace(weight.model, tokens, suffix)
            weight.install(True)
            traces = {}
            for role in keys:
                g = graphs[role]
                traces[role] = anchor.trace(g.model, g.prefill, g.decode, inputs, suffix)
                evidence[role][name] = anchor.parity_trace(eager, traces[role])
            if len(keys) == 1:
                continue
            actual = traces["grouped"]
            reference = traces["original"]
            if eager_padded is not None:
                eos = weight.model.config.eos_token_id
                comparisons[name] = {"native_to_padded_graph": forced_metrics(eager, actual, eos),
                                     "padded_eager_to_graph": forced_metrics(eager_padded, actual, eos),
                                     "padded_exact_self": anchor.parity_trace(eager_padded, actual)}
            else:
                same = (reference["ids"] == actual["ids"]).reshape(-1, 2)
                leading = [int(column.int().cumprod(0).sum()) for column in same.T]
                comparisons[name] = {"same_id_positions": int(same.sum()), "all_id_positions": same.numel(),
                                     "same_first_ids": same[0].tolist(), "matching_prefix_length": leading}
    strict = all(current.proof_ok(x, 2, length) for name in ("teacher", "original") for x in evidence[name].values())
    good = all(comparisons[s][k]["guard"] for s in ("forced", "mirror_forced")
               for k in ("native_to_padded_graph", "padded_eager_to_graph"))
    return strict and good, evidence, comparisons


def token_nll(weight, runtime, cpu):
    model = weight.model
    tokens = old.prior.common.upload(cpu, model.device)
    weight.install(False)
    with runtime.active() if runtime is not None else ExitStack():
        output = model(input_ids=tokens, use_cache=False, logits_to_keep=0).logits
    if output.shape[:2] != tokens.shape or output.dtype != torch.bfloat16:
        raise ValueError("Unexpected native whole-document logit geometry")
    pieces = []
    for start in range(0, LENGTH - 1, 128):
        stop = min(LENGTH - 1, start + 128)
        x = output[:, start:stop].float()
        y = tokens[:, start + 1:stop + 1]
        selected = x.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        pieces.append(x.logsumexp(-1) - selected)
    nll = torch.cat(pieces, dim=-1).double()
    if not nll.isfinite().all():
        raise ValueError("Nonfinite public-text losses")
    return nll.cpu()


def nll_summary(rows, plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draw = rng.integers(len(rows), size=(plan["bootstrap_replicates"], len(rows)))
    average = {role: np.array([r["nll"][role] / r["count"] for r in rows]) for role in ARMS}
    result = {"documents": len(rows), "tokens": sum(r["count"] for r in rows),
              "ppl": {key: float(np.exp(arr.mean())) for key, arr in average.items()}}
    for key, per_doc in (("padded_vs_native", average["grouped"] - average["original"]),
                         ("padded_vs_teacher", average["grouped"] - average["teacher"]),
                         ("native_vs_teacher", average["original"] - average["teacher"])):
        interval = 100 * np.expm1(np.quantile(per_doc[draw].mean(1), [.025, .975]))
        result[key] = {"relative_ppl_percent": float(100 * np.expm1(per_doc.mean())), "ci95_percent": interval.tolist(),
                       "per_doc_relative_ppl_max_percent": float(100 * np.expm1(per_doc.max()))}
    result["guard"] = (result["padded_vs_native"]["ci95_percent"][1] <= QUALITY["maximum_relative_ppl_added_ci_upper_percent"]
                       and result["padded_vs_teacher"]["ci95_percent"][1] <= QUALITY["maximum_ppl_vs_dense_ci_upper_percent"])
    return result


def measure_quality(t, s, runtimes, records, plan, output):
    path = output / "ordered_document_scores.jsonl"
    rows = []
    weights = {"teacher": t, "original": s, "grouped": s}
    with path.open("x") as file:
        for i, (left, right) in enumerate(zip(records[::2], records[1::2], strict=True)):
            pair = (left, right)
            inputs = torch.tensor([r["ids"] for r in pair]).pin_memory()
            order_index = i % len(ARMS)
            scores = {role: token_nll(weights[role], runtimes.get(role), inputs)
                      for role in ARMS[order_index:] + ARMS[:order_index]}
            for j, doc in enumerate(pair):
                row = {"id": doc["id"], "count": LENGTH - 1, "nll": {k: float(v[j].sum()) for k, v in scores.items()}}
                rows.append(row)
                file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            if len(rows) % 8 == 0:
                print("quality documents", len(rows), "/", len(records), flush=True)
    return nll_summary(rows, plan) | {"data_sha256": sha256(path)}


@torch.inference_mode()
def run(plan, cohort, device_index, quality_only):
    output = ROOT / f"{cohort}_gpu{device_index}{'_quality_only' if quality_only else ''}"
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{device_index}.lease")
    with lease.open("r+") as descriptor, patch.object(old, "GPU", device_index):
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            state = old.readiness(output / "readiness.json", plan["readiness"])
        if any(x["name"] != "NVIDIA H100 80GB HBM3" for x in state["samples"]) or state["minimum_free_mib"] < 34 * 1024:
            raise RuntimeError("Need a matched H100 with sufficient free device memory")
        validation = old.validate(old.freeze())
        device = torch.device(f"cuda:{device_index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        t, s = [current.Weight(role, plan["models"][role], device) for role in old.ROLES]
        result = {"protocol_sha256": sha256(LOCK), "cohort": cohort, "gpu": device_index,
                  "readiness_qualified": state["eligible"], "physical_parameters": plan["models"][old.ROLES[1]]["params"],
                  "model_files_verified": validation["verified_model_files"], "processes_before": old.processes()}
        with olmo_layer_rope(t.model), olmo_layer_rope(s.model):
            if quality_only:
                runtimes = {"original": CompactOlmo3RMSScalarWritePairs(s.model),
                            "grouped": CompactOlmo3PaddedKPrefillPairs(s.model)}
            else:
                cpu, suffix = current.tensor_inputs(plan["cases"][cohort], 2, device)
                mirror = cpu.flip(0).contiguous().pin_memory()
                graphs = make_graphs(t, s, cpu, mirror, plan["policy"])
                good, checked, comparisons = equivalence(graphs, cpu, mirror, suffix, LENGTH)
                result.update(valid_for_timing=good, precision=checked, approximate_guard=comparisons,
                              capture={r: g.creation for r, g in graphs.items()}, allocation=graphs["grouped"].compact.allocation())
                save(output / "result.json", result)
                print("request precision guard", good, {k: v.get("native_to_padded_graph", v) for k, v in comparisons.items()}, flush=True)
                if good:
                    proof = {r: {"forced": {"old_ids": checked[r]["forced"]["new_ids"]}} for r in ARMS}
                    with inherited.process_samples(device_index, output / "nvml_process_samples.jsonl"):
                        result["timing"] = prior.measure(plan, graphs, proof, cpu, suffix, output, device_index)
                    result["nvml_sha256"] = sha256(output / "nvml_process_samples.jsonl")
                    save(output / "result.json", result)
                    print("timing", {k: result["timing"][k]["wall_ms"] for k in ("grouped_vs_teacher", "grouped_vs_original")}, flush=True)
                runtimes = {r: graphs[r].compact for r in ARMS if r != "teacher"}
                del graphs
                torch.cuda.empty_cache()
            result["quality"] = measure_quality(t, s, runtimes, plan["documents"][cohort], plan, output)
            result["allocation"] = runtimes["grouped"].allocation()
            result["gpu_after"] = old.snapshot()
            save(output / "result.json", result)
            print("quality", result["quality"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=3)
    cli.add_argument("--quality-only", action="store_true")
    args = cli.parse_args()
    lock = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(lock, args.cohort, args.device, args.quality_only)
