"""Audit fused RMS scalar writeback on new native B2 C4 and PG-19 requests."""

import argparse
import fcntl
import hashlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import bench_olmo_b2_prefill_short_terms as prior
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_prefill_short_terms import CompactOlmo3GroupedPrefillPairs
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope


old, current = prior.old, prior.current
ROOT = current.ROOT / "matched_b2_rms_scalar_write"
LOCK = ROOT / "protocol.json"


def choose(previous):
    excluded, seen, sources = current.known_runtime_inputs()
    old_rows = old.freeze()["case"]["requests"] + [r for v in previous["cases"].values() for r in v["requests"]]
    for row in old_rows:
        excluded.add(row["id"])
        seen.update(prior.windows(row["ids"]))
    tok = Tokenizer.from_file(str(Path(previous["models"]["teacher"]["path"]) / "tokenizer.json"))
    compressed = set(current.prior.read(current.prior.ROOT / "plan.json")["selected_ids"])
    c4 = current.prior.read(prior.C4_LOCK)
    pg = current.prior.read(prior.PG_MANIFEST)["wiki_pg19_test"]
    current.prior.verify(current.PG, pg["sha256"])
    populations = {"c4": c4["fresh_c4"]["records"] + c4["previous_c4"]["records"],
                   "pg19": list(read_jsonl(current.PG))}
    cases = {}
    for kind, length in prior.LENGTHS.items():
        chosen = []
        order = sorted(populations[kind], key=lambda x: hashlib.sha256(f"ols-rms-v1/{kind}/{x['id']}".encode()).digest())
        for row in order:
            if row["id"] in excluded or (kind == "c4" and any(row["host"] == x["source"]["host"] for x in chosen)):
                continue
            ids = (row.get("ids") or tok.encode(row["text"], add_special_tokens=False).ids)[:length + current.STEPS - 1]
            fragments = set(prior.windows(ids))
            tail = [i for i, t in enumerate(ids[:length]) if t in compressed]
            suffix = [i for i, t in enumerate(ids[length:], length) if t in compressed]
            if len(ids) != length + current.STEPS - 1 or not tail or not suffix or not fragments.isdisjoint(seen):
                continue
            source = (pg["books"][row["id"]] if kind == "pg19" else
                      {"host": row["host"], "text_sha256": row["text_sha256"]})
            chosen.append({"id": row["id"], "ids": ids, "prefix_tail_positions": tail, "suffix_tail_positions": suffix,
                           "source": source})
            seen.update(fragments)
            if len(chosen) == 2:
                break
        if len(chosen) != 2:
            raise ValueError(f"Insufficient independent {kind} inputs")
        cases[kind] = {"length": length, "requests": chosen}
    return cases, sources, sorted(excluded)


def freeze():
    if LOCK.exists():
        plan = current.prior.read(LOCK)
        for p, digest in plan["source_sha256"].items():
            current.prior.verify(Path(p), digest)
        return plan
    former = prior.freeze()
    cases, archives, excluded = choose(former)
    paths = [Path(__file__), Path(prior.__file__), prior.LOCK, prior.C4_LOCK, prior.PG_MANIFEST, current.PG,
             Path("src/drydistill/olmo3_b2_rms_scalar_write.py")]
    for index in (3, 5):
        path = ROOT / f"readiness_gpu{index}" / "attempt_01" / "readiness.json"
        if path.exists():
            paths.append(path)
    plan = former | {"source_protocol_sha256": sha256(prior.LOCK), "cases": cases, "known_excluded_ids": excluded,
                     "source_sha256": former["source_sha256"] | archives | {str(p): sha256(p) for p in paths},
                     "arm_definitions": {"teacher": "Same dense teacher and attached native SDPA graphs",
                                         "original": "Prior exact grouped prefill with original RMS scalar ops",
                                         "grouped": "Energy add and inverse RMS folded into the two existing coordinate passes"},
                     "local_phases": ["prefill", "first_forced_step"],
                     "scope": "Same physically compressed weights, unchanged teacher, short-rank sums, BF16 thin GEMMs, "
                              "diagonal matvec, 4096-wide FP32 means and effective KV lengths. Fuse the FP32 repair "
                              "addition into its existing BF16 carrier and the epsilon add/rsqrt into the existing "
                              "normalized-coordinate writer. No new parameter or replacement reduction. New real "
                              "inputs, same matched and sham orders. Report conditional shared timings separately."}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan)
    return plan


def graphs_for(weights, cpu, seed, policy):
    g = {"teacher": prior.anchor.HandoffGraph(weights[old.ROLES[0]], cpu, seed, policy, attached=True)}
    for name, runtime in (("original", CompactOlmo3GroupedPrefillPairs), ("grouped", CompactOlmo3RMSScalarWritePairs)):
        with patch.object(prior.anchor, "CompactOlmo3B2Pairs", runtime):
            g[name] = prior.anchor.HandoffGraph(weights[old.ROLES[1]], cpu, seed, policy, attached=True)
    return g


def projection_proof(graphs, cpu, suffix):
    base = graphs["original"]
    hidden = {"prefill": {}, "first_forced_step": {}}

    def capture(layer, _module, args):
        h = args[0].detach()
        kind = "first_forced_step" if h.shape[1] == 1 else "prefill"
        hidden[kind][layer] = h

    with ExitStack() as scope:
        for i, layer in enumerate(base.model.model.layers):
            handle = layer.self_attn.q_proj.register_forward_pre_hook(lambda m, a, j=i: capture(j, m, a))
            scope.callback(handle.remove)
        scope.enter_context(base.compact.active())
        pre = base.model(input_ids=old.prior.common.upload(cpu, base.model.device), use_cache=True, logits_to_keep=1)
        base.model(input_ids=suffix[0], past_key_values=pre.past_key_values, use_cache=True, logits_to_keep=1)
    report, sampled = {}, {}
    for phase, states in hidden.items():
        if len(states) != 32:
            raise ValueError(f"Expected 32 original activations for {phase}")
        report[phase] = []
        for i, x in states.items():
            left, right = (graphs[m].compact.pairs[i].normalized(x) for m in ("original", "grouped"))
            report[phase].append({"layer": i, "shape": list(x.shape),
                                  "different_bf16_qk": [prior.bitwise(a, b) for a, b in zip(left, right, strict=True)]})
        sampled[phase] = {i: states[i] for i in prior.LAYERS}
    return report, sampled


@torch.inference_mode()
def run(plan, kind, idx):
    folder = ROOT / f"{kind}_gpu{idx}"
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{idx}.lease")
    with lease_path.open("r+") as lease, patch.object(old, "GPU", idx):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = old.snapshot()
        if initial["memory.free"] < plan["minimum_free_mib"]:
            raise RuntimeError("Insufficient same-card memory for the three graphs")
        folder.mkdir(exist_ok=False)
        old.validate(old.freeze())
        device = torch.device(f"cuda:{idx}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        weights = {r: current.Weight(r, plan["models"][r], device) for r in old.ROLES}
        case = plan["cases"][kind]
        cpu, suffix = current.tensor_inputs(case, 2, device)
        seed = cpu.flip(0).contiguous().pin_memory()
        out = folder / "result.json"
        with ExitStack() as scope:
            for w in weights.values():
                scope.enter_context(olmo_layer_rope(w.model))
            graphs = graphs_for(weights, cpu, seed, plan["policy"])
            local, hidden = projection_proof(graphs, cpu, suffix)
            report = {"protocol_sha256": sha256(LOCK), "cohort": kind, "device": idx,
                      "gpu_before_load": initial, "local": local, "capture": {r: g.creation for r, g in graphs.items()}}
            failed = [(p, row) for p, rows in local.items() for row in rows if any(row["different_bf16_qk"])]
            if failed:
                report["bitwise_gate"] = False
                save(out, report)
                print("local mismatch", failed[:4], flush=True)
                return
            exact, evidence = prior.proof(graphs, cpu, suffix, case["length"])
            report.update(bitwise_gate=exact, proof=evidence, gpu_before=old.snapshot(), processes_before=old.processes())
            save(out, report)
            print("bitwise", exact, flush=True)
            if exact:
                report["local_timing"] = {k: prior.local_timing(graphs, h, plan) for k, h in hidden.items()}
                save(out, report)
                report["timing"] = prior.measure(plan, graphs, evidence, cpu, suffix, folder, idx)
                print("timing", {k: v["wall_ms"] for k, v in report["timing"].items() if k.endswith(("teacher", "original", "A"))}, flush=True)
            report["gpu_after"] = old.snapshot()
            report["processes_after"] = old.processes()
            save(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--cohort", choices=tuple(prior.LENGTHS), default="c4")
    parser.add_argument("--device", type=int, choices=(3, 5, 6), default=3)
    args = parser.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), {k: [x["id"] for x in v["requests"]] for k, v in plan["cases"].items()}, flush=True)
    if args.action == "run":
        run(plan, args.cohort, args.device)
