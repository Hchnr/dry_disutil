"""Independent dense-teacher trajectory comparison on real EOS-enabled B2 requests."""

import argparse
import fcntl
import hashlib
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_aliased_k_padding as shared
import bench_olmo_b2_padded_k_runtime as padded
import confirm_olmo_b2_shared_pad64_fresh as fresh
import numpy as np
import probe_olmo_b2_k_output_pitch as pitch
import torch
from tokenizers import Tokenizer

from drydistill import olmo3_b2_kv_arena as arena
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_padded_k_alias import CompactOlmo3AliasedKPrefillPairs, prepare_compact_k_backing
from drydistill.olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs
from drydistill.olmo_rope import olmo_layer_rope

old, current, prior, anchor = padded.old, padded.current, padded.prior, padded.anchor
ROOT = pitch.ROOT / "teacher_trajectory"
LOCK = ROOT / "protocol.json"
PREVIOUS_LOCK = ROOT.with_name("teacher_trajectory_reporting_preflight") / "protocol.json"
N = 8
SEED = 202612192112
ROLES = ("teacher", "native", "pad64")


def select():
    original = padded.freeze()
    latest = fresh.freeze()
    excluded, fingerprints, sources = current.known_runtime_inputs()
    for collection in (original["documents"], original["cases"], latest["cases"]):
        for item in collection.values():
            for row in item if isinstance(item, list) else item["requests"]:
                excluded.add(row["id"])
                fingerprints.update(prior.windows(row["ids"]))
    tok = Tokenizer.from_file(str(Path(original["models"]["teacher"]["path"]) / "tokenizer.json"))
    archive = current.prior.read(prior.C4_LOCK)
    manifest = current.prior.read(prior.PG_MANIFEST)["wiki_pg19_test"]
    current.prior.verify(current.PG, manifest["sha256"])
    t = {"c4": archive["fresh_c4"]["records"] + archive["previous_c4"]["records"],
         "pg19": list(read_jsonl(current.PG))}
    all_rows = {}
    for cohort, pool in t.items():
        rows, families = [], set()
        ranking = sorted(pool, key=lambda r: hashlib.sha256(f"olmo-pitch-fallback-teacher-track/{cohort}/{r['id']}".encode()).digest())
        for r in ranking:
            if r["id"] in excluded:
                continue
            source = ({"host": r["host"], "text_sha256": r["text_sha256"]} if cohort == "c4"
                      else manifest["books"][r["id"]])
            family = source["host" if cohort == "c4" else "source"]
            ids = (r.get("ids") or tok.encode(r["text"], add_special_tokens=False).ids)[:padded.LENGTH]
            windows = set(prior.windows(ids))
            if len(ids) != padded.LENGTH or family in families or not windows.isdisjoint(fingerprints):
                continue
            rows.append({"id": r["id"], "ids": ids, "source": source})
            families.add(family)
            fingerprints.update(windows)
            if len(rows) == N:
                break
        if len(rows) != N:
            raise ValueError(f"Only {len(rows)} fresh {cohort} sources were available")
        all_rows[cohort] = rows
    return all_rows, sources


def freeze():
    if LOCK.exists():
        return current.prior.read(LOCK)
    if PREVIOUS_LOCK.exists():
        plan = current.prior.read(PREVIOUS_LOCK)
        plan["initial_freeze_sha256"] = sha256(PREVIOUS_LOCK)
        plan["sources_for_retry"] = {str(Path(__file__)): sha256(__file__), str(PREVIOUS_LOCK): sha256(PREVIOUS_LOCK)}
        ROOT.mkdir(parents=True, exist_ok=True)
        save(LOCK, plan)
        return plan
    original = padded.freeze()
    rows, histories = select()
    paths = (Path(__file__), pitch.LOCK, padded.LOCK, fresh.LOCK, shared.LOCK, prior.C4_LOCK,
             prior.PG_MANIFEST, current.PG, Path("src/drydistill/olmo3_b2_kv_arena.py"))
    plan = {"source_sha256": original["sources_sha256"] | histories | {str(p): sha256(p) for p in paths},
            "models": original["models"], "policy": original["policy"], "cohorts": rows, "length": padded.LENGTH,
            "token_limit_including_first": 32, "documents_per_cohort": N, "roles": list(ROLES),
            "bootstrap_seed": SEED, "bootstrap_replicates": 10000,
            "scope": "No timing claim. First freeze new independent real C4/PG contexts outside the old "
                     "Pad64 quality inventory and fresh timing. Stock dense versus physical exact BF16 "
                     "student and pre-existing Pad64 diagnostic, no other arithmetic candidate. "
                     "Restore real EOS by capturing raw greedy argmax and crop both rows by first actual "
                     "EOS, with active KV size unchanged. For each paired input measure shared free prefix "
                     "and greedy choices on teacher's actual generated context (teacher forcing), KL over "
                     "full vocabulary. Teacher closeness is not correctness and does not alter bitwise, "
                     "deployment, perplexity or English general acceptance thresholds."}
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan)
    return plan


def next_token(logits, _eos):
    return logits[:, -1].argmax(-1, keepdim=True)


def play(graph, cpu, suffix=None):
    prefill = graph.prefill(cpu)
    logits = prefill.logits.clone()
    first = next_token(logits, None)
    generated, ids = graph.decode.replay(prefill, first, suffix)
    all_logits = torch.cat((logits[None], generated)).squeeze(2).cpu()
    all_ids = torch.cat((first[None], ids)).squeeze(2).cpu()
    if not all_ids.equal(all_logits.argmax(-1)):
        raise ValueError("The EOS-enabled graph did not reproduce raw argmax")
    return all_logits, all_ids


def trimmed(sequence, eos):
    return sequence[:next((i + 1 for i, t in enumerate(sequence) if t in eos), len(sequence))]


def agreement(teacher, free, forced_logits, teacher_logits, eos):
    teacher = trimmed(teacher, eos)
    free = trimmed(free, eos)
    begin = 0
    for a, b in zip(teacher, free, strict=False):
        if a != b:
            break
        begin += 1
    n = len(teacher)
    x, y = teacher_logits[:n].float(), forced_logits[:n].float()
    log_x, log_y = x.log_softmax(-1), y.log_softmax(-1)
    kl = (log_x.exp() * (log_x - log_y)).sum(-1).clamp_min_(0)
    stable = x.topk(2, dim=-1).values.diff().abs().squeeze(-1) >= .50
    match = y.argmax(-1) == torch.tensor(teacher)
    token_agreement = int(match.sum())
    return {"common_prefix": begin, "teacher_tokens": n, "free_student_tokens": len(free),
            "prefix_fraction_of_teacher": begin / n, "exact_free_sequence": teacher == free,
            "teacher_eos_seen": teacher[-1] in eos, "student_eos_seen": free[-1] in eos,
            "teacher_forced_agree": token_agreement, "teacher_forced_mean_kl": float(kl.mean()),
            "stable_teacher_choices": int(stable.sum()), "stable_teacher_agree": int((stable & match).sum()),
            "teacher_sequence": teacher, "student_free_sequence": free}


def report_rows(plan, rows):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draw = rng.integers(len(rows), size=(plan["bootstrap_replicates"], len(rows)))
    names = ROLES[1:]
    metrics = {}
    for metric in ("prefix_fraction_of_teacher", "exact_free_sequence", "teacher_forced_mean_kl"):
        values = {r: np.array([x[r][metric] for x in rows], dtype=np.float64) for r in names}
        delta = values["pad64"] - values["native"]
        metrics[metric] = {r: float(values[r].mean()) for r in names}
        metrics[metric]["pad64_minus_native"] = float(delta.mean())
        metrics[metric]["paired_ci95"] = np.quantile(delta[draw].mean(1), [.025, .975]).tolist()
    counts = {name: sum(x["native"][name] for x in rows) for name in ("teacher_tokens", "stable_teacher_choices", "teacher_eos_seen")}
    for name in ("teacher_forced_agree", "stable_teacher_agree"):
        counts[name] = {role: sum(x[role][name] for x in rows) for role in names}
    for name in names:
        counts[name + "_exact_free_documents"] = sum(r[name]["exact_free_sequence"] for r in rows)
        counts[name + "_student_eos_seen"] = sum(r[name]["student_eos_seen"] for r in rows)
    return {"metrics": metrics, "counts": counts, "documents": len(rows)}


@torch.inference_mode()
def run(plan, cohort, index):
    local = [current.prior.read(pitch.ROOT / n) for n in ("c4_gpu3.json", "pg19_gpu5.json")]
    if all(x["local_gate"] for x in local):
        raise ValueError("The exact pitch path qualified; this fallback protocol is not activated")
    output = ROOT / f"{cohort}_gpu{index}.json"
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as descriptor, patch.object(old, "GPU", index):
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        before = old.snapshot()
        if before["name"] != "NVIDIA H100 80GB HBM3" or before["memory.free"] < 34 * 1024:
            raise RuntimeError("Need matched H100 and enough capacity for both physical models")
        raw_file = output.with_suffix(".partial.json")
        rows = []
        if raw_file.exists():
            partial = current.prior.read(raw_file)
            current.prior.verify(LOCK, partial["protocol_sha256"])
            rows = partial["rows"]
            if [r["id"] for r in rows] != [r["id"] for r in plan["cohorts"][cohort][:len(rows)]] or len(rows) % 2:
                raise ValueError("Invalid saved paired rows")
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        teacher = current.Weight("teacher", plan["models"]["teacher"], device)
        student_role = old.ROLES[1]
        student = shared.FreshWeight(student_role, plan["models"][student_role], device)
        backing, _ = prepare_compact_k_backing(student.model)
        alias = CompactOlmo3AliasedKPrefillPairs(student.model, backing)
        records = plan["cohorts"][cohort]
        cases = [torch.tensor([d["ids"] for d in records[start:start + 2]], dtype=torch.long).pin_memory()
                 for start in range(0, len(records), 2)]
        cpu = cases[0]
        eos_values = teacher.model.config.eos_token_id
        eos = set(eos_values if isinstance(eos_values, list) else [eos_values])
        if eos != set(student.model.config.eos_token_id if isinstance(student.model.config.eos_token_id, list)
                      else [student.model.config.eos_token_id]):
            raise ValueError("Teacher and student stop ID mapping changed")
        with olmo_layer_rope(teacher.model), olmo_layer_rope(student.model):
            graphs = {}
            with patch.object(arena, "without_eos", next_token):
                graphs["teacher"] = anchor.HandoffGraph(teacher, cpu, cpu.flip(0).contiguous().pin_memory(),
                                                         plan["policy"], attached=True)
                for role, factory in (("native", CompactOlmo3RMSScalarWritePairs), ("pad64", lambda *_a, **_k: alias)):
                    with patch.object(anchor, "CompactOlmo3B2Pairs", factory):
                        graphs[role] = anchor.HandoffGraph(student, cpu, cpu.flip(0).contiguous().pin_memory(),
                                                          plan["policy"], attached=True)
            for i, cp in enumerate(cases[len(rows) // 2:], len(rows) // 2):
                tl, teacher_ids = play(graphs["teacher"], cp)
                forced = teacher_ids[:-1].to(device).unsqueeze(-1).contiguous()
                role_values = {}
                for role in ROLES[1:]:
                    _, free = play(graphs[role], cp)
                    sl, _ = play(graphs[role], cp, forced)
                    role_values[role] = [agreement(teacher_ids[:, j].tolist(), free[:, j].tolist(), sl[:, j], tl[:, j], eos)
                                         for j in range(2)]
                rows.extend({"id": records[2 * i + j]["id"], **{r: role_values[r][j] for r in ROLES[1:]}} for j in range(2))
                save(raw_file, {"protocol_sha256": sha256(LOCK), "rows": rows})
                print(cohort, "teacher reference documents", len(rows), "/", len(records), flush=True)
        result = {"protocol_sha256": sha256(LOCK), "cohort": cohort, "gpu_before": before, "gpu_after": old.snapshot(),
                  "pitch_probe_sha256": [sha256(pitch.ROOT / n) for n in ("c4_gpu3.json", "pg19_gpu5.json")],
                  "summaries": report_rows(plan, rows), "rows": rows}
        save(output, result)
        print("teacher reference", cohort, result["summaries"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5, 6), type=int, default=3)
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), {k: len(v) for k, v in plan["cohorts"].items()}, flush=True)
    if args.action == "run":
        run(plan, args.cohort, args.device)
