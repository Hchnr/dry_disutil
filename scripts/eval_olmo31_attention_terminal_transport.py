"""Run the locked native two-domain queue for the static V/O student and control."""

import argparse
import fcntl
import gc
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_attention_terminal_transport as design
from scripts.ifeval_run import sha, verify, write_json

READ = design.READ
REF = design.external
TEACHERS = ("code31", "math31")
EVAL_LOCK = design.REPORT / "evaluation_protocol.json"


def freeze_evaluation():
    if EVAL_LOCK.exists():
        for name, digest in READ(EVAL_LOCK)["pins"].items():
            verify(Path(name), digest)
        return
    roles = (*TEACHERS, design.FIXED)
    files = (Path(__file__), design.LOCK, REF.LOCK, design.REPORT / "control_realization.json",
             design.REPORT / "control_realization_protocol.json",
             *(design.REPORT / f"{r}.json" for r in design.ROLES),
             *(REF.WORK / f"{r}_{d}.json" for d in ("math", "code") for r in roles))
    write_json(EVAL_LOCK, {"pins": {str(p): sha(p) for p in files},
               "queue": "Original native prompts, full queue slot ordering, layered RoPE, batch and context. "
                        "Initial scores use 40 + 40 pinned prefixes; advance only on the frozen three comparisons.",
               "primary": "MATH original scorer numeric correct AND real EOS; APPS original executor pass; equal means.",
               "treatment": "Physical equal-parameter BF16 checkpoints from directed and dose-matched depth control."})


@torch.inference_mode()
def evaluate(plan, lock, role, *, full):
    artifact = READ(design.REPORT / f"{role}.json")
    verify(design.LOCK, artifact["protocol_sha256"])
    root = Path(artifact["model"]["path"])
    for name, digest in artifact["model"]["shards"].items():
        verify(root / name, digest)
    model = REF.load_model(root, design.GPU)
    if sum(p.numel() for p in model.parameters()) != lock["parameter_count"]:
        raise ValueError("Different physical parameters at native reload")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    for domain in ("code", "math"):
        path = design.WORK / f"{'full' if full else 'prefix'}_{role}_{domain}.json"
        target = {item["id"] for item in plan["dataset"][domain]} if full else set(lock["primary_ids"][domain])
        if path.exists():
            saved = READ(path)
            verify(design.LOCK, saved["protocol_sha256"])
            verify(EVAL_LOCK, saved["evaluation_protocol_sha256"])
            if saved["model"] != artifact["model"] or Counter(x["id"] for x in saved["rows"]) != Counter(target):
                raise ValueError("A previous native trace did not use the frozen entity and queue")
            continue
        queue = [(row, row["input_ids"], plan["max_new"][domain]) for row in plan["dataset"][domain]]
        if any(tok.encode(row["prompt"], add_special_tokens=False).ids != ids for row, ids, _ in queue):
            raise ValueError("Tokenizer changed relative to the locked release queue")
        rounded = ((max(len(ids) + cap for _, ids, cap in queue) + 127) // 128) * 128
        labels, outside, output_tokens = [], 0, 0
        start = monotonic()
        with decoder_layer_rope():
            dec = Decoder(model, batch=plan["batch"][domain], context=rounded)
            canary = REF.merge.native_probe(dec, plan["smoke"], role)
            witness = REF.WitnessTokenizer(tok)
            for row, text, n, end in dec.generate(queue, plan["stops"], witness, lambda *_: False):
                output_tokens += n
                ids = list(witness.ids)
                if len(ids) != n or set(plan["stops"]).intersection(ids) or tok.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError("The original native trajectory receipt failed")
                if row["id"] not in target:
                    outside += 1
                    continue
                correct, answer = REF.correct(domain, row, text)
                labels.append({"id": row["id"], "tokens": ids, "finish": end, "correct": correct, "answer_or_verdict": answer})
                if len(labels) % 16 == 0:
                    print(role, domain, len(labels), len(target), round(monotonic() - start, 1), flush=True)
                if len(labels) == len(target):
                    break
        del dec
        gc.collect()
        torch.cuda.empty_cache()
        if Counter(x["id"] for x in labels) != Counter(target):
            raise ValueError("The requested held-out prefix is incomplete")
        write_json(path, {"protocol_sha256": sha(design.LOCK), "evaluation_protocol_sha256": sha(EVAL_LOCK),
                          "model": artifact["model"], "role": role,
                          "domain": domain, "full": full, "runtime_context": rounded, "native_canary": canary,
                          "emitted_tokens_including_unscored": output_tokens, "unscored_finished_rows": outside,
                          "rows": labels, "seconds": monotonic() - start})
        print("native trace", role, domain, sha(path), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def summarize(plan, lock, full):
    rng = np.random.default_rng(lock["bootstrap"]["seed"])
    points, distribution, counts, completion = {}, {}, {}, {}
    sigs = {}
    for domain, suite in plan["dataset"].items():
        ids = [x["id"] for x in suite] if full else lock["primary_ids"][domain]
        draws = rng.integers(len(ids), size=(lock["bootstrap"]["rounds"], len(ids)))
        rows = {r: REF.evidence(plan, r, domain) for r in (*TEACHERS, design.FIXED)}
        for role in design.ROLES:
            p = design.WORK / f"{'full' if full else 'prefix'}_{role}_{domain}.json"
            raw = READ(p)
            verify(design.LOCK, raw["protocol_sha256"])
            verify(EVAL_LOCK, raw["evaluation_protocol_sha256"])
            if Counter(x["id"] for x in raw["rows"]) != Counter(ids):
                raise ValueError("The actual score coverage changed")
            rows[role] = design.case_map(raw["rows"])
            sigs.setdefault(role, {})[domain] = sha(p)
        arrays = {role: np.array([r[i]["correct"] and (domain == "code" or r[i]["finish"] == "eos") for i in ids])
                  for role, r in rows.items()}
        counts[domain] = {r: int(a.sum()) for r, a in arrays.items()}
        completion[domain] = {r: {"eos": sum(a[i]["finish"] == "eos" for i in ids),
                                  "original_correct": sum(a[i]["correct"] for i in ids)} for r, a in rows.items()}
        points[domain] = {r: float(100 * a.mean()) for r, a in arrays.items()}
        distribution[domain] = {r: 100 * a[draws].mean(axis=1) for r, a in arrays.items()}
    roles = (*TEACHERS, design.FIXED, *design.ROLES)
    overall = {r: float(np.mean([part[r] for part in points.values()])) for r in roles}
    boot = {r: np.mean([part[r] for part in distribution.values()], axis=0) for r in roles}
    strongest = max(overall[r] for r in TEACHERS)
    strongest_boot = np.maximum.reduce([boot[r] for r in TEACHERS])
    pairs = {}
    for r in design.ROLES:
        comparisons = [design.FIXED, "best_teacher"] + ([design.ROLES[1]] if r == design.ROLES[0] else [])
        for baseline in comparisons:
            point, sampled = ((strongest, strongest_boot) if baseline == "best_teacher"
                              else (overall[baseline], boot[baseline]))
            pairs[f"{r}_vs_{baseline}"] = {"pp": overall[r] - point,
                    "ci95_pp": np.quantile(boot[r] - sampled, (.025, .975)).tolist()}
    passed = all(value["ci95_pp"][0] > 0 for key, value in pairs.items() if key.startswith("directed_vs_"))
    summary = {"protocol_sha256": sha(design.LOCK), "evaluation_protocol_sha256": sha(EVAL_LOCK),
               "evaluator_sha256": sha(Path(__file__)), "completion": completion,
               "full": full, "counts": counts, "macro_pp": overall, "paired": pairs,
               "passes": passed, "new_raw_sha256": sigs}
    write_json(design.REPORT / ("formal_results.json" if full else "prefix_results.json"), summary)
    print(summary, flush=True)
    return passed


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "report"))
    args = cli.parse_args()
    plan, lock = design.freeze()
    freeze_evaluation()
    if args.action == "run":
        with design.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(design.GPU)
            for candidate in design.ROLES:
                evaluate(plan, lock, candidate, full=False)
            if summarize(plan, lock, False):
                for candidate in design.ROLES:
                    evaluate(plan, lock, candidate, full=True)
                summarize(plan, lock, True)
    else:
        summarize(plan, lock, False)
