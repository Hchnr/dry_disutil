"""Run the complete original GSM8K prompts with a native extended math budget."""

import argparse
import fcntl
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_teacher_skew_formal as formal
from scripts import eval_olmo31_fusion_independent_domains as source
from scripts.eval_olmo31_history_preserving_code_merge import native_probe
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = formal.REPORT / "native_long_budget"
WORK = formal.WORK / "native_long_budget"
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "scores.json"
CAP = 1024
ROLES = formal.ROLES
PRIMARY = formal.PRIMARY
TEACHERS = formal.BASES[:2]
read = formal.read


def items(settings, expected):
    tok, _, rows = formal.formal.prompt_batches(settings, expected)
    return tok, [(r, ids, cap) for r, ids, cap, _ in rows if r["task"] == "gsm8k"]


def digest(prompts):
    h = sha256()
    for row, ids, cap in prompts:
        h.update(json.dumps((row["id"], ids, cap), separators=(",", ":")).encode())
    return h.hexdigest()


def checked():
    p = read(LOCK)
    for name, s in p["sources"].items():
        verify(Path(name), s)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    p = formal.checked()
    score512 = read(formal.REPORT / "scores.json")
    verify(formal.LOCK, score512["protocol_sha256"])
    _, baseline = items(p["settings"], p["expected_ids"])
    old_cap = p["settings"]["config"]["math"]["max_new"]
    if (len(baseline) != 1319 or old_cap != 512 or any(cap != old_cap for _, _, cap in baseline)
            or len({row["id"] for row, _, _ in baseline}) != 1319):
        raise ValueError("Original complete GSM8K baseline changed")
    old_cfg = p["settings"]["config"]
    expanded = [len(ids) + CAP for _, ids, _ in baseline]
    context = ((max(expanded) + 127) // 128) * 128
    long_items = [(row, token_ids, CAP) for row, token_ids, _ in baseline]
    refs = source.checkpoint_sources()
    for role in formal.merge.ROLES:
        receipt = formal.merge.REPORT / f"{role}.json"
        value = read(receipt)
        verify(receipt, p["candidates"][role]["receipt_sha256"])
        refs[role] = {"receipt": str(receipt), "path": value["path"],
                      "shards": {"model.safetensors": value["weights_sha256"]}}
    raw512 = {r: dict(path=str(formal.WORK / f"{r}.json"), sha256=score512["raw_sha256"][r])
              for r in formal.merge.ROLES} | p["archive"]
    marks = [Path(__file__), formal.LOCK, formal.REPORT / "scores.json", Path(formal.formal.__file__),
             Path(old_cfg["tokenizer"]), Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/generation.py"),
             Path("src/drydistill/olmo_rope.py"), Path("scripts/eval_olmo31_history_preserving_code_merge.py"),
             *(Path(r["receipt"]) for r in refs.values())]
    for value in raw512.values():
        verify(Path(value["path"]), value["sha256"])
        marks.append(Path(value["path"]))
    # These do not participate in the benchmark. Use the same fixed non-scoring canaries as prior native runs.
    smoke = read(formal.independent.CODE_DIR / "protocol.json")["smoke_inputs"]
    marks.append(formal.independent.CODE_DIR / "protocol.json")
    plan = {
        "sources": {str(f): sha(f) for f in marks}, "models": refs,
        "old_archive": raw512, "parameters": p["parameters"], "settings": p["settings"],
        "expected_ids": p["expected_ids"], "batch": p["settings"]["batch"], "old_cap": old_cap,
        "max_new": CAP, "context": context, "native_canaries": smoke,
        "original_queue_sha256": digest(baseline), "long_queue_sha256": digest(long_items),
        "bootstrap": p["bootstrap"],
        "scope": "Complete original 1,319 GSM8K questions, identical prompts/order/model and native stop "
                 "handling, a common 1024 token cap and larger context. HumanEval is not rerun or reinterpreted. "
                 "Compare actual EOS correctness against fixed fusion, matched direction control and the "
                 "strongest resampled full source teacher. Contrast 512 clipping within the extended run "
                 "with the original true 512 run, since active batch scheduling and FP16/BF16 reduction order "
                 "can differ. This is a distinct budget intervention and does not replace the original gate.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("full 1024 budget freeze", sha(LOCK), len(baseline), context, flush=True)
    return plan


@torch.inference_mode()
def run(role, device):
    p = checked()
    out = WORK / f"{role}.json"
    if out.exists():
        result = read(out)
        verify(LOCK, result["protocol_sha256"])
        if result["spec"] != p["models"][role]:
            raise ValueError("Registered model changed")
        return
    spec = p["models"][role]
    folder = Path(spec["path"])
    for name, checksum in spec["shards"].items():
        verify(folder / name, checksum)
    tok, short = items(p["settings"], p["expected_ids"])
    queue = [(row, ids, p["max_new"]) for row, ids, _ in short]
    if digest(short) != p["original_queue_sha256"] or digest(queue) != p["long_queue_sha256"]:
        raise ValueError("Original or extended prompt queue changed")
    native = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if native.get_vocab_size() != tok.get_vocab_size():
        raise ValueError("Unexpected native classifier size")
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    torch.manual_seed(p["settings"]["config"]["seed"])
    model = load_model(folder, f"cuda:{device}")
    if sum(t.numel() for t in model.parameters()) != p["parameters"]:
        raise ValueError("Actual deployed parameter count changed")
    rows = []
    marks = p["settings"]["config"]["stops"]
    start = monotonic()
    with decoder_layer_rope():
        decoder = Decoder(model, batch=p["batch"], context=p["context"])
        check = native_probe(decoder, p["native_canaries"], role)
        witness = WitnessTokenizer(tok)
        print("full 1024 budget native ready", role, "context", p["context"], check, flush=True)
        for row, text, count, finish in decoder.generate(queue, marks, witness, early_stop):
            ids = list(witness.ids)
            if (len(ids) != count or tok.decode(ids, skip_special_tokens=False) != text
                    or (len(ids) == p["max_new"]) != (finish == "length")):
                raise ValueError(f"Invalid native trajectory for {row['id']}")
            continued = score(row, text)
            if count < p["old_cap"]:
                clipped = continued | {"finish": finish}
            else:
                prefix = tok.decode(ids[:p["old_cap"]], skip_special_tokens=False)
                clipped = score(row, prefix) | {"finish": "length"}
            rows.append({"id": row["id"], "new_tokens": count, "generated": ids, "finish": finish,
                         **continued, "same_trajectory_512": clipped})
            if len(rows) % 64 == 0:
                print(role, len(rows), len(queue), round(monotonic() - start, 1), flush=True)
    if Counter(r["id"] for r in rows) != Counter(row["id"] for row, _, _ in queue):
        raise ValueError("Finished results do not cover the complete original GSM8K set")
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(out, {"protocol_sha256": sha(LOCK), "role": role, "spec": spec, "device": device,
                     "canaries": check, "seconds": monotonic() - start, "rows": rows})
    print(role, "full 1024 archived", sha(out), flush=True)


def read_old(spec):
    path = Path(spec["path"])
    verify(path, spec["sha256"])
    return ([json.loads(row) for row in path.read_text().splitlines()] if path.suffix == ".jsonl"
            else read(path)["rows"])


def score_arrays(p):
    ids = p["expected_ids"]["gsm8k"]
    values, hashes, trajectory = {}, {}, {}
    for role in ROLES:
        path = WORK / f"{role}.json"
        long = read(path)
        verify(LOCK, long["protocol_sha256"])
        if long["spec"] != p["models"][role] or long["role"] != role:
            raise ValueError(f"Mismatched registered physical artifact for {role}")
        new = {r["id"]: r for r in long["rows"]}
        old = {r["id"]: r for r in read_old(p["old_archive"][role]) if r["task"] == "gsm8k"}
        if len(new) != len(long["rows"]) or set(new) != set(old) or set(new) != set(ids):
            raise ValueError("Mismatched case coverage")
        def array(selector):
            return np.array([bool(selector(i)) for i in ids], dtype=np.int8)

        values[role] = {
            "native_1024_raw": array(lambda i: new[i]["correct"]),
            "native_1024_eos": array(lambda i: new[i]["correct"] and new[i]["finish"] == "eos"),
            "clipped_512_raw": array(lambda i: new[i]["same_trajectory_512"]["correct"]),
            "clipped_512_eos": array(lambda i: new[i]["same_trajectory_512"]["correct"]
                                     and new[i]["same_trajectory_512"]["finish"] == "eos"),
            "archived_512_raw": array(lambda i: old[i]["correct"]),
            "archived_512_eos": array(lambda i: old[i]["correct"] and old[i]["finish"] == "eos"),
        }
        token_comparable = [i for i in ids if isinstance(old[i].get("generated"), list)]
        trajectory[role] = {"old_512_exact_id_prefix_coverage": len(token_comparable),
                            "new_stream_starts_with_same_old_ids": sum(new[i]["generated"][:len(old[i]["generated"])]
                                                                      == old[i]["generated"] for i in token_comparable),
                            "reached_length_cap": sum(r["finish"] == "length" for r in new.values()),
                            "correct_eos_after_old_budget": sum(r["correct"] and r["finish"] == "eos"
                                                                and r["new_tokens"] >= p["old_cap"] for r in new.values())}
        hashes[role] = sha(path)
    return values, hashes, trajectory


def report():
    p = checked()
    n = len(p["expected_ids"]["gsm8k"])
    values, hashes, trajectory = score_arrays(p)
    repeats, seed = p["bootstrap"]
    resample = np.random.default_rng(seed).integers(n, size=(repeats, n))
    output = {}
    for metric in values[PRIMARY]:
        arrays = {r: results[metric] for r, results in values.items()}
        points = {r: 100 * a.mean() for r, a in arrays.items()}
        draws = {r: 100 * a[resample].mean(1) for r, a in arrays.items()}
        best = max(points[r] for r in TEACHERS)
        best_draws = np.maximum.reduce([draws[r] for r in TEACHERS])
        comparisons = {}
        for name, point, dist in (("fixed_masked", points["fixed_masked"], draws["fixed_masked"]),
                                  ("reverse_skew", points["reverse_skew"], draws["reverse_skew"]),
                                  ("strongest_source_teacher", best, best_draws)):
            comparisons[name] = {"pp": float(points[PRIMARY] - point),
                                 "paired95_pp": np.quantile(draws[PRIMARY] - dist, (.025, .975)).tolist()}
        output[metric] = {"counts": {r: int(a.sum()) for r, a in arrays.items()}, "comparisons": comparisons}
    write_json(RESULT, {"protocol_sha256": sha(LOCK), "native_raw_sha256": hashes, "ordered": output,
                        "trajectory": trajectory})
    print(output, trajectory, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("role", nargs="?", choices=ROLES)
    parser.add_argument("device", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "report":
        report()
    elif args.role is not None and args.device is not None:
        with Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.role, args.device)
    else:
        parser.error("run requires a frozen role and CUDA index")
