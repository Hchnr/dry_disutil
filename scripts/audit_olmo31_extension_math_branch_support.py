"""Find new exact Math-teacher rescues in untouched fitting-only both-fail tasks."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_math_code_branch_rescue as previous
from scripts import audit_olmo31_math_rescue_native_states as previous_states
from scripts import eval_olmo31_fusion_branch_transport_extension as ext
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

REPORT = ext.REPORT / "math_teacher_rescue"
WORK = ext.WORK / "math_teacher_rescue"
LOCK, SUPPORT = REPORT / "protocol.json", REPORT / "support.json"
RAW = WORK / "math.json"
DEVICE = "cuda:0"
read = ext.read


def verify_old_math():
    source = previous.checked()
    a = read(previous_states.OUT)
    verify(previous_states.LOCK, a["protocol_sha256"])
    state = Path(a["state_path"])
    verify(state, a["state_sha256"])
    with safe_open(state, framework="pt", device="cpu") as f:
        keys = sorted(k for r in a["records"] for k in (f"{r['id']}.hidden", f"{r['id']}.logits"))
        if sorted(f.keys()) != keys:
            raise ValueError("Old Math state keys do not match registered case IDs")
        for r in a["records"]:
            h, z = (f.get_tensor(f"{r['id']}.{key}") for key in ("hidden", "logits"))
            if (h.shape, z.shape, h.dtype, z.dtype) != ((4096,), (100278,), torch.bfloat16, torch.bfloat16):
                raise ValueError("Old Math state is not a native BF16 hidden/logit capture")
            if native.state_stats(z, r["archived_fusion_token"], r["archived_code_token"]) != r["native"]:
                raise ValueError(
                    "Old Math state logits do not reproduce the original recorded rank and scores"
                )
    return source, a, state


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for file, digest in p["sources"].items():
            verify(Path(file), digest)
        return p
    if RAW.exists() or SUPPORT.exists():
        raise ValueError("Extension Math outputs exist before the new rule was frozen")
    base = ext.freeze()
    old, native_evidence, native_path = verify_old_math()
    orig = {role: {r["id"]: r for r in ext.results(base, role)["rows"]} for role in ext.ROLES}
    selected = [uid for uid in base["ids"] if all(orig[role][uid]["verdict"] != "pass" for role in ext.ROLES)]
    if len(selected) != 141 or set(selected) & set(old["ids"]):
        raise ValueError("Expected untouched both-fail extension, disjoint from all already run Math rows")
    model = old["model"]
    if Path(model["path"]).name != "olmo-math31":
        raise ValueError("Wrong independent Math 3.1 teacher")
    paths = (
        Path(__file__),
        Path(ext.__file__),
        Path(previous.__file__),
        Path(previous_states.__file__),
        Path(native.__file__),
        ext.LOCK,
        ext.DATA,
        ext.log_path("fusion"),
        ext.log_path("code"),
        previous.LOCK,
        previous.OUT,
        previous.RESCUES,
        previous_states.LOCK,
        previous_states.OUT,
        native_path,
        Path("scripts/compression_nll.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path(base["tokenizer"]),
        Path(model["path"]) / "tokenizer.json",
        Path(model["path"]) / "config.json",
        Path(model["receipt"]),
    )
    p = {
        "sources": {str(f): sha(f) for f in sorted(set(paths))},
        "extension_protocol_sha256": sha(ext.LOCK),
        "fit_only_ids": selected,
        "device": DEVICE,
        "teacher_model": model,
        "math_native_stops": old["native_math_stops"],
        "earlier_math_state_provenance": {
            "ids": [r["id"] for r in native_evidence["records"]],
            "state_sha256": native_evidence["state_sha256"],
            "native_rows_exact": native_evidence["original_rows_exact"],
        },
        "scope": "Only earlier untouched APPS extension ordered rows that both frozen fusion and Code3.1 failed. "
        "Math native greedy B12/896/384, authentic isolated execution after generation. Match semantic token ID "
        "prefixes with original tokenizer graph before testing a forced first token. A strict support requires "
        "Math native pass; first emitted divergence <96; forcing fusion token exactly reproduces original failed "
        "trajectory (ID sequence, actual finish, verdict); forcing one Math token passes and prefix alone fails. "
        "Re-run all 192 original fusion rows with untouched native graph schedule and witness target logits "
        "at original emission position; same-shape head redo must exactly match BF16 storage. No dev/blind or fitting.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("Math extension lock", sha(LOCK), len(selected), flush=True)
    return p


@torch.inference_mode()
def generate():
    p, base = freeze(), ext.freeze()
    if RAW.exists():
        verify(LOCK, read(RAW)["protocol_sha256"])
        return
    start = monotonic()
    source = p["teacher_model"]
    path = Path(source["path"])
    for f, h in source["shards"].items():
        verify(path / f, h)
    tok, donor, remap = previous.token_remap(Path(base["tokenizer"]), path / "tokenizer.json")
    torch.cuda.set_device(DEVICE)
    torch.set_num_threads(4)
    model = load_checkpoint(path, DEVICE)
    if sum(w.numel() for w in model.parameters()) != ext.trial.PARAMETERS:
        raise ValueError("Wrong physical Math donor")
    ids = set(p["fit_only_ids"])
    items = [(c, s, n) for c, s, n in ext.entries(base, tok) if c["id"] in ids]
    converted = [(c, donor.encode(c["prompt"], add_special_tokens=False).ids, n) for c, _, n in items]
    if any(
        s != [remap[token] for token in ids] for (_, s, _), (_, ids, _) in zip(items, converted, strict=True)
    ):
        raise ValueError("Math prompt differs in shared tokenizer coordinates")
    rows = ext.trial.previous.generate(
        model, base | {"stops": p["math_native_stops"]}, donor, converted, "extension Math"
    )
    if Counter(r["id"] for r in rows) != Counter(p["fit_only_ids"]):
        raise ValueError("Wrong native Math case coverage")
    for r in rows:
        ids = r["tokens"]
        first = next((i for i, t in enumerate(ids) if t not in remap), None)
        shared = [remap[t] for t in ids[:first]]
        if donor.decode(ids[:first], skip_special_tokens=False) != tok.decode(
            shared, skip_special_tokens=False
        ):
            raise ValueError("Translated native Math token prefix changed program text")
        r |= {"math_tokens": ids, "tokens": shared, "first_unshared_token": first}
    write_json(
        RAW,
        {
            "protocol_sha256": sha(LOCK),
            "shards": source["shards"],
            "rows": rows,
            "prompt_tokens": sum(len(ids) for _, ids, _ in items),
            "generated_tokens": sum(len(r["math_tokens"]) for r in rows),
            "pass_counts": dict(Counter(r["verdict"] for r in rows)),
            "elapsed_seconds_with_load": monotonic() - start,
        },
    )
    print(
        "Math both-fail native evaluations sealed", sha(RAW), Counter(r["verdict"] for r in rows), flush=True
    )


def teacher_stats(logits, own, math):
    raw = native.state_stats(logits, own, math)
    raw["teacher_token_logit"] = raw.pop("code_token_logit")
    raw["fusion_minus_teacher"] = raw.pop("fusion_minus_code")
    raw["teacher_rank"] = raw.pop("code_rank")
    return raw


@torch.inference_mode()
def support():
    p, base = freeze(), ext.freeze()
    if SUPPORT.exists():
        verify(LOCK, read(SUPPORT)["protocol_sha256"])
        return
    start = monotonic()
    scored = read(RAW)
    verify(LOCK, scored["protocol_sha256"])
    if scored["shards"] != p["teacher_model"]["shards"]:
        raise ValueError("Unexpected Math shard identity")
    pool = {r["id"]: r for r in scored["rows"]}
    if set(pool) != set(p["fit_only_ids"]) or len(pool) != len(scored["rows"]):
        raise ValueError("Native Math output IDs changed")
    base_rows = ext.results(base, "fusion")["rows"]
    anchor = {r["id"]: r for r in base_rows}
    anchor_tokenizer = ext.Tokenizer.from_file(base["tokenizer"])
    items = ext.entries(base, anchor_tokenizer)
    eligible, omitted = [], []
    for case, ids, _ in items:
        key = case["id"]
        if key not in pool or pool[key]["verdict"] != "pass":
            continue
        own, alternative = (r["tokens"] for r in (anchor[key], pool[key]))
        first = ext.forks.first_difference(own, alternative)
        if first is None or first >= base["first_difference_limit"]:
            omitted.append(
                {"id": key, "first_difference": first, "reason": "no firmly aligned emitted fork before 96"}
            )
            continue
        eligible.append(
            {
                "case": case,
                "prompt": ids,
                "first": first,
                "fusion": own[: first + 1],
                "math": alternative[: first + 1],
            }
        )
    result = {
        "protocol_sha256": sha(LOCK),
        "raw_sha256": {k: sha(ext.log_path(k)) for k in ext.ROLES} | {"math": sha(RAW)},
        "teacher_role": "math31",
        "fit_both_fail": len(pool),
        "native_teacher_pass": sum(r["verdict"] == "pass" for r in pool.values()),
        "math_teacher_cost": {k: scored[k] for k in ("prompt_tokens", "generated_tokens", "pass_counts")},
        "excluded_teacher_only": omitted,
        "eligible": len(eligible),
    }
    print("Math new controlled fork count", len(eligible), flush=True)
    if not eligible:
        write_json(SUPPORT, result | {"strict_support": 0, "native_replay_executed": False, "rows": []})
        return
    model = ext.trial.model_for(base, "fusion", DEVICE)
    with decoder_layer_rope():
        decoder, graph = native.graph_decoder(model, base)
        tape, states, calls = ext.native_tape(decoder, graph, model, base, anchor_tokenizer, items, eligible)
        a = ext.forks.continuation(decoder, base, anchor_tokenizer, eligible, "fusion")
        b = ext.forks.continuation(decoder, base, anchor_tokenizer, eligible, "math")
    fields = ("tokens", "finish", "verdict")
    replay = {r["id"]: r for r in tape}
    mismatches = {f: [r["id"] for r in tape if r[f] != anchor[r["id"]][f]] for f in fields}
    records, artifact = [], {}
    for f in eligible:
        uid, i = f["case"]["id"], f["first"]
        target, own = f["math"][-1], f["fusion"][-1]
        native_exact = all(replay[uid][k] == anchor[uid][k] for k in fields)
        replay_exact = all(a[uid][k] == anchor[uid][k] for k in fields)
        z = states.get(uid)
        passed = (
            native_exact
            and replay_exact
            and a[uid]["verdict"] != "pass"
            and b[uid]["verdict"] == "pass"
            and b[uid]["prefix_verdict"] != "pass"
            and z is not None
            and z["site"]["native_prediction"] == own
            and z["site"]["same_shape_head_bitwise_exact"]
        )
        row = {
            "id": uid,
            "zero_based_native_position": i,
            "fusion_token": own,
            "teacher_token": target,
            "math_token": target,
            "strict_supported": passed,
            "native_original_full_exact": native_exact,
            "forced_own_exact": replay_exact,
            "forced_own_tokens": a[uid]["tokens"],
            "forced_teacher_tokens": b[uid]["tokens"],
            "forced_own_verdict": a[uid]["verdict"],
            "forced_teacher_verdict": b[uid]["verdict"],
            "forced_prefix_only_verdict": b[uid]["prefix_verdict"],
            "forced_own_finish": a[uid]["finish"],
            "forced_teacher_finish": b[uid]["finish"],
            "math_teacher_finish": pool[uid]["finish"],
        }
        if z is not None:
            row |= {
                "native_site": z["site"],
                "native_logits_summary": teacher_stats(z["logits"], own, target),
            }
        if passed:
            key = hashlib.sha256(f"{sha(LOCK)}/math31/{uid}/{i}".encode()).hexdigest()
            t = {f"{key}.{kind}": z[kind] for kind in ("hidden", "logits")}
            artifact.update(t)
            row |= {"feature_key": key, "tensor_sha256": {k: ext.tensor_hash(v) for k, v in t.items()}}
        records.append(row)
    path = WORK / "support.safetensors"
    pending = path.with_suffix(".pending")
    save_file(artifact, pending)
    pending.replace(path)
    write_json(
        SUPPORT,
        result
        | {
            "native_replay_executed": True,
            "replayed_cases": len(tape),
            "original_order_exact": [r["id"] for r in tape] == [r["id"] for r in base_rows],
            "native_replay_mismatches": mismatches,
            "native_replay_trace_sha256": native.trace_fingerprint(tape),
            "original_trace_sha256": native.trace_fingerprint(base_rows),
            "replay_counts": calls,
            "strict_support": sum(r["strict_supported"] for r in records),
            "rows": records,
            "support_tensors": str(path),
            "support_tensors_sha256": sha(path),
            "forced_prompt_tokens": 2 * sum(len(f["prompt"]) + len(f["math"]) for f in eligible),
            "forced_new_tokens": sum(
                len(r["tokens"]) - r["forced_input_tokens"] for arm in (a, b) for r in arm.values()
            ),
            "replay_prompt_tokens": sum(len(ids) for _, ids, _ in items),
            "replay_new_tokens": sum(len(row["tokens"]) for row in tape),
            "elapsed_seconds_with_load": monotonic() - start,
        },
    )
    print(
        "Math support sealed", sha(SUPPORT), [(r["id"], r["strict_supported"]) for r in records], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "generate", "support"))
    args = parser.parse_args()
    {"freeze": freeze, "generate": generate, "support": support}[args.stage]()
