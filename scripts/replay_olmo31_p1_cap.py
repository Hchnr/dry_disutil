"""Extend verified native-cache P1 histories from their original 512-token cap."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_reciprocal_external as p1
from scripts import olmo31_first_fork_state_patch as replay
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

ROOT = p1.REPORT / "cap_sensitivity"
RAW = p1.RAW / "cap_sensitivity"
PLAN = ROOT / "protocol.json"
PRIMARY = ("reciprocal", "donor_only")
ALL = PRIMARY + ("code31", "math31")
OLD, NEW, BATCH = 512, 1024, 16
read = p1.read


def prior_run(role, protocol):
    path = p1.RAW / f"{role}-p1.json"
    result = read(path)
    verify(p1.LOCK, result["protocol_sha256"])
    if (result["weights_digest_sha256"] != p1.digest(protocol["math_models"][role]["weights"])
            or result["prompt_ids_sha256"] != protocol["prompt_ids_sha256"]
            or result["native_fallback"]):
        raise ValueError("Old P1 native weights, inputs or decoder path changed")
    p1.expected(protocol["cohort"], result["rows"])
    if [r["id"] for r in result["rows"]] != [c["row"]["id"] for c in protocol["cohort"]]:
        raise ValueError("Original batch placement cannot be reproduced")
    for row in result["rows"]:
        if (row["finish"] not in ("length", "eos")
                or (row["finish"] == "length") != (len(row["generated"]) == OLD)):
            raise ValueError("Unexpected stopping condition in original result")
    return result


def frozen():
    if PLAN.exists():
        plan = read(PLAN)
        for f, digest in plan["sources"].items():
            verify(Path(f), digest)
        return plan
    old = p1.checks()
    before = read(p1.REPORT / "math_scores.json")
    verify(p1.LOCK, before["protocol_sha256"])
    if ({x["limit"] for x in old["cohort"]} != {OLD} or len(old["cohort"]) != 64
            or old["number_templates"] != 32 or old["variants_per_template"] != 2):
        raise ValueError("Must use the archived P1 cohort and its exact old 512 budget")
    for role in ALL:
        prior_run(role, old)
        verify(p1.RAW / f"{role}-p1.json", before["raw_sha256"][role])
    files = (Path(__file__), p1.LOCK, Path(p1.__file__), p1.REPORT / "math_scores.json",
             p1.REPORT / "math_native_audit.json", Path(replay.__file__), Path(p1.native.__file__),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
             Path("src/drydistill/generation.py"), Path("src/drydistill/generation_report.py"),
             *(p1.RAW / f"{role}-p1.json" for role in ALL))
    plan = {
        "sources": {str(x): sha(x) for x in files},
        "old_limit": OLD, "new_limit": NEW, "native_batch": BATCH,
        "prompt_ids_sha256": old["prompt_ids_sha256"],
        "bootstrap": old["bootstrap"], "template_clusters": 32, "variants_per_template": 2,
        "evaluation_order": ALL, "primary": "Actual EOS with correct original numeric extraction. "
                                           "Compare original 512 paired gap with extended paired gap.",
        "scope": "Posthoc cap sensitivity on exactly the previously observed 64 P1 rows. No model fitting or selection. "
                 "Replay each old batch shape/cache capacity, requiring each generated token and naturally stopped "
                 "prefix to agree with its 512-token archive. At 512 move only still-active in-use KV into a long cache "
                 "without replacing generated tokens or recomputing keys. Check the first new action in both capacities "
                 "for all moved slots before continuing exclusively in the larger cache. A failed audit blocks inference "
                 "from that arm. Primary comparison is reciprocal vs its exact donor; matched native Code and Math "
                 "are optional as a pair after both primary arms pass and if feasible, with no cross-cap comparisons.",
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, plan)
    print("frozen 512->1024 P1 cache continuation", sha(PLAN), flush=True)
    return plan


def audit_error(role, data):
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / f"{role}_audit_failed.json", {"protocol_sha256": sha(PLAN), **data})
    raise ValueError(f"{role} exact prefix/cache audit failed: {data}")


def roll(decoder, tokens, lengths, active):
    return decoder.step(tokens, lengths), [n + int(alive) if alive else 0
                                          for n, alive in zip(lengths, active, strict=True)]


def move_cache(short, long, lengths, active, role):
    slots = [i for i, ok in enumerate(active) if ok]
    copied = 0
    for s, t in zip(short.cache, long.cache, strict=True):
        for i in slots:
            prefix = s[:, i, :lengths[i]]
            target = t[:, i, :lengths[i]]
            target.copy_(prefix)
            if not torch.equal(prefix, target):
                audit_error(role, {"kind": "cache_copy", "slot": i, "cached_positions": lengths[i]})
            copied += prefix.numel() * prefix.element_size()
    return copied


def continue_block(model, short, long, tok, cases, archive, stops, role):
    nums, lengths = [0] * BATCH, [0] * BATCH
    active, generated, finishes, eos_ids = [True] * BATCH, [[] for _ in cases], [None] * BATCH, [None] * BATCH
    for i, case in enumerate(cases):
        y = replay.prefill(model, case)
        n = len(case["ids"])
        replay.put_cache(short, y.past_key_values, i, n)
        nums[i], lengths[i] = int(y.logits.argmax(-1)), n
    first = nums.copy()
    moved = []
    copied = 0
    after = False
    while any(active):
        for i, case in enumerate(cases):
            if not active[i]:
                continue
            key = case["row"]["id"]
            tok_i = nums[i]
            seq = generated[i]
            archive_seq = archive[key]["generated"]
            eos = tok_i in stops
            if not after:
                if len(seq) < len(archive_seq) and (eos or tok_i != archive_seq[len(seq)]):
                    audit_error(role, {"kind": "prefix_token", "id": key, "position_one_based": len(seq)+1,
                                       "old_token": archive_seq[len(seq)], "replay_token": tok_i})
                if len(seq) == len(archive_seq) and not (eos and archive[key]["finish"] == "eos"):
                    audit_error(role, {"kind": "early_eos", "id": key, "position_one_based": len(seq)+1,
                                       "replay_token": tok_i})
            if eos:
                active[i] = False
                finishes[i], eos_ids[i] = "eos", tok_i
                nums[i], lengths[i] = 0, 0
                continue
            seq.append(tok_i)
            if len(seq) == NEW:
                active[i] = False
                finishes[i] = "length"
                nums[i], lengths[i] = 0, 0
        if not any(active):
            break
        if not after and any(len(seq) == OLD for seq in generated):
            if any(len(generated[i]) != OLD for i, ok in enumerate(active) if ok):
                audit_error(role, {"kind": "unsynchronized_original_batch"})
            copied += move_cache(short, long, lengths, active, role)
            old_next, _ = roll(short, nums, lengths, active)
            new_next, new_lengths = roll(long, nums, lengths, active)
            for i, ok in enumerate(active):
                if not ok:
                    continue
                key = cases[i]["row"]["id"]
                if old_next[i] != new_next[i]:
                    audit_error(role, {"kind": "handoff_513", "id": key,
                                       "short_token": old_next[i], "long_token": new_next[i]})
                moved.append({"id": key, "cached_positions": lengths[i],
                              "first_new_action": new_next[i], "both_capacities_argmax_equal": True})
            nums, lengths = new_next, new_lengths
            after = True
        else:
            nums, lengths = roll(long if after else short, nums, lengths, active)
    result = []
    for i, case in enumerate(cases):
        row, ids = case["row"], generated[i]
        text = tok.decode(ids, skip_special_tokens=False)
        verdict = generation.score(row, text)
        strict = (finishes[i] == "eos" and replay.evaluation.m500.explicit_answer(text, True)
                  == p1.native.Fraction(row["answer"]))
        result.append({"id":row["id"], "group":row["group"], "finish":finishes[i], "generated":ids,
                       "first_token":first[i], "actual_eos_token":eos_ids[i], "raw":verdict["correct"],
                       "strict":int(strict), "verdict":verdict})
    return result, copied, moved


@torch.inference_mode()
def run(role, device):
    plan = frozen()
    old = p1.checks()
    source = prior_run(role, old)
    archive = {r["id"]: r for r in source["rows"]}
    cases = old["cohort"]
    path = RAW / f"{role}.json"
    weights = old["math_models"][role]
    model_path = Path(weights["path"])
    if path.exists():
        saved = read(path)
        verify(PLAN, saved["protocol_sha256"])
        if saved["weights_digest_sha256"] != p1.digest(weights["weights"]):
            raise ValueError("Different model in saved cap result")
        p1.expected(cases, saved["rows"])
        return
    for name, checksum in weights["weights"].items():
        verify(model_path / name, checksum)
    config = old["settings"]
    text = Tokenizer.from_file(config["tokenizer"])
    local = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    if any(x["ids"] != local.encode(generation.prompt(x["row"], config)[0], add_special_tokens=False).ids for x in cases):
        raise ValueError("Native model tokenizer altered a P1 prompt")
    torch.cuda.set_device(device)
    torch.manual_seed(config["seed"])
    started = monotonic()
    model = load_checkpoint(model_path, device)
    if sum(p.numel() for p in model.parameters()) != old["parameters"] or {p.dtype for p in model.parameters()} != {torch.bfloat16}:
        raise ValueError("Do not compare a different physical parameter inventory")
    prompt_max = max(len(c["ids"]) for c in cases)
    capacity = lambda n: ((prompt_max + n + 63)//64)*64
    results, migrated, moves = [], 0, []
    torch.cuda.reset_peak_memory_stats(device)
    with olmo_layer_rope(model), decoder_layer_rope():
        short = Decoder(model, batch=BATCH, context=capacity(OLD))
        probe = {c["row"]["id"]:p1.native.initial_pair(model, short, c) for c in cases}
        if not all(v["passes"] for v in probe.values()):
            audit_error(role, {"kind": "native_prefill", "failed": [k for k,v in probe.items() if not v["passes"]]})
        long = Decoder(model, batch=BATCH, context=capacity(NEW))
        for start in range(0, len(cases), BATCH):
            new, nbytes, joins = continue_block(model, short, long, text, cases[start:start+BATCH],
                                                archive, config["stops"], role)
            results.extend(new)
            migrated += nbytes
            moves.extend(joins)
            print(role, "exact replay and continuation", len(results), "/", len(cases),
                  "elapsed", round(monotonic()-started, 1), flush=True)
    p1.expected(cases, results)
    if len(moves) != sum(r["finish"] == "length" for r in archive.values()):
        audit_error(role, {"kind": "migrated_count", "migrated": len(moves)})
    prefix_count, fixed_eos = 0, 0
    for r in results:
        before = archive[r["id"]]
        matches = r["generated"][:len(before["generated"])] == before["generated"]
        exact_eos = before["finish"] != "eos" or (len(r["generated"]) == len(before["generated"]) and r["finish"] == "eos")
        if not matches or not exact_eos:
            audit_error(role, {"kind":"persisted_prefix", "id":r["id"]})
        prefix_count += matches
        fixed_eos += before["finish"] == "eos" and exact_eos
    RAW.mkdir(parents=True,exist_ok=True)
    write_json(path, {"protocol_sha256":sha(PLAN),"p1_archive_sha256":sha(p1.RAW/f"{role}-p1.json"),
                      "weights_digest_sha256":p1.digest(weights["weights"]), "device": device,
                      "old_context":capacity(OLD),"new_context":capacity(NEW),
                      "old_prefix_exact":prefix_count,"old_early_eos_exact":fixed_eos,
                      "copied_cache_bytes":migrated,"handoff":moves,"elapsed_seconds":monotonic()-started,
                      "peak_gib":torch.cuda.max_memory_allocated(device)/2**30,"rows":results})
    print("saved exact cap continuation",role,sha(path),flush=True)


def report(include_teachers):
    plan = frozen()
    old_plan = p1.checks()
    roles = ALL if include_teachers else PRIMARY
    stages, hashes, accounting = {}, {}, {}
    keys = [c["row"]["id"] for c in old_plan["cohort"]]
    for role in roles:
        p = RAW / f"{role}.json"
        u = read(p)
        verify(PLAN, u["protocol_sha256"])
        old_path = p1.RAW / f"{role}-p1.json"
        verify(old_path,u["p1_archive_sha256"])
        if u["old_prefix_exact"] != len(keys) or u["weights_digest_sha256"] != p1.digest(old_plan["math_models"][role]["weights"]):
            raise ValueError("Cannot interpret this arm as an exact cap continuation")
        original = {r["id"]:r for r in prior_run(role,old_plan)["rows"]}
        extended = {r["id"]:r for r in u["rows"]}
        stages[role] = (original,extended)
        hashes[role] = sha(p)
        only_late = [extended[k] for k in keys if original[k]["finish"] == "length" and extended[k]["finish"] == "eos"]
        accounting[role] = {"identical_history":u["old_prefix_exact"],"identical_early_eos":u["old_early_eos_exact"],
                            "capped_then_eos":len(only_late),"capped_then_eos_correct":sum(r["raw"] for r in only_late),
                            "cap_handoff_count":len(u["handoff"]),"elapsed_seconds":u["elapsed_seconds"],
                            "peak_gib":u["peak_gib"]}
    metrics = {}
    for name in ("raw","raw_eos","explicit_eos"):
        def judge(x):
            if name == "raw":
                return x["raw"]
            if name == "raw_eos":
                return x["raw"] and x["finish"] == "eos"
            return x["strict"]
        flags = np.array([[[judge(stage[k]) for k in keys] for stage in stages[r]] for r in roles])
        clustered = flags.reshape(len(roles)*2, plan["template_clusters"], plan["variants_per_template"]).mean(-1)
        px,bx = bootstrap({"math":clustered},*plan["bootstrap"])
        point = px["math"].reshape(len(roles),2)
        draws = bx["math"].reshape(len(roles),2,-1)
        result = {"counts_512_then_1024":dict(zip(roles,flags.sum(-1).tolist(),strict=True)),
                  "reciprocal_vs_donor_512":paired(point[0,0]-point[1,0],draws[0,0]-draws[1,0]),
                  "reciprocal_vs_donor_1024":paired(point[0,1]-point[1,1],draws[0,1]-draws[1,1]),
                  "difference_of_cap_effects":paired((point[0,1]-point[0,0])-(point[1,1]-point[1,0]),
                                                     (draws[0,1]-draws[0,0])-(draws[1,1]-draws[1,0])),
                  "within_role_new_vs_old":{r:paired(point[i,1]-point[i,0],draws[i,1]-draws[i,0]) for i,r in enumerate(roles)}}
        if include_teachers:
            result["reciprocal_vs_strongest_stock_1024"] = paired(point[0,1]-max(point[2:,1]),
                                                                   draws[0,1]-draws[2:,1].max(0))
        metrics[name] = result
    file = ROOT / ("scores_all.json" if include_teachers else "scores_primary.json")
    write_json(file, {"protocol_sha256":sha(PLAN),"raw_sha256":hashes,"accounting":accounting,"metrics":metrics})
    print("P1 exact cap sensitivity",file,metrics,accounting,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze","run","report"))
    cli.add_argument("--role", choices=ALL)
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--include-teachers", action="store_true")
    args = cli.parse_args()
    if args.stage == "run":
        run(args.role,args.device)
    elif args.stage == "report":
        report(args.include_teachers)
    else:
        frozen()
