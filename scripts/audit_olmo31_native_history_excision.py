"""Test old-generated-history exclusion in native free generation at a fixed position."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_short_completion_action as previous
from scripts import eval_olmo31_answer_boundary as archive
from scripts import eval_olmo31_fusion_branch_transport_extension as apps
from scripts.ifeval_run import sha, verify, write_json

ROOT = previous.prior.ROOT / "native_history_excision"
LOCK, SCORE = ROOT / "protocol.json", ROOT / "summary.json"
MODES = {"sham": 0, "old": 1, "recent": 2}
TRIGGER, DROP, KEEP = 256, 96, 64
LAYERS = tuple(range(24, 32))
REQUIRED = 3
READ = archive.read


def seal(path, data):
    if path.exists() and READ(path) != data:
        raise ValueError(f"Experiment receipt already frozen: {path}")
    if not path.exists():
        write_json(path, data)


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for f, digest in p["sources"].items():
            verify(Path(f), digest)
        return p
    ab = archive.freeze()
    a = READ(apps.LOCK)
    tok = previous.prior.tokenizer(ab["tokenizers"]["fusion"])
    if a["models"]["fusion"]["shards"] != ab["models"]["fusion"]["shards"]:
        raise ValueError("Mathematical and APPS calibration origins require identical fixed-fusion gains")
    apps_rows = {q["id"]: q for q in apps.results(a, "fusion")["rows"]}
    executed = [(c, ids, cap) for c, ids, cap in apps.entries(a, tok) if apps_rows[c["id"]]["verdict"] == "pass"]
    late = sorted(executed, key=lambda t: (-len(apps_rows[t[0]["id"]]["tokens"]), t[0]["id"]))[:8]
    if sum(len(apps_rows[c["id"]]["tokens"]) >= TRIGGER + 1 for c, _, _ in late) < 3:
        raise ValueError("No exposure coverage for executable code at the frozen trigger")
    code = [{"row": c, "ids": ids, "cap": cap} for c, ids, cap in late]
    math = [{"row": c, "ids": c["input"], "cap": c["cap"]} for c in ab["splits"]["fit"]]
    old_blind = Path("reports/delta_geometry/olmo31_body_window_causal_gate/plan.json")
    blind = READ(old_blind)["blind"]
    # An ID from the discovery math fitting queue or APPS extension cannot be
    # silently used as an independent result.
    def overlap_key(q):
        return previous.prior.blind.rate.diag.words(q["question"])
    used = {overlap_key(c["row"]) for c in math + code}
    if used.intersection(overlap_key(c["row"]) for c in blind):
        raise ValueError("Reserved free generation targets overlap discovery text")
    files = (Path(__file__), archive.LOCK, archive.run_path("fusion", "fit"), Path(archive.__file__), apps.LOCK, apps.DATA,
             apps.log_path("fusion"), Path(apps.__file__), old_blind, Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"))
    p = {"sources": {str(f): sha(f) for f in files}, "model": ab["models"]["fusion"],
         "modes": MODES, "stops": ab["stops"], "start_after_cached_generated": TRIGGER, "dropped_keys": DROP,
         "guaranteed_latest_history": KEEP, "layers_zero_based": LAYERS,
         "splits": {"math": math, "code": code}, "batch": {"math": ab["batch"], "code": a["batch"]},
         "context": {"math": ab["context"], "code": a["context"]}, "reserved_probe": blind,
         "gate": "At least three original mathematics failures must newly pass strict numerical correctness and real EOS "
                 "for old history deletion, with neither sham nor equal-cardinality recent deletion successful. The old "
                 "condition must additionally not reduce total strict mathematics vs either comparator or lose any program "
                 "passed by sham. Native sham must reproduce all 48 archived exact token paths and finishes, and no "
                 "intervention may differ before the deterministic position. Then and only then evaluate the pre-existing "
                 "independent reserve with the same mask and controls.",
         "cache_policy": "Keep every original prompt key, at least the latest 64 generated keys, and all RoPE positions. "
                         "In layers 25–32 only, after 256 previously emitted tokens have been cached, suppress exactly 96 "
                         "contiguous prior generated keys. Old uses generation indices [0,96); recent uses indices "
                         "[generated−160, generated−64), disjoint from old at and after activation. Model weights, EOS, "
                         "source settings, generation budgets and all other attention layers use the original native path. "
                         "No parser, gold, token surface, inferred topic or task label is visible to the cache operation."}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, p)
    print("native history protocol", sha(LOCK), len(math), len(code), flush=True)
    return READ(LOCK)


def gather_indices(start, prompt, mode, positions, context):
    g = start - prompt
    drop = ((g >= TRIGGER) & (prompt > 0) & (mode != 0)).int() * DROP
    offset = torch.where(mode == MODES["recent"], start - (KEEP + DROP), prompt)
    gather = positions[None, :] + (positions[None, :] >= offset[:, None]) * drop[:, None]
    return gather.clamp_max(context - 1), start - drop


class MaskedHistoryDecoder(Decoder):
    """Same Flash read/write arithmetic on original-position keys; gather only after full-state RoPE."""

    def __init__(self, model, batch, context):
        device = next(model.parameters()).device
        self.prompt_sizes = torch.zeros(batch, device=device, dtype=torch.int32)
        self.mask_mode = torch.zeros((), device=device, dtype=torch.int32)
        self.cache_indices = torch.arange(context, device=device, dtype=torch.long)
        super().__init__(model, batch, context)

    def prefill(self, seq, slots):
        index = torch.tensor(slots, device=self.device, dtype=torch.long)
        sizes = torch.tensor([len(x) for x in seq], device=self.device, dtype=torch.int32)
        self.prompt_sizes.index_copy_(0, index, sizes)
        return super().prefill(seq, slots)

    def _step(self):
        layer = 0
        kernel = self.attend
        gather, lengths = gather_indices(self.position, self.prompt_sizes, self.mask_mode, self.cache_indices, self.context)
        slots = self.slots.long()
        batch_index = slots[:, None]
        absolute = self.position.long()

        def selected_flash(q, cache_k, cache_v, new_k, new_v, **kwargs):
            nonlocal layer
            current = layer
            layer += 1
            if current not in LAYERS:
                return kernel(q, cache_k, cache_v, new_k, new_v, **kwargs)
            k = cache_k[batch_index, gather]
            v = cache_v[batch_index, gather]
            out = kernel(q, k, v, new_k, new_v, **(kwargs | {"cache_seqlens": lengths}))
            cache_k[slots, absolute] = new_k[:, 0]
            cache_v[slots, absolute] = new_v[:, 0]
            return out

        self.attend = selected_flash
        try:
            return super()._step()
        finally:
            self.attend = kernel


def preflight_gather(device):
    # Test exact retained physical indices and matched cardinalities. This is
    # separate from the whole native 48-trajectory equality test for mode 0.
    size, prompts = 640, [109, 48, 172, 103, 0]
    start = [109 + 255, 48 + 256, 172 + 384, 103 + 510, 0]
    all_keys, details = [], {}
    for mode, i in MODES.items():
        raw, length = gather_indices(torch.tensor(start, device=device, dtype=torch.int32),
                                     torch.tensor(prompts, device=device, dtype=torch.int32),
                                     torch.tensor(i, device=device), torch.arange(size, device=device), size)
        ranges = []
        for n, (original, prompt, used) in enumerate(zip(start, prompts, length.tolist(), strict=True)):
            kept = raw[n, :used].tolist()
            cut = set(range(original)) - set(kept)
            if kept != sorted(set(kept)) or any(j >= original for j in kept):
                raise ValueError("Gather altered physical order or imported noncausal keys")
            if i == 0 or prompt == 0 or original - prompt < TRIGGER:
                expected = set()
            else:
                lo = prompt if i == MODES["old"] else original - KEEP - DROP
                expected = set(range(lo, lo + DROP))
            if cut != expected or cut.intersection(range(prompt)) or cut.intersection(range(max(0, original - KEEP), original)):
                raise ValueError("Matched history key mask is not correct")
            ranges.append(cut)
        all_keys.append(ranges)
        details[mode] = {"removed_counts": [len(x) for x in ranges], "logical_cache_lengths": length.tolist()}
    if any(x & y for x, y in zip(all_keys[1], all_keys[2], strict=True)):
        raise ValueError("Old and amount-matched recent intervals collide")
    return details


def grade(case, tok, ids, finish, domain):
    text = tok.decode(ids, skip_special_tokens=False)
    if domain == "math":
        score = previous.grade(case, text, ids, finish)
        return score | {"original_numeric_correct": bool(previous.archived_score(case, text)["correct"])}
    outcome = (apps.trial.previous.verdict(case, text) if "prompt" in case
               else previous.archived_score(case, text)["verdict"])
    return {"id": case["id"], "tokens": ids, "finish": finish, "executable": outcome == "pass", "verdict": outcome}


def run_group(p, model, tok, domain, examples, batch, context, group):
    outputs = {}
    with decoder_layer_rope():
        dec = MaskedHistoryDecoder(model, batch, context)
        initial = dec.verify(examples[0]["ids"][:48])
        if not all(initial["top1"]):
            raise ValueError(f"Original native cache preflight failed for {group}/{domain}: {initial}")
        queue = [(e["row"], e["ids"], e["cap"]) for e in examples]
        for mode, method in MODES.items():
            path = ROOT / f"{group}_{domain}_{mode}.json"
            if path.exists():
                saved = READ(path)
                verify(LOCK, saved["protocol_sha256"])
                outputs[mode] = saved["rows"]
                continue
            dec.mask_mode.fill_(method)
            rows = {}
            start = monotonic()
            tok_witness = archive.WitnessTokenizer(tok)
            for case, text, size, finish in dec.generate(queue, p["stops"], tok_witness, lambda *_: False):
                ids = list(tok_witness.ids)
                if len(ids) != size or text != tok.decode(ids, skip_special_tokens=False) or finish not in ("eos", "length"):
                    raise ValueError(f"Native witness or stop mismatch: {case['id']}")
                row = grade(case, tok, ids, finish, domain)
                natural = outputs.get("sham", {}).get(case["id"])
                if natural:
                    k = TRIGGER + 1
                    if row["tokens"][:k] != natural["tokens"][:k] or (len(ids) < k and row["finish"] != natural["finish"]):
                        raise ValueError(f"Mismatched unmodified prefix before the fixed trigger: {case['id']}/{mode}")
                rows[case["id"]] = row | {"potentially_triggered": size >= TRIGGER + 1}
                if len(rows) % 12 == 0:
                    print(group, domain, mode, len(rows), "/", len(queue), flush=True)
            if set(rows) != {c["row"]["id"] for c in examples}:
                raise ValueError("The native queue did not decode all frozen cases")
            if mode == "sham" and group == "discovery" and domain == "math":
                old = {q["id"]: q for q in archive.records(archive.freeze(), "fusion", "fit")}
                differences = [i for i, q in rows.items() if any(q[k] != old[i][k] for k in ("tokens", "finish"))]
                if differences:
                    raise ValueError(f"No-mask Flash reconstruction failed whole-trace equality: {differences}")
            seal(path, {"protocol_sha256": sha(LOCK), "scope": group, "domain": domain, "mode": mode,
                        "preflight": initial, "rows": rows, "seconds": monotonic() - start})
            outputs[mode] = rows
            print(group, domain, mode, sha(path), flush=True)
    return outputs


def summarize(p, group, data):
    counts, wins = {}, []
    for domain, outcomes in data.items():
        metric = "strict" if domain == "math" else "executable"
        counts[domain] = {mode: {"pass": sum(x[metric] for x in rows.values()),
                                 "triggers": sum(x["potentially_triggered"] for x in rows.values()),
                                 "finish": dict(Counter(x["finish"] for x in rows.values())),
                                 "tokens": sum(len(x["tokens"]) for x in rows.values())}
                          for mode, rows in outcomes.items()}
    math, code = data["math"], data["code"]
    for i, q in math["old"].items():
        if q["strict"] and not math["sham"][i]["strict"] and not math["recent"][i]["strict"]:
            wins.append(i)
    losses = [i for i, q in code["sham"].items() if q["executable"] and not code["old"][i]["executable"]]
    ready = len(wins) >= REQUIRED and not losses and counts["math"]["old"]["pass"] >= max(
        counts["math"][role]["pass"] for role in ("sham", "recent"))
    return {"protocol_sha256": sha(LOCK), "group": group, "counts": counts, "unique_old_math_rescues": wins,
            "lost_sham_programs": losses, "passed": ready, "arm_hashes": {f"{d}.{m}": sha(ROOT / f"{group}_{d}_{m}.json")
                                                                          for d in data for m in MODES}}


@torch.inference_mode()
def run(index):
    p = freeze()
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(index)
        if torch.cuda.mem_get_info(index)[0] < 26 * 1024**3:
            raise ValueError("GPU capacity under 26 GiB for BF16 cache intervention")
        test = preflight_gather(f"cuda:{index}")
        print("physical key gather preflight", test, flush=True)
        model, tok, _ = archive.model_for(archive.freeze(), "fusion", "fit", f"cuda:{index}")
        data = {domain: run_group(p, model, tok, domain, examples, p["batch"][domain], p["context"][domain], "discovery")
                for domain, examples in p["splits"].items()}
        summary = summarize(p, "discovery", data) | {"cache_index_preflight": test}
        seal(SCORE, summary)
        print("history mask discovery", summary, sha(SCORE), flush=True)
        if not summary["passed"]:
            return
        blind = {"math": [], "code": []}
        for r in p["reserved_probe"]:
            domain = "math" if r["row"]["task"] == "gsm_diag" else "code"
            blind[domain].append({"row": r["row"], "ids": r["ids"], "cap": min(512 if domain == "math" else 384, r["limit"])})
        heldout = {domain: run_group(p, model, tok, domain, cases, p["batch"][domain], p["context"][domain], "heldout")
                   for domain, cases in blind.items()}
        result = summarize(p, "heldout", heldout)
        seal(ROOT / "heldout_summary.json", result)
        print("history mask independent", result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=3)
    opts = cli.parse_args()
    freeze() if opts.stage == "freeze" else run(opts.gpu)
