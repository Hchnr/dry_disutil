"""Audit fixed-shape OLMo3 execution and isolate same-parameter fusion scores."""

import argparse
import fcntl
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo3_prefix_cross_batch as old
from scripts import olmo3_prefix_posterior_transfer as posterior
from scripts.ifeval_run import sha, verify, write_json

REPORT = old.REPORT.with_name("fixed_shape_decode")
WORK = old.WORK.with_name("fixed_shape_decode")
LOCK = REPORT / "protocol.json"
ROLES = old.ROLES
BATCHES = (4, 8)
PROOF_BATCHES = (1, 4, 8)
READ = old.panel.fit.read
BOARD = {"physical_batch": 8, "prompt_bucket": 64}


class RawDecoder(Decoder):
    def _step(self):
        self.decode_logits = self.forward(self.token, self.slots, self.position)
        return self.decode_logits.argmax(-1)


def freeze():
    prior = old.freeze()
    development = posterior.freeze()
    if LOCK.exists():
        frozen = READ(LOCK)
        for name, digest in frozen["pins"].items():
            verify(Path(name), digest)
        return frozen
    examples = READ(posterior.CASES)
    proof = []
    for domain in old.DOMAINS:
        for cohort in ("fit", "monitor"):
            prompts = set()
            selected = []
            for row in examples:
                key = tuple(row["input_ids"])
                if row["domain"] != domain or row["cohort"] != cohort or key in prompts or len(row["actions"]) < 34:
                    continue
                selected.append(row["path_id"])
                prompts.add(key)
                if len(selected) == 2:
                    break
            if len(selected) != 2:
                raise ValueError("Not enough distinct histories in a proof stratum")
            proof.extend(selected)
    lengths = [len(row["input_ids"]) for row in examples if row["path_id"] in proof]
    questions = READ(old.panel.CASES)
    largest = max(*lengths, *(len(q["input_ids"]) for rows in questions.values() for q in rows))
    bucket = BOARD["prompt_bucket"]
    maximum = (largest + bucket - 1) // bucket * bucket
    paths = (
        Path(__file__), old.LOCK, old.panel.CASES, posterior.LOCK, posterior.CASES,
        Path("src/drydistill/olmo_fixed_shape_decode.py"),
        Path("src/drydistill/olmo_decode.py"), Path(old.BASE.__file__),
    )
    plan = {
        "pins": {str(p): sha(p) for p in paths},
        "models": prior["models"],
        "parameters": development["parameters"],
        "decoder": {**BOARD, "max_prompt": maximum},
        "caps": prior["caps"],
        "stops": prior["stops"],
        "controls": ["native", "fixed"],
        "proof_batch_sizes": list(PROOF_BATCHES),
        "proof_histories": [{"path": name, "actions": 20 + (i * 7) % 15} for i, name in enumerate(proof)],
        "score_batch_sizes": list(BATCHES),
        "score_order": {"4": "reverse input order", "8": "original input order"},
        "seed": 20261220240,
        "draws": 20000,
        "scope": "Keep both sealed weight checkpoints and the previous 64 already exposed cases fixed. "
                 "Normalize physical queue shape and FlashAttention reduction with a distinct inference path. "
                 "Run the same forced prefixes at logical B1/B4/B8 in different lanes with distinct siblings "
                 "and compare every BF16 logit and valid K/V at prefill and completion. Diagnose native "
                 "execution on those histories as a matched control. Replay natural B4 and B8 with a "
                 "different queue order and admit conclusions only if each complete generated trajectory, "
                 "termination, and score agrees. Existing tasks are evaluation only. No weights are fit.",
    }
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(LOCK, plan)
        elif READ(LOCK) != plan:
            raise ValueError("Concurrent workers constructed different protocols")
    return plan


def load(plan, role, gpu):
    spec = plan["models"][role]
    path = Path(spec["path"])
    for f, expected in spec["shards"].items():
        verify(path / f, expected)
    reference = Path(plan["models"]["mixed"]["path"])
    for f in ("tokenizer.json", "config.json"):
        verify(path / f, sha(reference / f))
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    model = old.BASE.common.load_model(path, device)
    if sum(x.numel() for x in model.parameters()) != plan["parameters"]:
        raise ValueError("The fixed-shape test changed the parameter count")
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


def bits(value):
    return value.detach().cpu().view(torch.int16).contiguous()


def cache_bits(decoder, lane, size):
    joined = torch.cat([layer[:, lane, :size] for layer in decoder.cache], dim=0)
    return bits(joined)


def group_indices(batch, size):
    order = list(range(size))
    if batch == 4:
        order = order[::2] + order[1::2]
    if batch == 8:
        order.reverse()
    return [order[left:left + batch] for left in range(0, size, batch)]


def history_probe(model, plan, batch, rows, fixed):
    maximum = plan["decoder"]["max_prompt"]
    context = ((maximum + 34 + 127) // 128) * 128
    constructor = FixedShapeDecoder if fixed else RawDecoder
    options = plan["decoder"] if fixed else {}
    with decoder_layer_rope():
        decoder = constructor(model, batch=batch, context=context, **options)
    paths = {}
    for group in group_indices(batch, len(rows)):
        lanes = list(range(len(group)))[::-1] if batch == 4 else list(range(len(group)))
        prompts = [rows[i]["input_ids"] for i in group]
        initial = decoder.prefill(prompts, lanes)
        starts = [len(prompt) for prompt in prompts]
        targets = [rows[i]["actions"] for i in group]
        digest_rows = [
            {"logits": [bits(z)], "prefill_cache": cache_bits(decoder, lane, length), "lane": lane}
            for z, lane, length in zip(initial, lanes, starts, strict=True)
        ]
        for step in range(max(map(len, targets))):
            tokens, lengths = [0] * batch, [0] * batch
            for lane, start, continuation in zip(lanes, starts, targets, strict=True):
                if step < len(continuation):
                    tokens[lane] = continuation[step]
                    lengths[lane] = start + step
            decoder.step(tokens, lengths)
            for lane, start, continuation, snapshot in zip(lanes, starts, targets, digest_rows, strict=True):
                if step >= len(continuation):
                    continue
                snapshot["logits"].append(bits(decoder.decode_logits[lane]))
                if step + 1 == len(continuation):
                    snapshot["completion_cache"] = cache_bits(decoder, lane, start + step + 1)
        for i, row in zip(group, digest_rows, strict=True):
            row["logits"] = torch.stack(row["logits"])
            paths[i] = row
    return paths


def compare(reference, captured):
    fields = ("logits", "prefill_cache", "completion_cache")
    summary = {}
    for key in fields:
        counts = {"values": 0, "bitwise_mismatches": 0, "unequal_histories": 0}
        root, arm = hashlib.sha256(), hashlib.sha256()
        for index in sorted(reference):
            a, b = reference[index][key], captured[index][key]
            if a.shape != b.shape:
                raise ValueError("Same-prefix probe did not compare like-shaped operands")
            mismatches = int(a.ne(b).sum())
            counts["values"] += a.numel()
            counts["bitwise_mismatches"] += mismatches
            counts["unequal_histories"] += int(mismatches > 0)
            root.update(a.numpy().tobytes())
            arm.update(b.numpy().tobytes())
        summary[key] = counts | {"reference_sha256": root.hexdigest(), "observed_sha256": arm.hexdigest()}
    summary["moved_lanes"] = sum(reference[i]["lane"] != captured[i]["lane"] for i in reference)
    return summary


@torch.inference_mode()
def prove(plan, role, gpu):
    receipt = REPORT / f"{role}_history_proof.json"
    if receipt.exists():
        result = READ(receipt)
        verify(LOCK, result["protocol_sha256"])
        return result
    model, _ = load(plan, role, gpu)
    source = {r["path_id"]: r for r in READ(posterior.CASES)}
    rows = [source[r["path"]] | {"actions": source[r["path"]]["actions"][:r["actions"]]}
            for r in plan["proof_histories"]]
    result = {}
    for fixed in (True, False):
        key = "fixed" if fixed else "native"
        reference = history_probe(model, plan, 1, rows, fixed)
        result[key] = {}
        for batch in (4, 8):
            result[key][str(batch)] = compare(reference, history_probe(model, plan, batch, rows, fixed))
            print(role, key, "reference B1 to", batch, result[key][str(batch)], flush=True)
    exact = all(group[field]["bitwise_mismatches"] == 0 for group in result["fixed"].values()
                for field in ("logits", "prefill_cache", "completion_cache"))
    answer = {"protocol_sha256": sha(LOCK), "role": role, "n": len(rows), "exact": exact, "comparison": result}
    write_json(receipt, answer)
    if not exact:
        raise ValueError("Fixed shapes did not preserve arithmetic on the frozen histories")
    return answer


def score_paths(role, domain, batch):
    label = f"{role}_{domain}_b{batch}"
    return WORK / f"{label}.json", REPORT / f"{label}_completion.json"


def read_score(role, domain, batch):
    raw, receipt = score_paths(role, domain, batch)
    record = READ(receipt)
    verify(LOCK, record["protocol_sha256"])
    verify(raw, record["raw_sha256"])
    return READ(raw)


@torch.inference_mode()
def score(plan, role, batch, gpu):
    proof = READ(REPORT / f"{role}_history_proof.json")
    verify(LOCK, proof["protocol_sha256"])
    if not proof["exact"]:
        raise ValueError("The selected scoring path did not pass its arithmetic admission")
    model, tokenizer = load(plan, role, gpu)
    prompts = READ(old.panel.CASES)
    for domain in old.DOMAINS:
        raw, receipt = score_paths(role, domain, batch)
        if receipt.exists():
            read_score(role, domain, batch)
            continue
        start = monotonic()
        cap = plan["caps"][domain]
        size = ((cap + plan["decoder"]["max_prompt"] + 127) // 128) * 128
        cases = prompts[domain] if batch == 8 else prompts[domain][::-1]
        queue = [(q, q["input_ids"], cap) for q in cases]
        with decoder_layer_rope():
            decoder = FixedShapeDecoder(model, batch=batch, context=size, **plan["decoder"])
        witness = old.BASE.common.WitnessTokenizer(tokenizer)
        outcomes = {}
        print("starting", role, domain, batch, len(cases), flush=True)
        for row, text, count, finish in decoder.generate(queue, plan["stops"], witness, lambda *_: False):
            ids = list(witness.ids)
            if len(ids) != count or tokenizer.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("The scorer did not consume native generation")
            correct, label = old.BASE.score(domain, row, text)
            outcomes[row["id"]] = {"tokens": ids, "finish": finish, "strict": correct and finish == "eos",
                                   "correct": correct, "score": label}
        if set(outcomes) != {q["id"] for q in cases}:
            raise ValueError("The reversed queue must retain the same cases")
        old.panel.prior.reserved.write_private(raw, outcomes)
        write_json(receipt, {
            "protocol_sha256": sha(LOCK), "role": role, "batch": batch, "domain": domain,
            "n": len(cases), "raw_sha256": sha(raw), "wall_seconds_including_scoring": monotonic() - start,
        })
        print("completed", role, domain, batch, sum(s["strict"] for s in outcomes.values()), flush=True)
        del decoder


def summarize(plan):
    rng = np.random.default_rng(plan["seed"])
    result, sampled = {}, np.zeros(plan["draws"])
    passed, differences = 0., 0
    for domain in old.DOMAINS:
        rows = {role: {batch: read_score(role, domain, batch) for batch in BATCHES} for role in ROLES}
        ids = sorted(rows["mixed"][8])
        result[domain] = {}
        actual = {}
        for role in ROLES:
            a, b = (rows[role][batch] for batch in BATCHES)
            if set(a) != set(ids) or set(b) != set(ids):
                raise ValueError("The complete task sets are unequal")
            different = sum(a[k] != b[k] for k in ids)
            differences += different
            result[domain][role] = {"n": len(ids), "different_trajectories_or_results": different,
                                    "strict": {str(batch): sum(rows[role][batch][k]["strict"] for k in ids)
                                               for batch in BATCHES}}
            actual[role] = np.array([b[k]["strict"] for k in ids], dtype=np.int8)
            if different:
                continue
            native = old.read_arm(role, domain, 8)["rows"]
            by_id = {r["id"]: r for r in native}
            result[domain][role]["exact_to_native_b8"] = sum(
                all(b[k][f] == by_id[k][f] for f in ("tokens", "finish")) for k in ids
            )
        delta = actual[ROLES[1]] - actual[ROLES[0]]
        result[domain]["posterior_over_mixed"] = {
            "wins_b8": int((delta > 0).sum()), "losses_b8": int((delta < 0).sum()),
        }
        passed += float(delta.mean()) * 50
        sampled += delta[rng.integers(0, len(ids), (plan["draws"], len(ids)))].mean(1) * 50
    verdict = {"protocol_sha256": sha(LOCK), "strict_policy_exact": differences == 0, "counts": result,
               "paired_b8_macro_pp": passed, "paired_b8_ci95_pp": np.quantile(sampled, [.025, .975]).tolist()}
    write_json(REPORT / "result.json", verdict)
    print(verdict, flush=True)
    if differences:
        raise ValueError("Fixed geometry was not invariant under the registered queue changes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "prove", "score", "summarize"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--batch", type=int, choices=BATCHES)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "summarize":
        summarize(plan)
    if args.action in ("prove", "score"):
        if args.role is None or args.gpu is None or (args.action == "score" and args.batch is None):
            parser.error("--role and --gpu are required; scoring also requires --batch")
        with (posterior.WORK.parent.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            if args.action == "prove":
                prove(plan, args.role, args.gpu)
            else:
                score(plan, args.role, args.batch, args.gpu)
