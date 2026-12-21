"""Bounded causal prefix replay after the one-token IF hypothesis failed."""

import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_if_entry_suppression as trial
from scripts.ifeval_run import sha, verify, write_json

LOCK = trial.REPORT / "prefix_clock_protocol.json"


def judge(case, text, scorer, cfg):
    final, _ = trial.official.final_response(
        text, cfg["tokenizer"]["answer_marker"], True, cfg["tokenizer"]["prefill_suffix"]
    )
    return bool(trial.official.score(case, final, scorer, cfg["generation"]["seed"])["strict"])


def freeze(data, tokenizer, scorer, cfg):
    if LOCK.exists():
        record = trial.read(LOCK)
        for path, digest in record["pins"].items():
            verify(Path(path), digest)
        return record
    natural = trial.REPORT / "entry_causal_audit.json"
    old = trial.read(natural)
    verify(trial.LOCK, old["protocol_sha256"])
    if old["fit_support"]:
        raise ValueError("The completed single-token test already authorized a different intervention")
    d = {tag: {r["key"]: r for r in old[tag]} for tag in ("teacher", "teacher_first")}
    cases = {r["key"]: r for r in data["fit"]}
    rows = []
    skipped = []
    for key in old["eligible"]:
        teacher = d["teacher"][key]["tokens"]
        anchor = d["teacher_first"][key]["tokens"]
        k = min(3, len(teacher) // 2, len(anchor))
        # Keep the original first token in both alternatives and never supply a passing answer.
        for n in range(k, 1, -1):
            if teacher[:n] == anchor[:n] or teacher[0] != anchor[0]:
                continue
            checks = [
                judge(cases[key], tokenizer.decode(ids[:n], skip_special_tokens=False), scorer, cfg)
                for ids in (teacher, anchor)
            ]
            if any(checks):
                continue
            rows.append(
                {
                    "key": key,
                    "teacher_prefix": teacher[:n],
                    "matched_prefix": anchor[:n],
                    "teacher_length": len(teacher),
                    "matched_replay": len(anchor),
                    "given_prefix_passed": False,
                }
            )
            break
        else:
            skipped.append(key)
    paths = (Path(__file__), Path(trial.__file__), trial.LOCK, natural, trial.official.DIRECT_CONFIG)
    record = {
        "pins": {str(p): sha(p) for p in paths},
        "eligible": rows,
        "excluded": skipped,
        "rule": "At most three real non-stop output tokens and at most half of the original IF completion. Freeze the longest distinct two-or-three-token teacher prefix not already correct by the upstream scorer. Match the first token and prefix length to the anchor's already archived continuation after forcing just that first token. Replay both with fixed B8 and patch only these early argmax values during normal KV evolution. No official heldout scoring and no weight edit.",
    }
    write_json(LOCK, record)
    return record


@torch.inference_mode()
def generate(model, data, tokenizer, scorer, cfg, changes):
    items = [(r, seq, data["native"]["cap"]) for r, seq, _ in trial.prompts(data["fit"])]
    output = []
    for start in range(0, len(items), data["native"]["batch"]):
        batch = items[start : start + data["native"]["batch"]]
        with decoder_layer_rope():
            dec = Decoder(model, batch=data["native"]["batch"], context=data["native"]["context"])
            native_prefill, native_step = dec.prefill, dec.step
            lengths = [len(seq) for _, seq, _ in batch]
            chosen = [changes.get(row["key"], ()) for row, _, _ in batch]

            def prefill(seq, slots, predict=native_prefill, edits=chosen):
                logits = predict(seq, slots)
                if list(slots) != list(range(len(edits))):
                    raise ValueError("Original controlled generation slot layout changed")
                for i, p in enumerate(edits):
                    if p:
                        logits[i, p[0]] = torch.inf
                return logits

            def step(ids, position, predict=native_step, edits=chosen, initial=lengths):
                tokens = predict(ids, position)
                for i, p in enumerate(edits):
                    j = position[i] - initial[i] + 1
                    if 0 < j < len(p):
                        tokens[i] = p[j]
                return tokens

            dec.prefill, dec.step = prefill, step
            witness = trial.REF.WitnessTokenizer(tokenizer)
            try:
                for row, text, n, end in dec.generate(
                    batch, data["native"]["stops"], witness, lambda *_: False
                ):
                    actual = list(witness.ids)
                    stem = changes.get(row["key"], [])
                    if (
                        len(actual) != n
                        or actual[: len(stem)] != stem
                        or tokenizer.decode(actual, skip_special_tokens=False) != text
                    ):
                        raise ValueError("Fixed native prefix or actual output IDs changed")
                    passed = judge(row, text, scorer, cfg)
                    output.append(
                        {
                            "key": row["key"],
                            "tokens": actual,
                            "finish": end,
                            "strict": passed,
                            "strict_eos": passed and end == "eos",
                            "text": text,
                        }
                    )
            finally:
                del dec.prefill, dec.step
    return output


if __name__ == "__main__":
    _, plan = trial.freeze()
    config = trial.read(trial.official.DIRECT_CONFIG)
    scorer = trial.official.prepare_scorer(config["scorer"], config["dataset"])
    spec = plan["models"]["fixed_masked"]
    token = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    r = freeze(plan, token, scorer, config)
    print("prefix clock protocol", sha(LOCK), "eligible", len(r["eligible"]), flush=True)
    if r["eligible"]:
        old = {q["key"]: q for q in trial.read(trial.REPORT / "entry_causal_audit.json")["teacher_first"]}
        with trial.prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(trial.prior.GPU)
            torch.set_num_threads(4)
            model = trial.load(spec)
            results = {}
            for role in ("matched_prefix", "teacher_prefix"):
                rows = generate(
                    model, plan, token, scorer, config, {q["key"]: q[role] for q in r["eligible"]}
                )
                results[role] = rows
            eligible = {q["key"] for q in r["eligible"]}
            if any(
                q["key"] in eligible
                and (q["tokens"] != old[q["key"]]["tokens"] or q["finish"] != old[q["key"]]["finish"])
                for q in results["matched_prefix"]
            ):
                raise ValueError(
                    "Matched own-prefix replay does not reproduce the previous one-token native trace"
                )
            counts = {
                role: sum(q["key"] in eligible and q["strict_eos"] for q in rows)
                for role, rows in results.items()
            }
            write_json(
                trial.REPORT / "prefix_clock_results.json",
                {"protocol_sha256": sha(LOCK), "counts": counts, "results": results},
            )
            print("strict real-EOS clock controls", counts, "of", len(eligible), flush=True)
