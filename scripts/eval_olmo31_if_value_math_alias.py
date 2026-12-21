"""Finish only the Math source arm with the two fixed chat reserved-slot aliases."""

import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_if_value_transport as trial
from scripts.ifeval_run import sha, verify, write_json

LOCK = trial.REPORT / "math_chat_alias_protocol.json"


def freeze(data, queue, cfg):
    specs = data["models"]
    source = Tokenizer.from_file(str(Path(specs["math31"]["path"]) / "tokenizer.json"))
    common = Tokenizer.from_file(str(Path(specs["fixed_masked"]["path"]) / "tokenizer.json"))
    stops = set(cfg["generation"]["stop_ids"])
    used = {i for _, ids, _ in queue for i in ids} | stops
    aliases = {
        i: [common.id_to_token(i), source.id_to_token(i)]
        for i in used
        if common.id_to_token(i) != source.id_to_token(i)
    }
    fixed = {100270: ["<functions>", "<|extra_id_5|>"], 100271: ["</functions>", "<|extra_id_6|>"]}
    if aliases != fixed or stops & fixed.keys():
        raise ValueError("Math has an active mismatch beyond the two verified system aliases")
    for _, ids, _ in queue:
        end_system = ids.index(100265)
        if any(ids.count(i) != 1 or ids.index(i) >= end_system for i in fixed):
            raise ValueError("A reserved alias entered task text or the generated continuation prefix")
    pins = [
        Path(__file__),
        trial.LOCK,
        Path(trial.__file__),
        Path(specs["math31"]["path"]) / "tokenizer.json",
        Path(specs["math31"]["path"]) / "chat_template.jinja",
        *(trial.WORK / f"native_{r}.json" for r in (*trial.ARMS, "fixed_masked", "code31", "if_teacher")),
    ]
    doc = {
        "pins": {str(p): sha(p) for p in pins},
        "aliases": {str(i): p for i, p in aliases.items()},
        "instruction_inputs": [{"id": r["key"], "ids": ids, "budget": n} for r, ids, n in queue],
        "scope": "Identical numeric input IDs with two reserved system-only aliases. Native Math output decoding, original scoring and EOS IDs. This is the shared direct input protocol and not the released Math chat template.",
    }
    if LOCK.exists() and trial.read(LOCK) != doc:
        raise ValueError("The supplementary frozen alias-only protocol changed")
    if not LOCK.exists():
        write_json(LOCK, doc)
    print("Math31 fixed system-token aliases frozen", sha(LOCK), flush=True)
    return source


@torch.inference_mode()
def run(plan, data, queue, cfg, source):
    spec = data["models"]["math31"]
    trial.verify_weights(spec)
    model = trial.prior.load_model(Path(spec["path"]), trial.prior.GPU)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Physical model size changed")
    scorer = trial.instructions.prepare_scorer(cfg["scorer"], cfg["dataset"])
    g = cfg["generation"]
    token = trial.REF.WitnessTokenizer(source)
    rows, total = [], 0
    with decoder_layer_rope():
        dec = Decoder(model, batch=g["batch_size"], context=g["context"])
        canary = trial.REF.merge.native_probe(dec, plan["smoke"], "math31 system aliases")
        for case, text, n, end in dec.generate(queue, g["stop_ids"], token, lambda *_: False):
            ids = list(token.ids)
            if len(ids) != n or source.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("Native Math output cannot replay at the recorded IDs")
            total += n
            final, _ = trial.instructions.final_response(
                text, cfg["tokenizer"]["answer_marker"], True, cfg["tokenizer"]["prefill_suffix"]
            )
            row = {"id": case["key"], "tokens": ids, "finish": end, "text": text}
            if "expected" in case:
                row |= {"subset": "format", "correct": final.strip() == case["expected"] and end == "eos"}
            else:
                score = trial.instructions.score(case, final, scorer, g["seed"])
                row |= {"subset": "ifeval", "correct": score["strict"], "loose": score["loose"]}
            rows.append(row)
    if {r["id"] for r in rows} != {r["key"] for r, _, _ in queue} or len(rows) != len(queue):
        raise ValueError("Short or duplicate Math instruction cohort")
    path = trial.WORK / "native_math31.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(
        path,
        {
            "protocol_sha256": sha(trial.LOCK),
            "math_alias_protocol_sha256": sha(LOCK),
            "model": spec,
            "domains": {
                "instruction": {
                    "rows": rows,
                    "context": g["context"],
                    "total_tokens_with_unscored": total,
                    "canary": canary,
                }
            },
        },
    )
    trial.summarize(plan, data)


if __name__ == "__main__":
    p, d = trial.freeze()
    config = trial.read(trial.instructions.DIRECT_CONFIG)
    q = trial.instruction_queue(d)
    t = freeze(d, q, config)
    verify(
        Path(d["models"]["math31"]["path"]) / "tokenizer.json",
        d["pins"][str(Path(d["models"]["math31"]["path"]) / "tokenizer.json")],
    )
    with trial.prior.LEASE.open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(trial.prior.GPU)
        run(p, d, q, config, t)
