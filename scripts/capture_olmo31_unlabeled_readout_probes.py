"""Collect answer-free native readout probes from archived development text."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import capture_olmo31_projected_math_transport_guard as previous
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = previous.REPORT / "unlabeled_probes", previous.WORK / "unlabeled_probes"
LOCK, ROWS = REPORT / "capture_protocol.json", WORK / "prompts.json"
READ = previous.READ
TEMPLATES = {
    "work_first": "Solve the word problem below. Work it out, then give a final line `Answer: <integer>`.\n\n{question}",
    "result_last": "The final response should give one integer on its own answer line. Show the calculation "
    "that supports your result.\n\nProblem\n{question}\n\nSolution\n",
}
DEVICES = {("compact", "work_first"): 0, ("compact", "result_last"): 1,
           ("larger", "work_first"): 4, ("larger", "result_last"): 5}


def freeze():
    initial = READ(previous.LOCK)
    for path, digest in initial["pins"].items():
        verify(path, digest)
    verify(previous.CASES, initial["cases_sha256"])
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(path, digest)
        verify(ROWS, plan["prompts_sha256"])
        return plan, READ(ROWS)
    raw = previous.author.rows("dev")
    original = READ(previous.CASES)
    fitted = {x["id"] for x in original[previous.GROUPS[0]]}
    if len(raw) != 30 or len(fitted) != 24 or not fitted <= {x["id"] for x in raw}:
        raise ValueError("Expected the archived 24/6 development split")
    home = Path(initial["sources"]["compact"]["path"])
    verify(home / "tokenizer.json", initial["sources"]["compact"]["metadata"]["tokenizer.json"])
    tokenizer = Tokenizer.from_file(str(home / "tokenizer.json"))
    old_ids = {tuple(x["input_ids"]) for group in original.values() for x in group}
    rows = {}
    for view, template in TEMPLATES.items():
        rows[view] = []
        for case in sorted(raw, key=lambda q: hashlib.sha256(q["id"].encode()).digest()):
            tokens = tokenizer.encode(template.format(question=case["question"]), add_special_tokens=False).ids
            if not tokens or len(tokens) > initial["shape"]["prompt_width"] or tuple(tokens) in old_ids:
                raise ValueError("Expected a distinct prompt inside the native shape")
            rows[view].append({"id": case["id"], "input_ids": tokens,
                               "part": "fit" if case["id"] in fitted else "audit"})
            old_ids.add(tuple(tokens))
    plan = {
        "pins": {str(p): sha(p) for p in (Path(__file__), previous.LOCK, Path(previous.author.__file__))},
        "sources": initial["sources"], "support": initial["support"], "shape": initial["shape"],
        "batch": initial["batch"], "stops": initial["stops"], "probe_cap": 1536,
        "fit_questions": 24, "audit_questions": 6, "templates": TEMPLATES,
        "scope": "Unlabeled observed prefixes from archived development questions only. Withhold one original "
        "question per family in every wording and model width; use its hidden states only to assess transfer. "
        "Do not record target answers, correctness, or use stopping as a filter. Never open evaluation banks.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "capture.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(ROWS, rows)
            write_json(LOCK, plan | {"prompts_sha256": sha(ROWS)})
        verify(ROWS, READ(LOCK)["prompts_sha256"])
        if READ(ROWS) != rows:
            raise ValueError("Frozen development probe prompts disagree")
    return READ(LOCK), rows


@torch.inference_mode()
def capture(plan, body, view, rows):
    gpu = DEVICES[body, view]
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    receipt = REPORT / f"{body}_{view}.json"
    if receipt.exists():
        old = READ(receipt)
        verify(LOCK, old["protocol_sha256"])
        verify(old["bundle"], old["bundle_sha256"])
        return
    source = plan["sources"][body]
    root = Path(source["path"])
    for path, digest in (source["shards"] | source["metadata"]).items():
        verify(root / path, digest)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    native = previous.capture.public.public_math.evaluation.native.official
    width = plan["batch"]
    states, scores, spans = [], [], []
    with (native.linear.WORK.parent / f"cuda{gpu}.lease").open("a") as gpu_lease:
        fcntl.flock(gpu_lease, fcntl.LOCK_EX)
        model = load_variable(root, device)
        if sum(x.numel() for x in model.parameters()) != source["parameters"]:
            raise ValueError("Compact body does not match its registered count")
        rows_support = torch.tensor(plan["support"], device=device)
        cache = []
        with decoder_layer_rope(), model.lm_head.register_forward_pre_hook(lambda _, args: cache.append(args[0])):
            decoder = previous.capture.NativeTrajectoryCapture(model, width, plan["shape"], rows_support, cache)
            count = 0
            for start in range(0, len(rows), width):
                batch = rows[start:start+width]
                slots = {q["id"]: i for i, q in enumerate(batch)}
                decoder.begin()
                witness = native.BASE.common.WitnessTokenizer(tokenizer)
                inputs = [(q, q["input_ids"], plan["probe_cap"]) for q in batch]
                for row, _, generated, finish in decoder.generate(inputs, plan["stops"], witness, lambda *_: False):
                    slot = slots[row["id"]]
                    h = torch.stack(decoder.states[slot]).cpu()
                    r = torch.stack(decoder.decisions[slot]).cpu()
                    winners = r[:, -4].long().tolist()
                    expected = winners[:-1] if finish == "eos" else winners
                    if (expected != list(witness.ids) or len(expected) != generated or len(h) != len(winners)
                            or h.dtype != torch.bfloat16 or (finish == "eos" and winners[-1] not in plan["stops"])):
                        raise ValueError("Captured native winners do not match emitted prefix")
                    spans.append({"id": row["id"], "part": row["part"], "offset": count, "length": len(h)})
                    count += len(h)
                    states.append(h)
                    scores.append(r)
                print(body, view, len(spans), count, flush=True)
    if len(spans) != len(rows):
        raise ValueError("Incomplete natural-prefix capture")
    bundle = WORK / f"{body}_{view}.safetensors"
    save_file({"hidden": torch.cat(states), "native": torch.cat(scores)}, str(bundle),
              metadata={"protocol_sha256": sha(LOCK), "body": body, "view": view})
    bundle.chmod(0o600)
    write_json(receipt, {"protocol_sha256": sha(LOCK), "bundle": str(bundle), "bundle_sha256": sha(bundle),
                         "spans": spans, "states": count, "body": body, "view": view})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("body", choices=("freeze", *previous.PARENTS))
    cli.add_argument("--view", choices=tuple(TEMPLATES))
    args = cli.parse_args()
    frozen, prompts = freeze()
    if args.body == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.view is not None:
        capture(frozen, args.body, args.view, prompts[args.view])
    else:
        cli.error("--view is required when capturing a body")
