"""Capture natural arithmetic states on 24 previously used structural development IDs."""

import argparse
import fcntl
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo31_long_math_guard as capture
from scripts import olmo31_static_body_first_margin_guard as original
from scripts.ifeval_run import sha, verify, write_json


READ, SAVE = capture.READ, capture.SAVE
ROOT = Path("reports/delta_geometry/olmo31_verified_stub_branch")
REPORT = ROOT / "readout/competition_guard/source"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_verified_stub_branch/readout/competition_guard/source")
LOCK, CASES, CORPUS = REPORT / "protocol.json", WORK / "cases.json", Path("data/diagnostics/gsm8k.jsonl")
GROUPS = capture.GROUPS
DEVICES = dict(zip(GROUPS, (0, 1), strict=True))
TEMPLATES = {
    GROUPS[0]: "Solve the following math problem step by step. Give the exact final value on a separate line headed Answer:.\n\n{question}\n",
    GROUPS[1]: "{question}\n\nShow the calculations needed to solve this problem. On the last line write Answer: followed by the exact final number.\n",
}
SHAPE = {"prompt_width": 448, "cap": 2048, "context": 2560}


def freeze():
    original_code = ROOT / "protocol.json"
    old_fit = ROOT / "readout/protocol.json"
    constructed = ROOT / "readout/construction.json"
    build = READ(constructed)
    verify(old_fit, build["protocol_sha256"])
    if not build["admitted"] or len(build["support"]) != 39:
        raise ValueError("The original program readout was not admitted on the fixed support")
    source = READ(original_code)
    proof = next(Path("reports").glob("**/static_readout/native/physical_fit.json"))
    fitted = READ(proof)
    verify(proof.with_name("protocol.json"), fitted["protocol_sha256"])
    expected = source["parent"]
    if any(fitted[k] != expected[k] for k in ("path", "parameters", "shards")):
        raise ValueError("The untouched role_readout_fit physical model differs from the original program-fit parent")
    root = Path(expected["path"])
    verify(root / "tokenizer.json", expected["metadata"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    inputs = {q["id"]: q for line in CORPUS.read_text().splitlines() for q in (json.loads(line),)}
    files = [Path(__file__), Path(capture.__file__), Path(capture.public.public_math.evaluation.native.official.__file__),
             Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/olmo_decode.py"),
             original_code, old_fit, constructed, proof, proof.with_name("protocol.json"), CORPUS]
    rows, partitions, inventories = {g: [] for g in GROUPS}, {}, {}
    specs = ((original.source.REPORT, ("layer_fit", "combination_fit")), (original.REPORT, ("fresh_guard",)))
    for directory, names in specs:
        fixed_file, raw_file = directory / "protocol.json", directory / "development_capture.json"
        registered, receipt = READ(fixed_file), READ(raw_file)
        verify(fixed_file, receipt["protocol_sha256"])
        verify(CORPUS, registered["pins"][str(CORPUS)])
        verify(receipt["raw"], receipt["raw_sha256"])
        if registered["tokenizer_sha256"] != expected["metadata"]["tokenizer.json"]:
            raise ValueError("The development tokenizer differs from the dense parent")
        earlier = READ(receipt["raw"])
        files.extend((fixed_file, raw_file, Path(receipt["raw"])))
        for name in names:
            views = registered["development"][name]
            ids = [q["id"] for q in views[GROUPS[0]]]
            if len(ids) != 8 or len(set(ids)) != 8 or set(ids) & {i for keys in partitions.values() for i in keys}:
                raise ValueError("Development source partition does not have 8 separate IDs")
            partitions[name] = ids
            inventories[name] = {g: sum(len(q["teacher_ids"]) for q in earlier[name][g]) for g in GROUPS}
            for group in GROUPS:
                right = [{k: row[k] for k in ("id", "input_ids")} for row in earlier[name][group]]
                if views[group] != right or ids != [q["id"] for q in right]:
                    raise ValueError("The raw developer tape changed from its original registered IDs and tokens")
                for case in views[group]:
                    q = inputs[case["id"]]
                    text = TEMPLATES[group].format(question=q["question"])
                    if (capture.public.public_math.evaluation.native.official.EXCLUDED.search(q["question"])
                            or tok.encode(text, add_special_tokens=False).ids != case["input_ids"]
                            or len(case["input_ids"]) > SHAPE["prompt_width"]):
                        raise ValueError("Development text, benign arithmetic scope or frozen tokenization changed")
                    judge = capture.public.public_math.evaluation.native.official.judge
                    if not judge(group, q, "Answer: " + q["answer"])["correct"]:
                        raise ValueError("The actual frozen arithmetic grader rejected the authored exact answer")
                    rows[group].append(case | {"prompt": text, "answer": q["answer"], "partition": name})
    if any(len(v) != 24 for v in rows.values()) or source["batch"] != 8:
        raise ValueError("Expect 24 development IDs in each registered wording at native B8")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    plan = {"pins": {str(f): sha(f) for f in files}, "source": expected, "support": build["support"],
            "stops": source["stops"], "batch": source["batch"], "shape": {g: SHAPE for g in GROUPS},
            "partitions": partitions, "previous_prefix_tokens": inventories, "questions": 24,
            "scope": "All natural BF16 source-model decisions on old structural development questions, including the "
                     "true EOS action when it occurs. No forced history. Save both successful and unsuccessful "
                     "histories with strict membership for hard guards and explicit per-trajectory metric weights."}
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            saved = READ(LOCK)
            verify(CASES, saved["rows_sha256"])
            if saved != plan | {"rows_sha256": sha(CASES)} or READ(CASES) != rows:
                raise ValueError("The program guard source protocol has changed")
            return saved, rows
        SAVE(CASES, rows)
        plan["rows_sha256"] = sha(CASES)
        write_json(LOCK, plan)
    return plan, rows


@torch.inference_mode()
def run(plan, group, rows):
    through = REPORT / f"{group}_capture.json"
    if through.exists():
        prior = READ(through)
        verify(LOCK, prior["protocol_sha256"])
        verify(prior["bundle"], prior["bundle_sha256"])
        verify(prior["raw"], prior["raw_sha256"])
        if prior["model"] != plan["source"]:
            raise ValueError("Existing native tape is from a different physical baseline")
        return
    native = capture.public.public_math.evaluation.native
    gpu = DEVICES[group]
    device = torch.device("cuda", gpu)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(plan["source"]["path"])
    lease = native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        for name, digest in plan["source"]["shards"].items():
            verify(root / name, digest)
        for name, digest in plan["source"]["metadata"].items():
            verify(root / name, digest)
        net = native.official.BASE.common.load_model(root, device)
        if (sum(q.numel() for q in net.parameters()) != plan["source"]["parameters"]
                or net.lm_head.weight.dtype != torch.bfloat16):
            raise ValueError("The actual BF16 baseline changed the physical source inventory")
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        support = torch.tensor(plan["support"], device=device)
        cache, states, scores, trajectories, spans = [], [], [], [], []
        shape, width = plan["shape"][group], plan["batch"]
        with decoder_layer_rope(), net.lm_head.register_forward_pre_hook(lambda _, args: cache.append(args[0])):
            dec = capture.NativeTrajectoryCapture(net, width, shape, support, cache)
            for start in range(0, len(rows), width):
                block = rows[start:start + width]
                witness = native.official.BASE.common.WitnessTokenizer(tok)
                dec.begin()
                slots = {q["id"]: slot for slot, q in enumerate(block)}
                queue = [(q, q["input_ids"], shape["cap"]) for q in block]
                for q, text, count, finish in dec.generate(queue, plan["stops"], witness, lambda *_: False):
                    ids = list(witness.ids)
                    if len(ids) != count or tok.decode(ids, skip_special_tokens=False) != text:
                        raise ValueError("Native emitted IDs do not reproduce delivered text")
                    grade = native.official.judge(group, q, text)
                    strict = grade["correct"] and finish == "eos"
                    slot = slots[q["id"]]
                    related = torch.stack(dec.decisions[slot]).cpu()
                    hidden = torch.stack(dec.states[slot]).cpu()
                    winners = related[:, -4].to(torch.int64).tolist()
                    if finish not in ("eos", "length") or hidden.dtype != torch.bfloat16 or len(hidden) != len(winners):
                        raise ValueError("Unexpected native trajectory stop or hidden representation")
                    if finish == "eos":
                        matches = len(winners) == count + 1 and winners[:-1] == ids and winners[-1] in plan["stops"]
                    else:
                        matches = len(winners) == count == shape["cap"] and winners == ids
                    if not matches:
                        raise ValueError(f"Native hidden capture failed exact winner-tape replay for {q['id']}")
                    spans.append({"id": q["id"], "partition": q["partition"], "states": len(winners),
                                  "offset": sum(len(x) for x in states), "strict": strict, "finish": finish,
                                  "trajectory_mass": 1.0, "uniform_per_state_weight": 1.0 / len(winners)})
                    states.append(hidden)
                    scores.append(related)
                    trajectories.append({"id": q["id"], "tokens": ids, "finish": finish, "strict": strict, **grade})
                print(group, start + len(block), "decisions", sum(len(h) for h in states),
                      "strict", sum(q["strict"] for q in spans), flush=True)
        if len(spans) != len(rows) or {q["id"] for q in spans} != {q["id"] for q in rows}:
            raise ValueError("The captured tapes did not cover exactly the registered 24 prompts")
        bundle, raw = WORK / f"{group}_native.safetensors", WORK / f"{group}_native.json"
        save_file({"hidden": torch.cat(states), "related": torch.cat(scores)}, str(bundle),
                  metadata={"protocol_sha256": sha(LOCK), "group": group,
                            "fitted_shard_sha256": plan["source"]["shards"]["model-00003-of-00003.safetensors"]})
        SAVE(raw, trajectories)
        write_json(through, {"protocol_sha256": sha(LOCK), "bundle": str(bundle), "bundle_sha256": sha(bundle),
                   "raw": str(raw), "raw_sha256": sha(raw), "spans": spans, "states": sum(q["states"] for q in spans),
                   "strict_states": sum(q["states"] for q in spans if q["strict"]), "strict_trajectories": sum(q["strict"] for q in spans),
                   "model": plan["source"], "group": group, "format": "BF16 hidden; FP32 support scores, winner ID, winner score, fixed best ID, fixed best score"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", *GROUPS))
    args = cli.parse_args()
    plan, rows = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), {g: len(x) for g, x in rows.items()}, plan["source"]["shards"], flush=True)
    else:
        run(plan, args.stage, rows[args.stage])
