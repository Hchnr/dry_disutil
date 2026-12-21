"""Record the exact old mixed rollout after the admitted teacher actions."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import save_file

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_causal_late_margin_fit as previous
from scripts.ifeval_run import sha, verify, write_json

probe = previous.probe
REPORT = probe.BASE.REPORT / "trajectory_nullspace"
WORK = probe.BASE.WORK / "trajectory_nullspace"
LOCK = REPORT / "oracle_protocol.json"
TOP = 4


def witnesses():
    p = probe.freeze()
    old = probe.fit_read(previous.REPORT / "construction.json")
    verify(previous.LOCK, old["fit_protocol_sha256"])
    accepted = {d["id"] for d in old["qualified_teacher_witnesses"]}
    rows = sorted((r for r in previous.read_witnesses(p) if r["case"]["id"] in accepted),
                  key=lambda r: r["case"]["id"])
    if len(rows) != 3 or sum(r["n"] for r in rows) != 5 or any(r["domain"] != "math" for r in rows):
        raise ValueError("Expected exactly three old arithmetic witnesses and five forced actions")
    return p, rows


def freeze():
    p, rows = witnesses()
    if LOCK.exists():
        record = probe.fit_read(LOCK)
        for f, digest in record["pins"].items():
            verify(f, digest)
        return record
    pins = (Path(__file__), Path(previous.__file__), Path(probe.__file__), probe.LOCK, probe.REVIEW,
            previous.LOCK, previous.REPORT / "construction.json", Path("src/drydistill/olmo_decode.py"),
            *(previous.REPORT / f"probe_part{part}_completion.json" for part in (0, 1)))
    report = {"pins": {str(f): sha(f) for f in pins}, "parent": p["model"], "top_candidates": TOP,
              "batch": 1, "cases": [{"id": r["case"]["id"], "positions": len(r["path"]) + 1,
                                     "fork": r["pivot"], "actions": r["n"]} for r in rows],
              "scope": "Old dev only, using the admitted forced-success mixed math paths. No new or prior holdout "
                       "row or score is loaded. Reproduce every greedy choice outside the intervention, including "
                       "the native EOS, at the original continuation cap and B1 cache shape."}
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    write_json(LOCK, report)
    return report


@torch.inference_mode()
def capture(net, row, p):
    expected = row["path"]
    prompt = row["case"]["input_ids"]
    cap = p["caps"][row["domain"]]
    context = ((len(prompt) + cap + 127) // 128) * 128
    fork = row["pivot"]
    acted = range(fork, fork + row["n"])
    if expected[:fork] != row["common"] or expected[fork:acted.stop] != row["teacher_tokens"][:row["n"]]:
        raise ValueError("The stored successful trajectory does not contain the original intervention")
    last = net.model.layers[-1]
    device = last.mlp.down_proj.weight.device
    n = len(expected) + 1
    def buffer(width, dtype=net.dtype):
        return torch.empty((n, width), dtype=dtype, device=device)
    data = {"activation": buffer(last.mlp.down_proj.in_features),
            "residual": buffer(last.mlp.down_proj.out_features),
            "down": buffer(last.mlp.down_proj.out_features),
            "leaders": buffer(TOP, torch.int32), "values": buffer(TOP),
            "native": torch.empty(n, device=device, dtype=torch.int32),
            "fork_logits": torch.empty((row["n"], net.lm_head.out_features), dtype=net.dtype, device=device)}
    current = {}
    with ExitStack() as stack, decoder_layer_rope():
        stack.callback(last.mlp.register_forward_pre_hook(
            lambda _m, args: current.update(residual=args[0])).remove)
        stack.callback(last.mlp.down_proj.register_forward_pre_hook(
            lambda _m, args: current.update(activation=args[0])).remove)
        stack.callback(last.mlp.down_proj.register_forward_hook(
            lambda _m, _args, out: current.update(down=out)).remove)
        decoder = previous.MarginDecoder(net, batch=1, context=context, graph=True)
        captured = dict(current)
        logits = decoder.prefill([prompt], [0])[0]
        data["prefill_activation"] = current["activation"].clone()
        winner = int(logits.argmax())
        for i in range(n):
            state = current if i == 0 else captured
            for name in ("activation", "residual", "down"):
                data[name][i].copy_(state[name][0, -1])
            values, labels = torch.topk(logits, TOP)
            data["leaders"][i].copy_(labels)
            data["values"][i].copy_(values)
            data["native"][i] = winner
            if i in acted:
                data["fork_logits"][i - fork].copy_(logits)
            elif i < len(expected) and winner != expected[i]:
                raise ValueError(f"Oracle reproduction disagrees at {row['case']['id']}/{i}")
            if i == len(expected):
                if winner not in p["stops"]:
                    raise ValueError(f"The oracle did not reproduce natural EOS on {row['case']['id']}")
                eos = winner
                break
            winner, = decoder.step([expected[i]], [len(prompt) + i])
            logits = decoder.raw_logits[0]
    data["target"] = torch.tensor(expected + [eos], dtype=torch.int32)
    return {k: v.cpu().contiguous() for k, v in data.items()}


def save_tape(name, arrays):
    path = WORK / f"{name}.safetensors"
    pending = path.with_suffix(".pending")
    save_file(arrays, str(pending))
    pending.replace(path)
    return {"path": str(path), "sha256": sha(path)}


def run(part, device):
    lock = freeze()
    p, rows = witnesses()
    net = previous.load(lock["parent"], device)
    receipts = {}
    for i, row in enumerate(rows):
        on_part = 1 if i == 1 else 0
        if on_part != part:
            continue
        arrays = capture(net, row, p)
        key = row["case"]["id"]
        receipts[key] = save_tape(f"oracle_{i}", arrays) | {"positions": len(arrays["target"]),
                                                            "eos": int(arrays["target"][-1])}
        print("verified original complete mixed oracle", key, receipts[key]["positions"], flush=True)
    if part == 1:
        old = previous.guards(net, p)
        arrays = {k: torch.stack([q["feature"][k] for q in old]) for k in ("feature", "down", "residual")}
        arrays["target"] = torch.tensor([q["winner"] for q in old], dtype=torch.int32)
        receipts["guards"] = save_tape("old_guards", arrays) | {"positions": len(old)}
        print("verified old guards", len(old), flush=True)
    write_json(REPORT / f"oracle_part{part}.json", {"oracle_protocol_sha256": sha(LOCK), "tapes": receipts})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "capture"))
    cli.add_argument("--part", type=int, choices=(0, 1), default=0)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    else:
        run(args.part, args.device)
