"""Measure all seven-channel interventions at one genuine BF16 generation fork."""

import argparse
import fcntl
from itertools import combinations
from pathlib import Path

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo31_compensate_folded_channels as bridge

fold, reach, recording = bridge.fold, bridge.reach, bridge.recording
io, trial, native = bridge.io, bridge.trial, bridge.native
REPORT = fold.REPORT.parent / "retired_channel_fork"
WORK = fold.WORK.parent / "olmo31_retired_channel_fork"
LOCK = REPORT / "protocol.json"
KEY = "math-train-algebra-1341"


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    old = fold.freeze()
    original = fold.WORK / "fold_anchor_author_raw.json"
    stripped = fold.WORK / "fold_retired_author_raw.json"
    stripped_report = fold.REPORT / "fold_retired_author.json"
    io.verify(stripped, trial.read(stripped_report)["raw_sha256"])
    anchor, removed = (reach.read_pinned(original, fold.LOCK)["math"], trial.read(stripped)["validation"]["math"])
    left, right = anchor[KEY], removed[KEY]
    index = next(i for i, (a, b) in enumerate(zip(left["tokens"], right["tokens"])) if a != b)
    if not left["pass"] or right["pass"] or index < 1:
        raise ValueError("Expected the already observed regression after a common natural prefix")
    fit = fold.REPORT / "fit.json"
    pins = (Path(__file__), Path(recording.__file__), Path(reach.__file__), fold.LOCK, fit, original, stripped,
            stripped_report, Path("src/drydistill/olmo_decode.py"))
    plan = {"pins": {str(p): io.sha(p) for p in pins}, "channels": trial.read(fit)["chosen_channels"],
            "case": KEY, "index": index, "prefix": left["tokens"][:index], "chosen": left["tokens"][index],
            "other": right["tokens"][index], "anchor_archive": str(original), "removed_archive": str(stripped),
            "criterion": "Check the native state and full logits bitwise against a same-shape local replay. "
            "Measure all 2^7 subsets of retired down columns via the original BF16 GEMM, RMSNorm and LM head. "
            "Independently replay on the full removal model with the same observed winner or only the original "
            "winner forced at the exact common prefix, then release all generation and compare valid EOS."}
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def common_state(model, experiment, plan):
    queue = experiment["author_check"]["math"]
    at = next(i for i, q in enumerate(queue) if q["id"] == KEY)
    start = at - at % native.BATCH
    block = queue[start:start + native.BATCH]
    slot = at - start
    prompts = [q["input_ids"] for q in block]
    context = ((max(len(q["input_ids"]) for q in queue) + native.CAPS["math"] + 127) // 128) * 128
    points = [len(ids) for ids in prompts] + [0] * (native.BATCH - len(block))
    with decoder_layer_rope():
        decoder = recording.LayerRecorder(model, next(model.parameters()).device, context, False)
        try:
            decoder.source_at = {slot: points[slot] + plan["index"] - 1}
            logits = decoder.prefill(prompts, list(range(len(block))))
            ids = logits.argmax(-1).tolist() + [0] * (native.BATCH - len(block))
            for expected in plan["prefix"]:
                if ids[slot] != expected:
                    raise ValueError("The actual prefix diverged before the known fork")
                for j, word in enumerate(ids):
                    if word in experiment["stops"] or points[j] == 0:
                        ids[j], points[j] = 0, 0
                ids = decoder.step(ids, points)
                points = [p + 1 if p else 0 for p in points]
            state = decoder.witness[slot]
            if ids[slot] != int(state["logits"].argmax()):
                raise ValueError("The captured logits selected a different action")
            return state
        finally:
            decoder.close()


class DownReplay:
    def __init__(self, model, native_state):
        self.model = model
        self.inputs = native_state["activation"].view(1, 1, -1).expand(native.BATCH, 1, -1).contiguous()
        self.residual = native_state["residual"].view(1, 1, -1).expand(native.BATCH, 1, -1)
        self.norm = model.model.layers[-1].post_feedforward_layernorm

    @torch.inference_mode()
    def outputs(self, matrix):
        down = F.linear(self.inputs, matrix)
        hidden = self.model.model.norm((self.residual + self.norm(down))[:, 0])
        return down[0, 0], self.model.lm_head(hidden)[0]


def result(logits, plan, tok):
    chosen, other = plan["chosen"], plan["other"]
    values = logits.float()
    top = int(values.argmax())
    best_other = torch.cat((values[:chosen], values[chosen + 1:])).max()
    return {"winner": top, "winner_text": tok.decode([top]), "anchor_margin": float(values[chosen] - best_other),
            "anchor_logit": float(values[chosen]), "removed_winner_logit": float(values[other]),
            "anchor_vs_removed_winner": float(values[chosen] - values[other])}


@torch.inference_mode()
def sweep(model, tok, experiment, plan):
    matrix = model.get_parameter(fold.MATRICES[-1]).detach()
    channels = torch.tensor(plan["channels"], device=matrix.device)
    saved = matrix.index_select(1, channels)
    state = common_state(model, experiment, plan)
    local = DownReplay(model, state)
    down, logits = local.outputs(matrix)
    if not torch.equal(down, state["down"]) or not torch.equal(logits, state["logits"]):
        raise ValueError("The local BF16 replay differs at the original endpoint")
    matrix.index_fill_(1, channels, 0)
    stripped = common_state(model, experiment, plan)
    down, logits = local.outputs(matrix)
    if any(not torch.equal(state[key], stripped[key]) for key in ("residual", "activation")):
        raise ValueError("A change to the last down projection also changed the observed upstream state")
    if not torch.equal(down, stripped["down"]) or not torch.equal(logits, stripped["logits"]):
        raise ValueError("The local BF16 replay differs at the removed endpoint")
    if int(state["logits"].argmax()) != plan["chosen"] or int(logits.argmax()) != plan["other"]:
        raise ValueError("The authoritative original and removed winners were not reproduced")
    matrix.index_copy_(1, channels, saved)
    entries = []
    for size in range(len(channels) + 1):
        for subset in combinations(plan["channels"], size):
            cols = torch.tensor(subset, dtype=torch.long, device=matrix.device)
            values = matrix.index_select(1, cols)
            matrix.index_fill_(1, cols, 0)
            down, logits = local.outputs(matrix)
            entries.append({"removed": subset, **result(logits, plan, tok),
                            "down_changed_bf16": int((down != state["down"]).sum())})
            matrix.index_copy_(1, cols, values)
    wins = [r for r in entries if r["winner"] == plan["chosen"]]
    largest = max(len(r["removed"]) for r in wins)
    metrics = {"protocol_sha256": io.sha(LOCK), "endpoint_native_parity": True, "table": entries,
               "minimum_restoration": [r for r in wins if len(r["removed"]) == largest],
               "anchor_wins_by_removed_count": [sum(len(r["removed"]) == i for r in wins) for i in range(len(channels) + 1)],
               "old_channel_bf16_activation": state["activation"].index_select(0, channels).tolist()}
    io.write_json(REPORT / "bf16_subsets.json", metrics)
    print("minimum restoration", metrics["minimum_restoration"], flush=True)
    return matrix, channels, saved


@torch.inference_mode()
def release_at_fork(model, tok, experiment, plan, matrix, channels, saved):
    matrix.index_fill_(1, channels, 0)
    archived = trial.read(Path(plan["removed_archive"]))["validation"]["math"]
    queue = experiment["author_check"]["math"]
    traces, metrics = {}, {}
    for arm, word in (("same_action", plan["other"]), ("restore_original_action", plan["chosen"])):
        forced = {KEY: plan["prefix"] + [word]}
        rows, _ = reach.trace(model, tok, experiment, "math", queue, forced=forced)
        required = set(archived) - ({KEY} if arm == "restore_original_action" else set())
        if any(not reach.equal_path(rows[key], archived[key]) for key in required):
            raise ValueError("Forcing only an observed action altered a control trajectory")
        traces[arm] = rows
        metrics[arm] = reach.summarize_trajectory(rows[KEY])
    matrix.index_copy_(1, channels, saved)
    raw = WORK / "forced_raw.json"
    io.write_json(raw, traces)
    io.write_json(REPORT / "forced_release.json", {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw),
                                                   "outcomes": metrics})
    print("causal outcomes", metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    print("frozen seven-channel fork audit", io.sha(LOCK), flush=True)
    with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        experiment = fold.freeze()
        model, tokenizer = native.load_model(experiment["anchor"], device)
        array, indices, previous = sweep(model, tokenizer, experiment, plan)
        release_at_fork(model, tokenizer, experiment, plan, array, indices, previous)
