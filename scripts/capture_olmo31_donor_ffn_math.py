"""Extend the frozen successful arithmetic tapes with exact native last-FFN inputs."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import capture_olmo31_program_guard_arithmetic as source
from scripts import eval_olmo31_closed_loop_held as native
from scripts.ifeval_run import sha, verify, write_json

REPORT = Path("reports/delta_geometry/olmo31_teacher_donor_ffn/math_capture")
WORK = Path("/tmp/dry_disutil_20261218/olmo31_teacher_donor_ffn/math_capture")
LOCK = REPORT / "protocol.json"
GROUPS = source.GROUPS
DEVICES = dict(zip(GROUPS, (0, 1), strict=True))
READ = source.READ
FIELDS = ("z", "u", "skip", "head", "winner", "aa")
AA_FIELDS = ("down", "head", "logits", "winner")
EXPECTED = dict(zip(GROUPS, (12064, 10723), strict=True))


def freeze():
    previous = READ(source.LOCK)
    verify(source.CASES, previous["rows_sha256"])
    cases = READ(source.CASES)
    receipts, pins = {}, {}
    for group in GROUPS:
        path = source.REPORT / f"{group}_capture.json"
        receipt = READ(path)
        verify(source.LOCK, receipt["protocol_sha256"])
        verify(receipt["bundle"], receipt["bundle_sha256"])
        verify(receipt["raw"], receipt["raw_sha256"])
        if receipt["model"] != previous["source"] or receipt["group"] != group:
            raise ValueError("Previous math tape has a different native model or wording")
        if (
            len(cases[group]) != 24
            or len(receipt["spans"]) != 24
            or {row["id"] for row in receipt["spans"]} != {row["id"] for row in cases[group]}
            or previous["shape"][group] != {"prompt_width": 448, "cap": 2048, "context": 2560}
            or receipt["strict_states"] != EXPECTED[group]
        ):
            raise ValueError("The archived B8 development bank or held-free source membership changed")
        receipts[group] = {"path": str(path), "sha256": sha(path)}
        pins[str(path)] = sha(path)
    paths = (
        Path(__file__),
        source.LOCK,
        source.CASES,
        Path(native.__file__),
        Path("src/drydistill/olmo_fixed_shape_decode.py"),
        Path("src/drydistill/olmo_decode.py"),
    )
    plan = {
        "pins": pins | {str(path): sha(path) for path in paths},
        "source": previous["source"],
        "source_receipts": receipts,
        "shape": previous["shape"],
        "batch": previous["batch"],
        "stops": previous["stops"],
        "strict_counts": EXPECTED,
        "expected_widths": {"z": 11008, "u": 4096, "skip": 4096, "head": 4096},
        "zero_update_columns": list(AA_FIELDS),
        "scope": (
            "No new arithmetic cases and no model edit. Replay all archived lanes by original native greediness, "
            "prove exact emitted IDs and finish. Persist strict trajectories only, including their real EOS decision. "
            "Verify head and winners against the earlier capture and in-place zero-patch reconstruction of both "
            "RMS norms and the entire BF16 vocabulary in the original kernel layout."
        ),
    }
    if plan["batch"] != 8:
        raise ValueError("The archived decoder was not physical B8")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The exact replay protocol is immutable")
        if not LOCK.exists():
            write_json(LOCK, plan)
    return plan, cases


class Recorder(FixedShapeDecoder):
    def __init__(self, model, batch, shape, width):
        self.width = width
        self.snapshots, self.prefill_rows = {}, []
        self.layer = model.model.layers[-1]
        self.last_down = self.layer.mlp.down_proj
        self.outer = model.model.norm
        self.post = self.layer.post_feedforward_layernorm
        self.head = model.lm_head
        with ExitStack() as handles:
            handles.enter_context(
                self.layer.mlp.register_forward_pre_hook(
                    lambda _module, args: self.snapshots.__setitem__("skip", args[0])
                )
            )
            handles.enter_context(self.last_down.register_forward_hook(self.capture_down))
            handles.enter_context(
                self.head.register_forward_pre_hook(
                    lambda _module, args: self.snapshots.__setitem__("head", args[0])
                )
            )
            super().__init__(
                model,
                batch=batch,
                physical_batch=batch,
                context=shape["context"],
                max_prompt=shape["prompt_width"],
            )
            self.recurrent = self.payload.copy()
            self.handles = handles.pop_all()

    def close(self):
        self.handles.close()

    def capture_down(self, _module, args, output):
        self.snapshots["z"], self.snapshots["u"] = args[0], output

    def forward(self, ids, slot, start, last=None):
        logits = super().forward(ids, slot, start, last)
        s = self.snapshots
        lanes = torch.arange(ids.shape[0], device=ids.device)

        def token(x):
            return x[:, -1] if last is None else x[lanes, last]

        # The norm and projection calls use the identical full prefill or physical decode sizes.
        rebuilt_down = F.linear(s["z"], self.last_down.weight, self.last_down.bias)
        rebuilt_head = self.outer(token(s["skip"] + self.post(rebuilt_down)))
        rebuilt_logits = F.linear(rebuilt_head, self.head.weight, self.head.bias)
        winner = logits.argmax(-1)
        self.payload = {
            "z": token(s["z"]),
            "u": token(s["u"]),
            "skip": token(s["skip"]),
            "head": s["head"],
            "winner": winner.to(torch.int32),
            "aa": torch.stack(
                (
                    (token(rebuilt_down) == token(s["u"])).all(-1),
                    (rebuilt_head == s["head"]).all(-1),
                    (rebuilt_logits == logits).all(-1),
                    rebuilt_logits.argmax(-1).eq(winner),
                ),
                dim=-1,
            ),
        }
        if last is not None:
            self.prefill_rows.append(self.payload)
        return logits

    def begin(self, rows, strict):
        self.start_lengths = [len(q["input_ids"]) for q in rows]
        self.slots_to_ids = {slot: q["id"] for slot, q in enumerate(rows) if q["id"] in strict}
        self.lengths = {slot: 0 for slot in self.slots_to_ids}
        self.storage = {}
        for slot, ident in self.slots_to_ids.items():
            n = strict[ident]["states"]
            self.storage[slot] = {
                key: torch.empty((n, width), device=self.device, dtype=torch.bfloat16)
                for key, width in self.width.items()
            }
            self.storage[slot]["winner"] = torch.empty(n, device=self.device, dtype=torch.int32)
            self.storage[slot]["aa"] = torch.empty((n, len(AA_FIELDS)), device=self.device, dtype=torch.bool)

    def put(self, slot, offset, payload, lane):
        if offset != self.lengths[slot] or offset >= len(self.storage[slot]["winner"]):
            raise ValueError(f"Unexpected native action offset for {self.slots_to_ids[slot]}: {offset}")
        for key in FIELDS:
            self.storage[slot][key][offset].copy_(payload[key][lane])
        self.lengths[slot] += 1

    def prefill(self, seq, slots):
        self.prefill_rows.clear()
        logits = super().prefill(seq, slots)
        buckets = {}
        for index, ids in enumerate(seq):
            size = (len(ids) + self.prompt_bucket - 1) // self.prompt_bucket
            buckets.setdefault(size, []).append(index)
        for indices, payload in zip(buckets.values(), self.prefill_rows, strict=True):
            for lane, i in enumerate(indices):
                if slots[i] in self.storage:
                    self.put(slots[i], 0, payload, lane)
        return logits

    def step(self, tokens, lengths):
        next_tokens = super().step(tokens, lengths)
        for slot in self.storage:
            if lengths[slot] != 0:
                self.put(slot, lengths[slot] - self.start_lengths[slot] + 1, self.recurrent, slot)
        return next_tokens

    def pull(self, slot):
        if self.lengths[slot] != len(self.storage[slot]["winner"]):
            raise ValueError("Strict successful replay ended at an unexpected decision")
        return {key: values.cpu() for key, values in self.storage[slot].items()}


@torch.inference_mode()
def run(plan, group, rows):
    receipt_file = REPORT / f"{group}_capture.json"
    if receipt_file.exists():
        previous = READ(receipt_file)
        verify(LOCK, previous["protocol_sha256"])
        verify(previous["bundle"], previous["bundle_sha256"])
        verify(previous["raw"], previous["raw_sha256"])
        if previous["model"] != plan["source"]:
            raise ValueError("Existing FFN replay has another physical identity")
        return
    p = plan["source_receipts"][group]
    verify(p["path"], p["sha256"])
    before = READ(p["path"])
    source_span = {row["id"]: row for row in before["spans"]}
    strict = {k: v for k, v in source_span.items() if v["strict"]}
    reference_rows = READ(before["raw"])
    reference = {r["id"]: r for r in reference_rows}
    by_group, completed, spans, aa_counts = (
        {k: [] for k in FIELDS},
        [],
        [],
        torch.zeros(len(AA_FIELDS), dtype=torch.int64),
    )
    model_root = Path(plan["source"]["path"])
    gpu = DEVICES[group]
    device = torch.device("cuda", gpu)
    width = plan["batch"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    lease = native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        for group_files in (plan["source"]["shards"], plan["source"]["metadata"]):
            for name, digest in group_files.items():
                verify(model_root / name, digest)
        model = native.official.BASE.common.load_model(model_root, device)
        if (
            sum(q.numel() for q in model.parameters()) != plan["source"]["parameters"]
            or model.lm_head.weight.dtype != torch.bfloat16
        ):
            raise ValueError("Wrong exact BF16 training-side tape model")
        tok = Tokenizer.from_file(str(model_root / "tokenizer.json"))
        with decoder_layer_rope(), safe_open(before["bundle"], framework="pt", device="cpu") as old:
            old_head, old_competitors = (old.get_slice(key) for key in ("hidden", "related"))
            dec = Recorder(model, width, plan["shape"][group], plan["expected_widths"])
            try:
                for start in range(0, len(rows), width):
                    block = rows[start : start + width]
                    loc = {r["id"]: i for i, r in enumerate(block)}
                    dec.begin(block, strict)
                    witness = native.official.BASE.common.WitnessTokenizer(tok)
                    queue = [(r, r["input_ids"], plan["shape"][group]["cap"]) for r in block]
                    for q, text, count, finish in dec.generate(
                        queue, plan["stops"], witness, lambda *_: False
                    ):
                        key, ids = q["id"], list(witness.ids)
                        if (
                            len(ids) != count
                            or tok.decode(ids, skip_special_tokens=False) != text
                            or (ids, finish) != (reference[key]["tokens"], reference[key]["finish"])
                        ):
                            raise ValueError(f"Exact original native trajectory mismatched at {key}")
                        completed.append(key)
                        if key not in strict:
                            continue
                        entry = strict[key]
                        segment = dec.pull(loc[key])
                        at, n = entry["offset"], entry["states"]
                        expected_head = old_head[at : at + n]
                        expected_winner = old_competitors[at : at + n, -4].to(torch.int32)
                        if not (
                            segment["head"].view(torch.int16).equal(expected_head.view(torch.int16))
                            and segment["winner"].equal(expected_winner)
                            and segment["winner"][:-1].tolist() == ids
                            and int(segment["winner"][-1]) in plan["stops"]
                            and n == count + 1
                        ):
                            raise ValueError(
                                f"Captured exact head bits, winner tape or natural EOS differ for {key}"
                            )
                        aa_counts += segment["aa"].sum(0)
                        for name, value in segment.items():
                            by_group[name].append(value)
                        offset = sum(item["states"] for item in spans)
                        spans.append(entry | {"offset": offset, "source_offset": at})
                    print(
                        group,
                        start + len(block),
                        "strict trajectories",
                        len(spans),
                        "states",
                        sum(r["states"] for r in spans),
                        "zero-update",
                        aa_counts.tolist(),
                        flush=True,
                    )
            finally:
                dec.close()
    if completed != [row["id"] for row in reference_rows] or [s["id"] for s in spans] != list(strict):
        raise ValueError("Completion order or strict membership differs from the prior native tape")
    count = sum(s["states"] for s in spans)
    if count != plan["strict_counts"][group]:
        raise ValueError("Missing strict arithmetic decisions")
    bundle = WORK / f"{group}_native_ffn.safetensors"
    save_file(
        {k: torch.cat(v) for k, v in by_group.items()},
        str(bundle),
        metadata={
            "protocol_sha256": sha(LOCK),
            "wording": group,
            "source_bundle_sha256": before["bundle_sha256"],
        },
    )
    raw = WORK / f"{group}_replay.json"
    source.SAVE(
        raw, {"completion_order": completed, "spans": spans, "archive_raw_sha256": before["raw_sha256"]}
    )
    write_json(
        receipt_file,
        {
            "protocol_sha256": sha(LOCK),
            "bundle": str(bundle),
            "bundle_sha256": sha(bundle),
            "raw": str(raw),
            "raw_sha256": sha(raw),
            "spans": spans,
            "states": count,
            "strict_trajectories": len(spans),
            "native_trajectories_exact": len(completed),
            "native_head_states_exact": count,
            "native_winner_states_exact": count,
            "zero_update_states_exact": dict(zip(AA_FIELDS, aa_counts.tolist(), strict=True)),
            "zero_update_all_exact": bool((aa_counts == count).all()),
            "model": plan["source"],
            "source_receipt": p,
        },
    )
    print(receipt_file, sha(receipt_file), "bundle", sha(bundle), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", *GROUPS))
    args = cli.parse_args()
    protocol, cases = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), protocol["strict_counts"], flush=True)
    else:
        run(protocol, args.stage, cases[args.stage])
