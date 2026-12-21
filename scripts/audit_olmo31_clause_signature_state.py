"""Test a same-history residual transfer at the end of the required signature."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_branch_replay import BranchBuffers, BranchReplayDecoder, BranchSplice, record_branches
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import audit_olmo31_signature_ladder as ladder
from scripts import audit_olmo31_stub_clause as clause
from scripts.ifeval_run import sha, verify, write_json

REPORT = clause.REPORT / "signature_state"
WORK = clause.WORK / "signature_state"
LOCK = REPORT / "protocol.json"
LAYERS = (15, 23, 30)
ROLE = "fusion_parent"
READ = ladder.READ


def freeze():
    p = clause.freeze()
    neutral = clause.REPORT / f"{ROLE}.json"
    original = ladder.REPORT / f"{ROLE}_code_full_b_signature.json"
    a, b = READ(original), READ(neutral)
    verify(ladder.LOCK, a["protocol_sha256"])
    verify(clause.LOCK, b["protocol_sha256"])
    before, after = a["outcomes"], b["outcomes"]
    changed = {key for key in before if not before[key]["correct"] and after[key]["correct"]}
    if len(changed) < 2:
        raise ValueError("Fewer than two real programs were recovered by the matched-position prompt perturbation")
    paths = (Path(__file__), ladder.LOCK, clause.LOCK, original, neutral, ladder.CASES, clause.ROWS)
    q = {"pins": {str(path): sha(path) for path in paths}, "preset_layers_zero_based": list(LAYERS),
         "role": ROLE, "candidate_recoveries": sorted(changed),
         "scope": "The exact same declaration is fed to both prompts. At its final token use the "
                  "neutral-prompt donor residual, reconstructed through the recipient's FFN branch "
                  "addition, with a dose-matched opposite control. The surrounding graph and "
                  "subsequent continuation remain native. No donor body tokens are provided."}
    if LOCK.exists() and READ(LOCK) != q:
        raise ValueError("The signature state study changed after locking")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, q)
    return p


def capture(model, p, rows, depth):
    layout = p["shape"]["new"][ladder.GROUPS[1]]
    batch = p["batch"]
    result = {}
    with decoder_layer_rope(), ExitStack() as handles:
        inputs, outputs = record_branches(model, (depth,), handles)
        native = FixedShapeDecoder(model, batch=batch, physical_batch=batch,
                                    context=layout["context"], max_prompt=layout["prompt_width"])
        skip, branch = inputs[depth], outputs[depth]
        for i in range(0, len(rows), batch):
            pack = rows[i:i+batch]
            prompts = [q["case"]["input_ids"] for q in pack]
            seeds = [q["seeds"]["signature"] for q in pack]
            native.prefill(prompts, list(range(len(pack))))
            pad = [0]*(batch-len(pack))
            for t in range(max(map(len, seeds))):
                live = [t < len(s) for s in seeds]
                ids = [s[t] if active else 0 for s,active in zip(seeds, live, strict=True)]
                positions = [len(q)+t if active else 0 for q,active in zip(prompts, live, strict=True)]
                winners = native.step(ids+pad, positions+pad)
                for j, q in enumerate(pack):
                    if t+1 == len(seeds[j]):
                        result[q["case"]["id"]] = (skip[j, 0].clone(), branch[j, 0].clone(), winners[j])
    return result


def displacement(old, donor):
    skip, branch, _ = old
    dskip, dbranch, _ = donor
    base = (skip+branch).float()
    expected = (dskip+dbranch).float()
    direct = (expected-skip.float()).to(branch.dtype)
    direct_residual = (skip+direct).float()
    change = direct_residual-base
    energy = change.square().sum()
    errors = {"relative_rms": float(change.norm()/base.norm().clamp_min(1e-9)),
              "donor_reconstruction_relative_error": float((expected-direct_residual).norm()
                                                           /expected.norm().clamp_min(1e-9))}
    if energy == 0:
        return direct, branch, errors | {"opposite_relative_energy_error": 0.}
    update = direct.float()-branch.float()
    low, high = 0., 2.
    for _ in range(25):
        mid = (low+high)/2
        candidate = (branch.float()-mid*update).to(branch.dtype)
        moved = ((skip+candidate).float()-base).square().sum()
        if moved < energy:
            low = mid
        else:
            high = mid
    def match(s):
        q = (branch.float()-s*update).to(branch.dtype)
        err = (((skip+q).float()-base).square().sum()/energy-1.).abs().item()
        return err, q
    e, opposite = min(map(match, (low, high)), key=lambda pair: pair[0])
    if e > .01:
        raise ValueError("The opposite control missed 1% relative BF16 residual dose")
    return direct, opposite, errors | {"opposite_relative_energy_error": e}


@torch.inference_mode()
def run(p, depth, device):
    target_path = REPORT / f"layer{depth+1:02d}.json"
    if target_path.exists():
        verify(LOCK, READ(target_path)["protocol_sha256"])
        return
    root = Path(p["fixed"][ROLE]["path"])
    for file, h in p["fixed"][ROLE]["shards"].items():
        verify(root / file, h)
    model = ladder.ORACLE.BASE.common.load_model(root, device)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    orig = READ(ladder.CASES)[ladder.GROUPS[1]]
    other = READ(clause.ROWS)
    sender, receiver = capture(model, p, other, depth), capture(model, p, orig, depth)
    controls = {k: displacement(receiver[k], sender[k]) for k in receiver}
    shape = p["shape"]["new"][ladder.GROUPS[1]]
    cfg = {"batch": p["batch"], "stops": p["stops"], "limits": {"code_closed": shape["cap"]}}
    old_receipt = READ(ladder.REPORT / f"{ROLE}_code_full_b_signature.json")
    verify(Path(old_receipt["raw"]), old_receipt["raw_sha256"])
    archived = READ(old_receipt["raw"])
    out = {}
    with decoder_layer_rope():
        native = BranchReplayDecoder(model, batch=p["batch"], physical_batch=p["batch"],
                                     context=shape["context"], max_prompt=shape["prompt_width"],
                                     controls=BranchBuffers(model, (depth,), p["batch"]))
        for label, index in (("original", None), ("donor", 0), ("opposite", 1)):
            seen = {}
            def create(q, *_, component=index, registered=seen):
                key = q["case"]["id"]
                prefix = tuple(q["seeds"]["signature"])
                patches = {} if component is None else {len(prefix): (depth, controls[key][component])}
                registered[key] = BranchSplice(common=prefix, hold_through=len(prefix), patches=patches)
                return registered[key]
            with patch.object(ladder.PAIR.REPLAY, "make_splice", create):
                raw = ladder.PAIR.REPLAY.release(native, tok, orig, "code_closed", cfg)
            results = {}
            for q in orig:
                key, tokens = q["case"]["id"], q["seeds"]["signature"]
                if raw[key]["tokens"][:len(tokens)] != tokens:
                    raise ValueError("The signature was not preserved")
                if index is not None and seen[key].matched_at != [len(tokens)]:
                    raise ValueError("The recorded residual patch did not apply exactly once")
                if index is None and raw[key]["tokens"] != archived[key]["tokens"]:
                    raise ValueError("The inactive decoder graph did not exactly reproduce the baseline")
                results[key] = ladder.outcome(tok, raw[key], q["name"])
            raw_path = WORK / f"layer{depth+1:02d}_{label}.json"
            ladder.PAIR.SAVE(raw_path, raw)
            out[label] = {"raw": str(raw_path), "raw_sha256": sha(raw_path), "outcomes": results}
            print(depth+1, label, sum(q["correct"] for q in results.values()), len(results), flush=True)
    write_json(target_path, {"protocol_sha256": sha(LOCK), "controls": {k: q[2] for k, q in controls.items()},
                             "layers_one_based": [depth+1], "results": out})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", type=int, choices=LAYERS)
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()
    p = freeze()
    with (ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, args.layer, device)
