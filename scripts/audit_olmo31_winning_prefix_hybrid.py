"""Audit exact vocabulary winners when only the hidden state or the readout is borrowed."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from scripts import audit_olmo31_winning_prefix_geometry as geom
from scripts import audit_olmo31_winning_prefix_splice as replay
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint


def vocabulary_ids(spec):
    tokenizer = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    return {i: text for text, i in tokenizer.get_vocab().items()}


@torch.inference_mode()
def evaluate(device):
    plan = replay.freeze()
    rows, pointers = {}, {}
    for role in replay.ROLES:
        proof = geom.REPORT / f"{role}.json"
        data = geom.WORK / f"{role}.pt"
        rec = replay.old.READ(proof)
        verify(replay.LOCK, rec["splice_protocol_sha256"])
        verify(data, rec["sha256"])
        rows[role] = {(r["group"], r["case"]): r for r in torch.load(data, map_location="cpu", weights_only=True)}
        pointers[str(proof)] = sha(proof)
    receiver = rows[replay.RECIPIENT]
    reference_vocab = vocabulary_ids(plan["sources"][replay.RECIPIENT])
    output = []
    with ExitStack() as stack:
        ckpts = {r: Checkpoint(stack, plan["sources"][r]) for r in replay.ROLES}
        base = ckpts[replay.RECIPIENT].tensor("lm_head.weight").to(device)
        for donor in replay.DONORS:
            vocab = vocabulary_ids(plan["sources"][donor])
            aliases = {i for i in reference_vocab.keys() | vocab.keys() if reference_vocab.get(i) != vocab.get(i)}
            other = ckpts[donor].tensor("lm_head.weight").to(device)
            pairs = [(key, receiver[key], b) for key, b in rows[donor].items()]
            for start in range(0, len(pairs), plan["batch"]):
                batch = pairs[start:start + plan["batch"]]
                variants = []
                for j in (1, 2):
                    h = torch.stack([p[j]["h"] for p in batch]).to(device, dtype=torch.bfloat16)
                    variants.append(F.pad(h, (0, 0, 0, plan["batch"] - len(batch))))
                h_a, h_b = variants
                logits = {key: F.linear(features, head) for key, features, head in (
                    ("recipient", h_a, base), ("borrow_readout", h_a, other),
                    ("borrow_hidden", h_b, base), ("donor", h_b, other),
                )}
                for i, (k, a, b) in enumerate(batch):
                    native = {role: int(y[i].argmax()) for role, y in logits.items()}
                    geometry_match = (native["recipient"] == a["recaptured_action"]
                                      and native["donor"] == b["recaptured_action"]
                                      and a["top1_reproduced"] and b["top1_reproduced"]
                                      and not aliases.intersection(native.values()))
                    margins = {r: float(y[i, native["donor"]].float() - y[i, native["recipient"]].float())
                               for r, y in logits.items()}
                    if geometry_match and (margins["recipient"] != a["margin"] or margins["donor"] != b["margin"]):
                        raise ValueError("Hybrid baseline differs from native BF16 endpoint margins")
                    output.append({"group": k[0], "id": k[1], "pivot": a["pivot"], "donor_role": donor,
                                   "native_pair_exact": geometry_match, "winner_ids": native, "margins": margins})
            del other
    kept = [r["winner_ids"] for r in output if r["native_pair_exact"]]
    summary = {"valid": len(kept), "total": len(output)}
    for r in ("borrow_readout", "borrow_hidden"):
        summary[r] = {"matches_recipient": sum(p[r] == p["recipient"] for p in kept),
                      "matches_donor": sum(p[r] == p["donor"] for p in kept),
                      "other": sum(p[r] not in (p["recipient"], p["donor"]) for p in kept)}
    write_json(geom.REPORT / "hybrid.json", {"splice_protocol_sha256": sha(replay.LOCK),
        "script_sha256": sha(Path(__file__)), "inputs": pointers, "summary": summary, "rows": output,
        "scope": "At identical histories, pair the actual model outputs before the readout with either physical "
                 "BF16 vocabulary matrix. Constant B8, validate native endpoints and shared token semantics."})
    print(summary, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--gpu", type=int, default=1)
    flags = args.parse_args()
    with (replay.old.linear.WORK.parent / f"cuda{flags.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{flags.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        evaluate(device)
