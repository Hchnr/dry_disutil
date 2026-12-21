"""Test whether live donor FFN operators compose across an identical history."""

import argparse
import fcntl
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.olmo_branch_replay import BranchSplice
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_branch_factorial_replay as previous
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

old = previous.old
REPORT = previous.REPORT / "composition"
LOCK = REPORT / "protocol.json"
WINDOWS = (1, 4)
LENGTHS = (8, 16, 32)


def freeze():
    plan = previous.freeze()
    before = previous.REPORT / "result.json"
    verify(previous.LOCK, old.READ(before)["protocol_sha256"])
    if LOCK.exists():
        p = old.READ(LOCK)
        for file, digest in p["pins"].items():
            verify(Path(file), digest)
        return p
    p = plan | {"pins": {str(x): sha(x) for x in (Path(__file__), previous.LOCK, before)},
                "windows": WINDOWS, "lengths": LENGTHS,
                "scope": "After the single-layer study, apply all four actual donor FFNs jointly on the live, "
                         "previously modified recipient state. Use the same four layer depths and an opposite "
                         "operator-control expression. Add longer token controls without supplying a passing "
                         "program or more than half the archived teacher response. The selected archive is fixed."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def load_operators(model, plan, donor):
    operators = {}
    spec = plan["sources"][donor]
    with ExitStack() as files:
        cp = Checkpoint(files, spec)
        for depth in plan["layers"]:
            block = model.model.layers[depth]
            new = {
                "mlp": deepcopy(block.mlp),
                "post_feedforward_layernorm": deepcopy(block.post_feedforward_layernorm),
            }
            for name, part in new.items():
                for tensor, target in part.named_parameters():
                    target.copy_(cp.tensor(f"model.layers.{depth}.{name}.{tensor}"))
            operators[depth] = new
    return operators


class OperatorReplay(SpliceDecoder):
    def __init__(self, model, *args, operators, reverse, **kwargs):
        device = next(model.parameters()).device
        self.mask = torch.zeros((kwargs["batch"], 1, 1), dtype=torch.bool, device=device)
        live = {}
        with ExitStack() as hooks:
            for depth, net in operators.items():
                layer = model.model.layers[depth]

                def get(_, args, key=depth):
                    live[key] = args[0]

                def swap(_, args, out, key=depth, branch=net):
                    if out.shape[1] != 1:
                        return out
                    donor = branch["post_feedforward_layernorm"](branch["mlp"](live[key]))
                    used = (2 * out.float() - donor.float()).to(out.dtype) if reverse else donor
                    return torch.where(self.mask, used, out)

                hooks.enter_context(layer.mlp.register_forward_pre_hook(get))
                hooks.enter_context(layer.post_feedforward_layernorm.register_forward_hook(swap))
            super().__init__(model, *args, **kwargs)

    def step(self, tokens, lengths):
        self.mask.zero_()
        for i, (trial, active) in enumerate(zip(self.splices, lengths)):
            if active and trial.choose_patch() is not None:
                self.mask[i, 0, 0] = True
        return super().step(tokens, lengths)


@torch.inference_mode()
def run(plan, role, device):
    model, tok = previous.load_model(plan, role, device)
    donor = "code31" if role == "anchor" else "anchor"
    operators = load_operators(model, plan, donor)
    rows = [q for q in old.READ(previous.CASES) if q["recipient"] == role]
    b = plan["batch"]
    for name, cap, width, context, items in previous.cohorts(rows):
        path = REPORT / f"{role}_{name}.json"
        if path.exists():
            verify(LOCK, old.READ(path)["protocol_sha256"])
            continue
        bench = {"batch": b, "limits": {old.GROUP: cap}, "stops": plan["stops"]}
        with decoder_layer_rope():
            direct = SpliceDecoder(model, batch=b, physical_batch=b, context=context, max_prompt=width)
            tokens = {}
            for n in LENGTHS:
                chosen = []
                for item in items:
                    state = item["native"][donor]["tokens"]
                    tail = item["pivot"] + n
                    if tail <= len(state)//2 and not old.OLD.judge(old.GROUP, item["case"], tok.decode(
                            state[:tail], skip_special_tokens=False))["correct"]:
                        chosen.append(previous.packed_trial(item))
                trial = old.REPLAY.release(direct, tok, chosen, old.GROUP, bench, n)
                if any(len(x["applied"]) != n for x in trial.values()):
                    raise ValueError("Unmatched longer token control")
                tokens[str(n)] = {k: bool(v["correct"]) for k, v in trial.items()}
            del direct
            arms = {}
            for arm in ("coupled_operators", "opposite"):
                decoder = OperatorReplay(model, batch=b, physical_batch=b, context=context, max_prompt=width,
                                         operators=operators, reverse=arm == "opposite")
                with patch.object(old.REPLAY, "make_splice", lambda q, dose, foil: BranchSplice()):
                    natural = old.REPLAY.release(decoder, tok, [previous.packed_trial(q) for q in items], old.GROUP, bench)
                for item in items:
                    actual = natural[item["case"]["id"]]
                    if any(actual[k] != item["native"][role][k] for k in ("tokens", "finish", "correct")):
                        raise ValueError("Disabled multi-operator graph changed native generation")
                windows = {}
                for n in WINDOWS:
                    slots = {}
                    for item in items:
                        t = item["pivot"]
                        positions = {j: (0, None) for j in range(max(1, t-n+1), t+1)}
                        slots[item["case"]["id"]] = BranchSplice(tuple(item["common"]), t if n > 1 else 0, positions)
                    with patch.object(old.REPLAY, "make_splice", lambda q, dose, foil, bank=slots: bank[q["case"]["id"]]):
                        answers = old.REPLAY.release(decoder, tok, [previous.packed_trial(q) for q in items], old.GROUP, bench)
                    result = {}
                    for item in items:
                        key = item["case"]["id"]
                        t = item["pivot"]
                        seq = answers[key]["tokens"]
                        ex = item["native"][donor]["tokens"][t]
                        if slots[key].matched_at != list(slots[key].patches):
                            raise ValueError("Actual dynamic operator window does not match its frozen history")
                        result[key] = {"correct": answers[key]["correct"], "native_donor_action": len(seq) > t and seq[t] == ex}
                    windows[str(n)] = result
                arms[arm] = windows
                del decoder
        write_json(path, {"protocol_sha256": sha(LOCK), "tokens": tokens, "arms": arms, "baseline_exact": len(items)})
        print(role, name, "longer", {n: sum(x.values()) for n, x in tokens.items()}, "coupled",
              {a: {n: sum(x["correct"] for x in y.values()) for n, y in v.items()} for a, v in arms.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--role", choices=previous.ROLES, default="anchor")
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(plan, args.role, device)
