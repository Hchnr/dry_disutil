"""Test natural body actions from equivalent instructions at a common prefix."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import Splice, SpliceDecoder
from scripts import eval_olmo31_completion_phase as phase
from scripts.ifeval_run import sha, verify, write_json

study = phase.study
READ, SAVE = phase.READ, phase.SAVE
REPORT = phase.REPORT / "natural_action_donor"
WORK = phase.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
VIEWS = {"exact_empty": "no_commentary", "new_artifact": "new_boundary"}
HORIZONS = (1, 4, 12)


def native(view):
    p = phase.REPORT / f"math_forward_{view}.json"
    r = READ(p)
    verify(phase.LOCK, r["protocol_sha256"])
    verify(r["raw"], r["sha256"])
    return p, {q["id"]: q for q in READ(r["raw"])}


def bracket(tok, old, other):
    pivot = next((k for k, (a, b) in enumerate(zip(old, other)) if a != b), None)
    if pivot is None:
        return None
    text = tok.decode(old[:pivot], skip_special_tokens=False)
    header = phase.HEADER.match(text)
    if (not header or "def " not in text or phase.CLOSING.search(text, header.end())
            or phase.has_function_body(text[header.end():])):
        return None
    donor = []
    for token in other[pivot:pivot+max(HORIZONS)]:
        if chr(96) in tok.decode([token], skip_special_tokens=False):
            break
        donor.append(token)
    return {"common": old[:pivot], "native_first": old[pivot], "forced_tokens": donor} if donor else None


def freeze():
    base, _ = phase.freeze()
    vocab = Path(base["models"]["math_forward"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    pins, actions, baselines = {}, {}, {}
    for target, origin in VIEWS.items():
        f, lhs = native(target)
        g, rhs = native(origin)
        if lhs.keys() != rhs.keys():
            raise ValueError("Source and target must use the same functions")
        actions[target] = {i: bracket(tok, q["tokens"], rhs[i]["tokens"]) for i, q in lhs.items()}
        baselines[target] = lhs
        pins |= {str(f): sha(f), str(g): sha(g)}
    protocol = {"pins": pins | {str(f): sha(f) for f in (Path(__file__), phase.LOCK, phase.ROWS, vocab)},
                "views": VIEWS, "horizons": list(HORIZONS), "actions": actions,
                "scope": "Use the first shared definition-prefix divergence, selecting solely by the fixed "
                         "alternate wording, neither tests nor answer correctness. Release after at most "
                         "1/4/12 source tokens, excluding the donor's closing and ending token."}
    if LOCK.exists() and READ(LOCK) != protocol:
        raise ValueError("The donor protocol changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, protocol)
    return base, protocol, baselines


class ObservedSplice(Splice):
    def choice(self, winner, logits):
        if not self.emitted:
            self.opening.winner = winner
        chosen = super().choice(winner, logits)
        self.opening.chosen.append(chosen)
        return chosen


class DonorDecoder(SpliceDecoder):
    def register_splices(self, splices):
        rules = []
        for opening, action in zip(splices, self.actions, strict=True):
            rule = ObservedSplice() if action is None else ObservedSplice(
                common=tuple(action["common"]), native_first=action["native_first"],
                forced_tokens=tuple(action["forced_tokens"][:self.horizon]))
            rule.opening = opening
            rules.append(rule)
        super().register_splices(rules)


def compare_packet(dec, tok, base, prompts, actions, baseline):
    dec.actions = [actions[q["id"]] for q in prompts]
    rows = study.packet(dec, tok, prompts, base, "fresh")
    indexes = {q["id"]: j for j, q in enumerate(prompts)}
    for q in rows:
        i = indexes[q["id"]]
        old, trace = baseline[q["id"]], dec.splices[i]
        if dec.actions[i]:
            if not trace.applied or not trace.first_agreed:
                raise ValueError("The registered native decision was not reproduced")
        elif (q["tokens"], q["finish"]) != (old["tokens"], old["finish"]):
            raise ValueError("An unchanged case differed from its baseline")
        if q["tokens"][:1] != old["tokens"][:1]:
            raise ValueError("The alternate action changed opening")
        text = tok.decode(q["tokens"], skip_special_tokens=False)
        q["strict_format"] = phase.strict.matching_format("fenced", text)
        q["applied"], q["margins"] = trace.applied, trace.margins
    return rows


@torch.inference_mode()
def run(base, plan, baselines, gpu, horizons):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    net, tok = study.load(base, base["models"]["math_forward"], device)
    s = base["shape"]["fresh"]
    batch = base["batch"]
    rows = READ(phase.ROWS)
    with decoder_layer_rope():
        dec = DonorDecoder(net, batch, s["context"], physical_batch=batch, max_prompt=s["prompt_width"])
        for horizon in horizons:
            dec.horizon = horizon
            for view in VIEWS:
                f = REPORT / f"donor_{horizon}_{view}.json"
                if f.exists():
                    rec = READ(f)
                    verify(LOCK, rec["protocol_sha256"])
                    verify(rec["raw"], rec["sha256"])
                    continue
                output = [q for i in range(0, len(rows[view]), batch) for q in compare_packet(
                    dec, tok, base, rows[view][i:i+batch], plan["actions"][view], baselines[view])]
                raw = WORK / f.name
                SAVE(raw, output)
                summary = {"applied": sum(bool(q["applied"]) for q in output),
                           "execution": sum(q["correct"] for q in output),
                           "joint": sum(q["strict"] and q["strict_format"] for q in output),
                           "gain_ids": [q["id"] for q in output if q["strict"] and q["strict_format"]]}
                write_json(f, {"protocol_sha256": sha(LOCK), "raw": str(raw), "sha256": sha(raw), **summary})
                print(horizon, view, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=7)
    cli.add_argument("--horizon", nargs="+", type=int, choices=HORIZONS, default=list(HORIZONS))
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    base, plan, baselines = freeze()
    if args.freeze:
        print({v: sum(a is not None for a in p.values()) for v, p in plan["actions"].items()}, flush=True)
    else:
        lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            run(base, plan, baselines, args.gpu, args.horizon)
