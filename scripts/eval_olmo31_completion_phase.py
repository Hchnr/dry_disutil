"""Compare native rollout with early fence interventions on frozen new functions."""

import argparse
import ast
import fcntl
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_contract_strict_format as strict
from scripts import audit_olmo31_opening_row_reuse as temporal
from scripts import eval_olmo31_paired_body_blind as blind
from scripts import olmo31_completion_phase_cases as authored
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

study = temporal.study
READ, SAVE = study.READ, study.SAVE
REPORT = study.REPORT / "completion_phase"
WORK = study.WORK / REPORT.name
LOCK, ROWS = REPORT / "protocol.json", WORK / "rows.json"
ARMS = ("math31", "code31", "math_forward", "opener_only", "conditional_origin", "conditional_deny")
METRICS = ("opening", "execution", "execution_eos", "format", "joint", "early_close")
FENCE = chr(96) * 3
HEADER = re.compile(r"\A[ \t]*" + FENCE + r"(?:python|py)[ \t]*\r?\n", re.IGNORECASE)
CLOSING = re.compile(r"(?m)^[ \t]*" + FENCE)
FAMILY = {
    "exact_empty": ("Implement the Python function described in this specification.",
                    "Deliver the complete implementation in one fenced Python block. Leave everything outside it empty."),
    "no_commentary": ("Implement the Python function described in this specification.",
                      ("Deliver the complete implementation in one fenced Python block. "
                      "Do not write commentary before or after the block.")),
    "new_boundary": ("Complete the Python function according to its specification.",
                     ("Output a single Python code block containing the definition. "
                     "Start with the opening fence and finish with the closing fence.")),
    "new_artifact": ("Supply the complete implementation described by this function.",
                     "Your answer should contain only the finished function in one Markdown Python code block."),
}


def freeze():
    base = study.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for f, digest in plan["pins"].items():
            verify(f, digest)
        verify(ROWS, plan["rows_sha256"])
        return base | {"shape": plan["shape"]}, plan
    with ThreadPoolExecutor(8) as pool:
        fresh = [case for _, case in pool.map(blind.verified, authored.fixtures())]
    prior = [q for records in READ(study.ROWS).values() for panel in records.values() for q in panel]
    prior += study.EVAL.prompts("official")["code_closed"] + READ(blind.ROWS)["code_full_b"]
    used_names = {s for q in prior for s in re.findall(r"(?m)^def (\w+)\(", q["question"])}
    names = [re.match(r"def (\w+)\(", q["question"]).group(1) for q in fresh]
    if len(names) != 16 or len(set(names)) != len(names) or used_names.intersection(names):
        raise ValueError("The independent functions must have 16 unique unused names")

    vocab = Path(base["models"]["math_forward"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    rows = {}
    for view, (lead, instruction) in FAMILY.items():
        items = []
        for q in fresh:
            prompt = lead + "\n\n" + q["question"] + "\n" + instruction
            ids = tok.encode(prompt + study.BREAK, add_special_tokens=False).ids
            if ids[:-1] != tok.encode(prompt, add_special_tokens=False).ids:
                raise ValueError("The fixed answer boundary must add exactly one token")
            items.append(q | {"prompt": prompt + study.BREAK, "input_ids": ids, "format": "fenced",
                              "target": base["targets"]["fenced"]})
        rows[view] = items
    width = (max(len(q["input_ids"]) for items in rows.values() for q in items) + 63) // 64 * 64
    cap = base["shape"]["fresh"]["cap"]
    shape = {"fresh": {"prompt_width": width, "cap": cap, "context": (width + cap + 127) // 128 * 128}}
    pins = (Path(__file__), Path(authored.__file__), Path(strict.__file__), Path(temporal.__file__),
            Path(blind.__file__), vocab, study.LOCK, study.ROWS, blind.ROWS)
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    SAVE(ROWS, rows)
    plan = {
        "pins": {str(f): sha(f) for f in pins}, "rows_sha256": sha(ROWS), "shape": shape,
        "views": list(FAMILY), "arms": list(ARMS), "per_view": len(fresh), "draws": 30000, "seed": 803201,
        "scope": "Freeze four response instructions over 16 independent pure functions before model inference. "
                 "The first token is always selected by the checkpoint. The two conditionals only alter rank when "
                 "a greedy token would close the first Python block without a complete nonstub function. "
                 "Origin replaces the migrated delimiter row with its Math3.1 value for that lane and step. "
                 "Deny vetoes premature closing alternatives for that same purpose. "
                 "Score exact format and require an unforced natural EOS with all executed assertions.",
    }
    write_json(LOCK, plan)
    return base | {"shape": shape}, plan


def has_function_body(source):
    """Treat placeholder-only bodies and syntactically incomplete definitions as unfilled."""
    try:
        parsed = ast.parse(source)
    except SyntaxError:
        return False
    for node in parsed.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for stmt in node.body:
            if isinstance(stmt, ast.Pass):
                continue
            if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, (str, type(Ellipsis)))):
                continue
            if isinstance(stmt, ast.Raise):
                exc = stmt.exc.func if isinstance(stmt.exc, ast.Call) else stmt.exc
                if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                    continue
            return True
    return False


class ConditionalDecoder(SpliceDecoder):
    """Compare full native scores, changing only the registered early-closing decision."""

    def __init__(self, net, tok, target, baseline, mode, outer_capture, **shape):
        self.net = net
        self.tok = tok
        self.target = target
        self.baseline = baseline
        self.mode = mode
        self.fence_tokens = tuple(value for text, value in tok.get_vocab().items() if chr(96) in text)
        self.fence_lookup = set(self.fence_tokens)
        super().__init__(net, **shape)
        self.hidden = outer_capture[-1]

    def register_splices(self, splices):
        super().register_splices(splices)
        self.changes = [[] for _ in splices]
        self.considered = [0 for _ in splices]

    def closes_incomplete_block(self, previous, candidate):
        if candidate not in self.fence_lookup:
            return False
        if not previous or previous[0] != self.target:
            return False
        text = self.tok.decode(previous, skip_special_tokens=False)
        header = HEADER.match(text)
        if not header or CLOSING.search(text, header.end()):
            return False
        expanded = self.tok.decode([*previous, candidate], skip_special_tokens=False)
        closing = CLOSING.search(expanded, header.end())
        return bool(closing and not has_function_body(expanded[header.end():closing.start()]))

    def origin_logits(self):
        row = self.net.lm_head.weight[self.target]
        previous = row.clone()
        try:
            row.copy_(self.baseline)
            altered = linear(self.hidden, self.net.lm_head.weight, self.net.lm_head.bias)
        finally:
            row.copy_(previous)
        before = self.decode_logits
        if not (torch.equal(before[:, :self.target], altered[:, :self.target])
                and torch.equal(before[:, self.target+1:], altered[:, self.target+1:])):
            raise ValueError("The identical-shape BF16 recomputation changed a protected vocabulary row")
        return altered

    def step(self, tokens, lengths):
        native = FixedShapeDecoder.step(self, tokens, lengths)
        original = None
        for i, (position, splice) in enumerate(zip(lengths, self.splices, strict=False)):
            if not position:
                continue
            winner = native[i]
            preferred = winner
            if self.closes_incomplete_block(splice.chosen, winner):
                self.considered[i] += 1
                if self.mode == "conditional_origin" and winner == self.target:
                    if original is None:
                        original = self.origin_logits()
                    preferred = int(original[i].argmax())
                elif self.mode == "conditional_deny":
                    forbidden = [j for j in self.fence_tokens if self.closes_incomplete_block(splice.chosen, j)]
                    allowed = self.decode_logits[i].clone()
                    allowed[forbidden] = -torch.inf
                    preferred = int(allowed.argmax())
                if winner != preferred:
                    self.changes[i].append((len(splice.chosen), winner, preferred,
                                            float(self.decode_logits[i, winner]) -
                                            float(self.decode_logits[i, preferred])))
            native[i] = splice.choice(preferred, self.decode_logits[i])
        return native


@torch.inference_mode()
def run(base, plan, role, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = role if role in study.ROLES else "math_forward"
    net, tok = study.load(base, base["models"][spec], device)
    target = base["targets"]["fenced"]
    shape = plan["shape"]["fresh"]
    params = {"batch": base["batch"], "physical_batch": base["batch"],
              "context": shape["context"], "max_prompt": shape["prompt_width"]}
    tap = []
    with ExitStack() as stack:
        stack.enter_context(decoder_layer_rope())
        if role not in study.ROLES:
            with ExitStack() as checkout:
                original = Checkpoint(checkout, base["models"]["math31"]).tensor("lm_head.weight")[target].to(device)
            if role == "opener_only":
                dec = temporal.TimedRowDecoder(net, net.lm_head.weight[target].clone(), original, target, None, **params)
            else:
                hook = net.lm_head.register_forward_pre_hook(lambda _, args: tap.append(args[0]))
                try:
                    dec = ConditionalDecoder(net, tok, target, original, role, tap, **params)
                finally:
                    hook.remove()
        else:
            dec = study.native_decoder(net, base, "fresh")
        input_panels = READ(ROWS)
        for view in plan["views"]:
            out = REPORT / f"{role}_{view}.json"
            if out.exists():
                rec = READ(out)
                verify(LOCK, rec["protocol_sha256"])
                verify(rec["raw"], rec["sha256"])
                continue
            cases = input_panels[view]
            records = []
            for i in range(0, len(cases), base["batch"]):
                packet = cases[i:i+base["batch"]]
                result = study.packet(dec, tok, packet, base, "fresh")
                indices = {q["id"]: ix for ix, q in enumerate(packet)}
                for q in result:
                    q["strict_format"] = strict.matching_format("fenced", tok.decode(q["tokens"], skip_special_tokens=False))
                    q["early_close"] = temporal.early_closure(tok, q)
                    if isinstance(dec, ConditionalDecoder):
                        ix = indices[q["id"]]
                        q["changes"], q["triggers"] = dec.changes[ix], dec.considered[ix]
                records.extend(result)
            raw = WORK / out.name
            SAVE(raw, records)
            write_json(out, {"protocol_sha256": sha(LOCK), "raw": str(raw), "sha256": sha(raw),
                             "checkpoint": base["models"][spec]["shards"]})
            print(role, view, "execution", sum(q["correct"] for q in records),
                  "joint", sum(q["strict_format"] and q["strict"] for q in records),
                  "early-close", sum(q["early_close"] for q in records), flush=True)


def score(plan):
    results, pins = {}, {}
    cases = READ(ROWS)
    ids = sorted(q["id"] for q in cases[plan["views"][0]])
    for role in plan["arms"]:
        results[role] = {}
        for view in plan["views"]:
            receipt = REPORT / f"{role}_{view}.json"
            if not receipt.exists():
                raise FileNotFoundError(receipt)
            rec = READ(receipt)
            verify(LOCK, rec["protocol_sha256"])
            verify(rec["raw"], rec["sha256"])
            packet = {q["id"]: q for q in READ(rec["raw"])}
            if set(ids) != packet.keys():
                raise ValueError(f"Incomplete pairing for {role}/{view}")
            results[role][view] = packet
            pins[str(receipt)] = sha(receipt)
    native = results["math_forward"]
    rng = np.random.default_rng(plan["seed"])
    draws = rng.integers(len(ids), size=(plan["draws"], len(ids)))
    table, summary = {}, {}
    for role, panels in results.items():
        table[role] = {}
        scores = []
        for view, cases in panels.items():
            base = native[view]
            counters = np.array([[a["requested_opening"], a["correct"], a["strict"], a["strict_format"],
                                  a["strict"] and a["strict_format"], a["early_close"]] for a in map(cases.get, ids)])
            entries = [cases[k] for k in ids]
            if role not in study.ROLES and any(a["tokens"][:1] != base[a["id"]]["tokens"][:1] for a in entries):
                raise ValueError(f"The continuation intervention changed native opening for {role}/{view}")
            scores.append(counters)
            table[role][view] = dict(zip(METRICS, map(int, counters.sum(0)), strict=True)) | {
                "triggers": sum(q.get("triggers", 0) for q in entries),
                "changed_choices": sum(len(q.get("changes", ())) for q in entries),
            }
        summary[role] = np.stack(scores).mean(0) * 100
    paired = {}
    for role in plan["arms"]:
        row = summary[role] - summary["math_forward"]
        ci = np.quantile(row[draws].mean(1), [.025, .975], axis=0)
        paired[role] = {metric: {"percentage_points": float(row[:, i].mean()), "ci95": ci[:, i].tolist()}
                        for i, metric in enumerate(METRICS)}
    write_json(REPORT/"comparison.json", {
        "protocol_sha256": sha(LOCK), "pins": pins, "counts": table, "paired_vs_math_forward": paired,
        "pairing_unit": "function with all four prompt instructions"})
    print(table, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", *ARMS))
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    base, plan = freeze()
    if args.action == "freeze":
        print(sha(LOCK), flush=True)
    elif args.action == "score":
        score(plan)
    else:
        lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            run(base, plan, args.action, args.gpu)
