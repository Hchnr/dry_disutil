"""Distinguish lexical code branches from reusable program decisions."""

import argparse
import fcntl
import random
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import olmo31_prefix_guard_confirmation as prior
from scripts.ifeval_run import sha, verify, write_json

REPLAY, OLD = prior.guard.REPLAY, prior.OLD
READ = prior.guard.READ
SAVE = OLD.linear.controls.panel.probe.safety.reserved.write_private
REPORT = REPLAY.REPORT / "lexical_code_branches"
WORK = REPLAY.WORK / "lexical_code_branches"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
GROUP = "code_completion"
ARMS = ("natural", "prefix", "anchor", "donor", "equiv_a", "equiv_b", "renamed_anchor", "renamed_donor")
ROLES = ("anchor", "code31")


def code_cases():
    rng = random.Random(619303)
    tasks = []
    rules = [
        ("signal_edges", "states", [False, True], "is True", lambda x: x is True, "x is True"),
        ("slot_edges", "slots", [0, 1], "equals 1", lambda x: x == 1, "x == 1"),
        ("green_edges", "swatches", ["g", "r", "b"], "equals the string 'g'", lambda x: x == "g", "x == 'g'"),
        ("warm_edges", "levels", [-2, 0, 1, 3], "is strictly positive", lambda x: x > 0, "x > 0"),
    ]
    for name, arg, states, text, active, pred in rules:
        examples = [[], [states[-1]], states[:], list(reversed(states))]
        examples += [[rng.choice(states) for _ in range(rng.randrange(1, 15))] for _ in range(28)]
        for end in (False, True):
            role = "end" if end else "start"
            body = (f"Return the zero-based {role} index of each maximal contiguous block of active values, "
                    f"in ascending order. A value is active when it {text}. An empty input gives an empty list.")
            wanted = []
            for items in examples:
                signal = [active(x) for x in items]
                extended = [False, *signal, False]
                wanted.append([i for i, v in enumerate(signal) if v and not extended[i + (2 if end else 0)]])
            span = "i == len(bits) - 1 or not bits[i+1]" if end else "i == 0 or not bits[i-1]"
            ref = f"bits = [{pred} for x in {arg}]\n    return [i for i, a in enumerate(bits) if a and ({span})]"
            tasks.append(("runs", name, arg, role, body, examples, wanted, ref))
    clauses = [
        ("step_span", "values", ["the next value equals the previous value plus 1",
                                "the next value equals the previous value minus 1"],
         ("b == a + 1", "b == a - 1"), (lambda a, b: b == a + 1, lambda a, b: b == a - 1)),
        ("jump_span", "gaps", ["the next value is exactly 2 larger than the previous value",
                                "the next value is at least 2 larger than the previous value"],
         ("b == a + 2", "b >= a + 2"), (lambda a, b: b == a + 2, lambda a, b: b >= a + 2)),
        ("slope_span", "readings", ["the next value is strictly larger than the previous value",
                                    "the next value is at least as large as the previous value"],
         ("b > a", "b >= a"), (lambda a, b: b > a, lambda a, b: b >= a)),
        ("twin_span", "marks", ["the next value equals the previous value",
                                "the next value differs from the previous value"],
         ("b == a", "b != a"), (lambda a, b: b == a, lambda a, b: b != a)),
    ]
    for name, arg, wording, expr, checks in clauses:
        examples = [[], [9], [0, 1, 2, 5], [6, 4, 2, 2], [1, 1, 1, 2, 2, 1], [-1, 0, 1, 2]]
        examples += [[rng.randrange(-4, 5) for _ in range(rng.randrange(1, 18))] for _ in range(26)]
        for j, relation in enumerate(wording):
            body = ("Return the longest contiguous segment length where each neighboring pair satisfies this rule: "
                    f"{relation}. A single element is length 1. Return 0 for empty input.")
            values = []
            for items in examples:
                best = max((v - u + 1 for v in range(len(items)) for u in range(v + 1)
                            if all(checks[j](items[k], items[k + 1]) for k in range(u, v))), default=0)
                values.append(best)
            ref = (f"best = span = int(bool({arg}))\n    for a, b in zip({arg}, {arg}[1:]):\n"
                   f"        span = span + 1 if {expr[j]} else 1\n        best = max(best, span)\n    return best")
            tasks.append(("length", name, arg, str(j), body, examples, values, ref))
    return tasks


def seeds(kind, arg):
    if kind == "length":
        a = f"    if not {arg}:\n        return 0\n    max"
        b = f"    if not {arg}:\n        return 0\n    best"
        return {"natural": "", "prefix": a, "anchor": a + "_len", "donor": a + "_length",
                "equiv_a": a + "_size", "equiv_b": a + "_count",
                "renamed_anchor": b + "_len", "renamed_donor": b + "_length"}
    a, b = "    start =", "    edges ="
    return {"natural": "", "prefix": a, "anchor": a + " ", "donor": a + " []\n",
            "equiv_a": a + " list()\n", "equiv_b": a + " [ ]\n",
            "renamed_anchor": b + " ", "renamed_donor": b + " []\n"}


def freeze():
    origin = prior.freeze()
    before = prior.guard.previous.REPORT / "prefix_guard/pair_guard/margin_floor/confirmation_code_sources.json"
    if LOCK.exists():
        plan = READ(LOCK)
        for file, digest in plan["pins"].items():
            verify(Path(file), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    specs = {k: origin["sources"][k] for k in ROLES}
    encoders = [Tokenizer.from_file(str(Path(m["path"]) / "tokenizer.json")) for m in specs.values()]
    base = encoders[0]
    rows = []
    for family, name, arg, role, text, values, want, answer in code_cases():
        prompt = f'def {name}({arg}):\n    """{text}"""\n'
        tests = [f"assert {name}({value!r}) == {target!r}" for value, target in zip(values, want, strict=True)]
        if check(prompt + "    " + answer, tests) != "pass":
            raise ValueError(f"Independent reference failed on {name}/{role}")
        prefix = base.encode(prompt, add_special_tokens=False).ids
        arms = {}
        for key, supplied in seeds(family, arg).items():
            seq = base.encode(supplied, add_special_tokens=False).ids
            if any(c.encode(prompt, add_special_tokens=False).ids != prefix
                   or c.encode(supplied, add_special_tokens=False).ids != seq for c in encoders):
                raise ValueError("Unequal forced token streams")
            if supplied and check(prompt + supplied, tests) == "pass":
                raise ValueError("A seeded prefix passes the full test suite")
            arms[key] = seq
        if (len(arms["anchor"]) != len(arms["donor"])
                or len(arms["renamed_anchor"]) != len(arms["renamed_donor"])):
            raise ValueError("The original two choices must contain the same count of tokens")
        rows.append({"id": f"{name}/{role}", "family": family, "pair": name, "variant": role, "task": "humaneval",
                     "question": prompt, "input_ids": prefix, "tests": tests, "arms": arms})
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    SAVE(CASES, rows)
    pins = (Path(__file__), prior.LOCK, before, Path("src/drydistill/olmo_prefix_splice.py"),
            Path("src/drydistill/code_test.py"))
    plan = {"pins": {str(p): sha(p) for p in pins}, "cases_sha256": sha(CASES), "sources": specs,
            "parameters": origin["parameters"], "batch": origin["batch"], "stops": origin["stops"],
            "limits": origin["limits"], "roles": ROLES, "arms": ARMS, "draws": 30000, "seed": 6193032026,
            "scope": "Eight independently coded paired families, with opposite Boolean boundary tasks and "
                     "related length predicates. Evaluate identical intuited code prefixes plus equal-length "
                     "original Math/Code actions, alternative equivalent spellings and matched variable rename. "
                     "The full scaffold is forced by decode, with the same physical B8 and stop. Measure "
                     "natural entry separately. Candidates are assessed jointly on both versions; no outputs "
                     "are used for selecting spellings, tasks, calling convention, prefix or cutoff."}
    write_json(LOCK, plan)
    print("Freeze", sha(LOCK), len(rows), flush=True)
    return plan


@dataclass
class ForcedSeed:
    seed: tuple
    index: int = 0
    applied: list[int] = field(default_factory=list)
    margins: list[float] = field(default_factory=list)
    first_agreed: bool = True

    def choice(self, winner, logits):
        if self.index < len(self.seed):
            actual = self.seed[self.index]
            self.index += 1
            self.applied.append(actual)
            self.margins.append(float(logits[actual].float() - logits[winner].float()))
            return actual
        return winner


@torch.inference_mode()
def run(plan, role, device):
    provenance = plan["sources"][role]
    path = Path(provenance["path"])
    for file, digest in provenance["shards"].items():
        verify(path / file, digest)
    net = OLD.BASE.common.load_model(path, device)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = READ(CASES)
    width = (max(len(q["input_ids"]) for q in rows) + 63) // 64 * 64
    budget = (width + plan["limits"][GROUP] + 127) // 128 * 128
    b = plan["batch"]
    runtime = WORK / role
    runtime.mkdir(exist_ok=True, mode=0o700)
    report = REPORT / role
    report.mkdir(exist_ok=True)
    with decoder_layer_rope():
        decoder = SpliceDecoder(net, batch=b, physical_batch=b, context=budget, max_prompt=width)
        for arm in plan["arms"]:
            raw, meta = runtime / (arm + ".json"), report / (arm + ".json")
            if meta.exists():
                receipt = READ(meta)
                verify(LOCK, receipt["protocol_sha256"])
                verify(raw, receipt["raw_sha256"])
                if receipt["checkpoint"] != provenance:
                    raise ValueError("Wrong lexical model provenance")
                continue
            marker = lambda row, dose, foil, chosen=arm: ForcedSeed(tuple(row["case"]["arms"][chosen]))
            with patch.object(REPLAY, "make_splice", marker):
                result = REPLAY.release(decoder, tok, [{"case": q} for q in rows], GROUP, plan)
            for q in rows:
                entry = result[q["id"]]
                if entry["applied"] != q["arms"][arm] or entry["tokens"][:len(entry["applied"])] != entry["applied"]:
                    raise ValueError("The seed did not reach natural continuation")
            SAVE(raw, result)
            write_json(meta, {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw),
                              "checkpoint": provenance, "passes": sum(x["correct"] for x in result.values())})
            print(role, arm, sum(x["correct"] for x in result.values()), "/", len(rows), flush=True)


def report(plan):
    rows = READ(CASES)
    outcome, evidence = {}, {}
    for role in plan["roles"]:
        by_arm = {}
        for arm in plan["arms"]:
            src = REPORT / role / (arm + ".json")
            receipt = READ(src)
            verify(LOCK, receipt["protocol_sha256"])
            verify(Path(receipt["raw"]), receipt["raw_sha256"])
            evidence[str(src)] = sha(src)
            by_arm[arm] = READ(Path(receipt["raw"]))
        family_stats = {}
        for family in ("runs", "length"):
            q = [r for r in rows if r["family"] == family]
            values = {a: np.array([v[r["id"]]["correct"] for r in q], dtype=int).reshape(-1, 2)
                      for a, v in by_arm.items()}
            contrasts = {}
            rng = np.random.default_rng(plan["seed"])
            index = rng.integers(0, len(q) // 2, size=(plan["draws"], len(q) // 2))
            for a, b in (("donor", "anchor"), ("renamed_donor", "renamed_anchor"),
                         ("equiv_a", "donor"), ("equiv_b", "donor"), ("prefix", "natural")):
                diff = (values[a] - values[b]).mean(1)
                contrasts[f"{a}_vs_{b}"] = {"point_pp": 100 * diff.mean(),
                                             "paired_ci95_pp": np.quantile(100 * diff[index].mean(1), [.025, .975]).tolist()}
            family_stats[family] = {"by_arm": {a: {"passed_prompts": int(v.sum()),
                                                    "both_semantics_pass": int(v.all(1).sum())}
                                                for a, v in values.items()}, "contrasts": contrasts}
        outcome[role] = family_stats
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "evidence": evidence, "family": outcome})
    for role, families in outcome.items():
        for family, record in families.items():
            print(role, family, record["by_arm"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "report", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for a in args.actions:
        if a == "freeze":
            print(sha(LOCK), flush=True)
        elif a == "report":
            report(p)
        else:
            with (OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                run(p, a, device)
