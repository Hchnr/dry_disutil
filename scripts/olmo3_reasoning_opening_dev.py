"""Screen and intervene on the same teacher arithmetic opening across tasks."""

import argparse
import hashlib
from fractions import Fraction
from math import comb
from pathlib import Path
from random import Random

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import olmo3_causal_late_margin_fit as old
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = old.probe, old.probe.BASE
REPORT = BASE.REPORT / "reasoning_opening_transfer"
WORK = BASE.WORK / "reasoning_opening_transfer"
LOCK, CASES = REPORT / "development_protocol.json", WORK / "development_cases.json"
MATCH = REPORT / "admitted_protocol.json"
CAP, WIDTH, BATCH = 1536, 128, 8
ANSWER, REASON = 16533, 33413
SEED = 202612215809


def ordering(label):
    return hashlib.sha256(f"reasoning-opening-dev-v1/{label}".encode()).digest()


def questions():
    rng = Random(SEED)
    rows = {}
    for i in range(12):
        a, b, c = rng.sample(range(3, 17), 3)
        n, m = rng.randint(5, 10), rng.randint(3, 7)
        y = rng.randint(13, 32)
        cases = (
            ("affine", f"A jacket's price is raised by {a} percent and then reduced by {b} percent. The original price is {100*c} dollars. What is the final price in dollars?",
             c * Fraction((100 + a) * (100 - b), 100)),
            ("draws", f"A bag holds {a} red, {b} blue and {c} yellow beads. Two are drawn without replacement. Given that no yellow bead was drawn, what is the probability both are blue?",
             Fraction(comb(b, 2), comb(a + b, 2))),
            ("weighted-average", f"The mean score of {n} students is {y}. After adding {m} more students, the mean rises to {y+2}. What is the mean of the added group?",
             Fraction((n + m) * (y + 2) - n * y, m)),
            ("route", f"A bicycle covers the first {a*b} km at {a} km per hour and the next {c*b} km at {c} km per hour. What is its average speed over the whole route?",
             Fraction(a + c, 2)),
            ("counting", f"An exhibit offers {n} sculpture choices and {m} painting choices. Select three exhibits, at least one sculpture and at least one painting. How many subsets are possible?",
             comb(n, 1) * comb(m, 2) + comb(n, 2) * comb(m, 1)),
            ("recipe", f"A recipe mixes {a} cups of rice and {b} cups of beans. How many cups of rice must be added so that rice is three quarters of the resulting mixture?",
             3 * b - a),
            ("patterns", f"A row pattern has {a} tiles in its first row. Each succeeding row has {b} more tiles than the preceding row. How many tiles are in the first {n} rows?",
             n * a + b * (n - 1) * n // 2),
            ("geometry", f"A rectangular garden is {2*a+c} m by {2*b+c} m. It has a uniform {c} m wide border built outside it. What is the area of the border in square meters?",
             (2 * a + 3 * c) * (2 * b + 3 * c) - (2 * a + c) * (2 * b + c)),
            ("linear", f"A school sold {a+b} tickets, each either a {c}-dollar ticket or a {c+3}-dollar ticket, for a total of {c*(a+b)+3*b} dollars. How many more expensive tickets were sold?", b),
            ("work", f"One tap fills a tank in {a} hours and another fills it in {b} hours. Starting empty, both run together for one hour. Then the first tap works alone until full. How many total hours elapse?",
             a - Fraction(a, b)),
            ("threshold", f"A contest has {n*m} questions. A right answer gives {a} points and a wrong answer loses {b} points. All questions are answered. A player got {n} wrong answers. What score did the player get?",
             a * n * (m - 1) - b * n),
            ("sequence", f"The first three terms of a geometric sequence are {a}, {a*b}, and {a*b*b}. What is the fraction of the sum of these terms represented by the middle term?",
             Fraction(b, 1 + b + b*b)),
        )
        for name, question, gold in cases:
            if (name == "recipe" and gold < 0) or (name == "work" and gold <= 1):
                continue
            key = f"opening-dev/{name}/{i:02d}"
            rows[key] = {"id": key, "family": name, "question": question, "gold": str(gold),
                         "prompt": ("Solve the following math problem step by step. Give the exact final value "
                                    f"on a separate line headed Answer:.\n\n{question}\n")}
    return list(rows.values())


def freeze():
    if LOCK.exists():
        q = probe.fit_read(LOCK)
        for name, digest in q["pins"].items():
            verify(name, digest)
        verify(CASES, q["case_sha256"])
        return q
    past = probe.freeze()
    tokenizer = Tokenizer.from_file(str(Path(past["model"]["path"]) / "tokenizer.json"))
    if [tokenizer.decode([t]) for t in (ANSWER, REASON)] != ["Answer", "Okay"]:
        raise ValueError("The registered opening tokens are different")
    rows = sorted(questions(), key=lambda q: ordering(q["id"]))
    for row in rows:
        row["input_ids"] = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        if len(row["input_ids"]) > WIDTH or probe.safety.outside_scope(row["question"]):
            raise ValueError(f"Question scope or bucket failure {row['id']}")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    p = {"pins": {str(f): sha(f) for f in (Path(__file__), probe.LOCK, Path("src/drydistill/olmo_decode.py"),
                                             Path("src/drydistill/olmo_fixed_shape_decode.py"))},
         "case_sha256": sha(CASES), "n": len(rows), "models": {"mixed": past["model"], "anchor": past["teachers"]["anchor"]},
         "batch": BATCH, "prompt_width": WIDTH, "cap": CAP,
         "answer": ANSWER, "reason": REASON, "stops": past["stops"], "max_probe": 24, "per_family": 3,
         "scope": "New authored arithmetic only, no previous held result or prompt used for fitting. The two "
                  "opening tokens are predeclared from earlier exposed development. Pair same fixed native "
                  "physical B8 free generation and exactly one intervention at position zero.",
         "admission": "Original native Answer, actual math endpoint native Okay by >=.0625 versus Answer. "
                      "Archive class decisions before generation. Fit only if at least three one-action "
                      "wins spanning at least two authored arithmetic families, no more losses than wins, "
                      "and the actual teacher passes the same positives."}
    write_json(LOCK, p)
    return p


class OpeningDecoder(FixedShapeDecoder):
    def __init__(self, net, p, forced=None):
        self.forced = forced
        super().__init__(net, batch=p["batch"], context=p["cap"] + p["prompt_width"],
                         physical_batch=p["batch"], prompt_bucket=p["prompt_width"], max_prompt=p["prompt_width"])

    def prefill(self, seq, slots):
        logits = super().prefill(seq, slots)
        self.natural_starts = logits.argmax(-1).tolist()
        if self.forced is None:
            return logits
        updated = logits.clone()
        for i, ids in enumerate(seq):
            if tuple(ids) in self.forced:
                if self.natural_starts[i] != ANSWER:
                    raise ValueError("The unedited admitted start did not reproduce")
                updated[i, REASON] = torch.inf
        return updated


def chunks(rows, n):
    return (rows[i:i + n] for i in range(0, len(rows), n))


@torch.inference_mode()
def prefill(role, device):
    p = freeze()
    model = old.load(p["models"][role], device)
    rows = probe.fit_read(CASES)
    values = {}
    with decoder_layer_rope():
        decoder = OpeningDecoder(model, p)
        for group in chunks(rows, p["batch"]):
            logits = decoder.prefill([q["input_ids"] for q in group], list(range(len(group))))
            winner = logits.argmax(-1).tolist()
            margin = (logits[:, REASON].float() - logits[:, ANSWER].float()).tolist()
            for q, t, gap in zip(group, winner, margin, strict=True):
                values[q["id"]] = {"winner": t, "okay_minus_answer": gap}
    out = REPORT / f"{role}_opening.json"
    write_json(out, {"protocol_sha256": sha(LOCK), "rows": values})
    print(role, "prefill", len(rows), "Answer", sum(v["winner"] == ANSWER for v in values.values()),
          "Okay", sum(v["winner"] == REASON for v in values.values()), flush=True)


def admit():
    p = freeze()
    if MATCH.exists():
        q = probe.fit_read(MATCH)
        verify(LOCK, q["protocol_sha256"])
        for f, digest in q["pins"].items():
            verify(f, digest)
        return q
    roles = {}
    files = [REPORT / f"{r}_opening.json" for r in ("mixed", "anchor")]
    for name, file in zip(("mixed", "anchor"), files, strict=True):
        q = probe.fit_read(file)
        verify(LOCK, q["protocol_sha256"])
        roles[name] = q["rows"]
    admitted, eligible, counts = [], [], {}
    for q in probe.fit_read(CASES):
        i, family = q["id"], q["family"]
        a, b = roles["mixed"][i], roles["anchor"][i]
        if a["winner"] != ANSWER or b["winner"] != REASON or b["okay_minus_answer"] < .0625:
            continue
        eligible.append(i)
        if counts.get(family, 0) >= p["per_family"] or len(admitted) >= p["max_probe"]:
            continue
        admitted.append(i)
        counts[family] = counts.get(family, 0) + 1
    q = {"protocol_sha256": sha(LOCK), "pins": {str(f): sha(f) for f in files}, "eligible": eligible,
         "admitted": admitted, "family_counts": counts}
    write_json(MATCH, q)
    print("Native same-opening cases", len(eligible), "frozen for generation", len(admitted), counts, flush=True)
    return q


def selected():
    match = admit()
    wanted = set(match["admitted"])
    return [q for q in probe.fit_read(CASES) if q["id"] in wanted]


@torch.inference_mode()
def generate(net, tokenizer, p, rows, domain, forced=False):
    intervention = {tuple(row["input_ids"]) for row in rows} if forced else None
    with decoder_layer_rope():
        decoder = OpeningDecoder(net, p, forced=intervention)
        result = []
        for group in chunks(rows, p["batch"]):
            witness = BASE.common.WitnessTokenizer(tokenizer)
            jobs = [(r, r["input_ids"], p["cap"]) for r in group]
            for row, text, count, end in decoder.generate(jobs, p["stops"], witness, lambda *_: False):
                output = list(witness.ids)
                if len(output) != count or tokenizer.decode(output, skip_special_tokens=False) != text:
                    raise ValueError("Generated response witness mismatch")
                correct, detail = BASE.score(domain, row, text)
                result.append({"id": row["id"], "tokens": output, "finish": end, "strict": correct and end == "eos",
                               "correct": correct, "score": detail})
            print("completed group", len(result), len(rows), "forced", forced, flush=True)
    return result


def sample(role, device):
    p = freeze()
    rows = selected()
    if len(rows) < 4:
        raise ValueError("Too few repeated starts to run the frozen intervention")
    source = p["models"]["mixed" if role == "one_action" else role]
    model = old.load(source, device)
    tok = Tokenizer.from_file(str(Path(source["path"]) / "tokenizer.json"))
    out = generate(model, tok, p, rows, "math", forced=role == "one_action")
    path = WORK / f"{role}_development.json"
    probe.safety.reserved.write_private(path, {"rows": out})
    receipt = REPORT / f"{role}_development.json"
    write_json(receipt, {"match_sha256": sha(MATCH), "path": str(path), "sha256": sha(path),
                         "model": source, "strict": sum(r["strict"] for r in out)})


def statistics():
    q = admit()
    outputs = {}
    for role in ("mixed", "one_action", "anchor"):
        r = probe.fit_read(REPORT / f"{role}_development.json")
        verify(MATCH, r["match_sha256"])
        verify(r["path"], r["sha256"])
        outputs[role] = {v["id"]: v for v in probe.fit_read(r["path"])["rows"]}
        if set(outputs[role]) != set(q["admitted"]):
            raise ValueError("Every arm must generate the same cases")
    cases = {r["id"]: r for r in selected()}
    results = []
    for i in q["admitted"]:
        mixed, forced, anchor = [outputs[r][i] for r in ("mixed", "one_action", "anchor")]
        if [d["tokens"][0] for d in (mixed, forced, anchor)] != [ANSWER, REASON, REASON]:
            raise ValueError(f"The winning actions did not reproduce for {i}")
        results.append({"id": i, "family": cases[i]["family"], "mixed": mixed["strict"],
                        "one_action": forced["strict"], "anchor": anchor["strict"]})
    wins = [r for r in results if r["one_action"] and not r["mixed"]]
    losses = [r for r in results if r["mixed"] and not r["one_action"]]
    supported = [r for r in wins if r["anchor"]]
    passed = len(supported) >= 3 and len({r["family"] for r in supported}) >= 2 and len(losses) <= len(wins)
    result = {"match_sha256": sha(MATCH), "n": len(results), "wins": len(wins), "losses": len(losses),
              "supported": supported, "cases": results, "passed": passed}
    write_json(REPORT / "development_result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "admit", "prefill", "sample", "stats"))
    cli.add_argument("--role", choices=("mixed", "one_action", "anchor"))
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "admit":
        admit()
    elif args.action == "prefill":
        prefill(args.role, args.device)
    elif args.action == "sample":
        sample(args.role, args.device)
    else:
        statistics()
