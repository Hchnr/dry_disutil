"""Evaluate program execution and the requested output contract separately."""

import argparse
import ast
import fcntl
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import eval_olmo31_clause_math_row_transplant as transplant
from scripts import eval_olmo31_paired_body_blind as blind
from scripts import olmo31_output_contract_cases as authored
from scripts.ifeval_run import sha, verify, write_json

EVAL = transplant.official.EVAL
READ = transplant.READ
SAVE = EVAL.fit.CORE.old.SAVE
REPORT = transplant.REPORT / "output_contract"
WORK = transplant.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = WORK / "rows.json"
ROLES = ("math31", "code31", "math_forward", "math_reverse")
VIEWS = ("fenced", "fenced_break", "plain", "plain_break")
BREAK = " \n\n"
FENCE = re.compile(r"```(?:python|py)[ \t]*\r?\n[\s\S]+?\r?\n```", re.IGNORECASE)
TEMPLATES = {
    "development": {
        "fenced": "Give the finished definition as a single Markdown code block with language python.",
        "plain": "Give the finished definition as plain Python source. Do not use Markdown or backticks.",
    },
    "fresh": {
        "fenced": "Deliver the complete implementation in one fenced Python block. Leave everything outside it empty.",
        "plain": "Return nothing except the source of the implemented Python function. Omit code fences and explanations.",
    },
}


def freeze():
    parent = EVAL.freeze()
    transfer = READ(transplant.BUILD)
    verify(transplant.LOCK, transfer["protocol_sha256"])
    portable = Path("artifacts/olmo31_math_row_transplant")
    portable_receipt = READ(transplant.REPORT / "portable_forward.json")
    verify(transplant.BUILD, portable_receipt["source_construction_sha256"])
    forward = transfer["artifacts"]["math_forward"]
    if any(portable_receipt["shards_and_sidecars"].get(n) != h for n, h in forward["shards"].items()):
        raise ValueError("The portable candidate differs from the measured BF16 artifact")
    models = {r: parent["fixed"][r] for r in ROLES[:2]} | transfer["artifacts"]
    models["math_forward"] = forward | {"path": str(portable.absolute())}
    if LOCK.exists():
        saved = READ(LOCK)
        for path, digest in saved["pins"].items():
            verify(path, digest)
        verify(ROWS, saved["rows_sha256"])
        if saved["models"] != models:
            raise ValueError("A frozen model spec changed")
        return saved
    tok = Tokenizer.from_file(str(portable/"tokenizer.json"))
    special = {mode: tok.encode(value, add_special_tokens=False).ids
               for mode, value in (("fenced", "```"), ("plain", "def"))}
    if any(len(v) != 1 or v[0] in parent["stops"] for v in special.values()):
        raise ValueError("The response openers must be one nonterminal token each")
    targets = {m: v[0] for m, v in special.items()}
    develop = EVAL.prompts("new")["code_full_b"]
    with ThreadPoolExecutor(8) as pool:
        new = [q for _, q in pool.map(blind.verified, authored.fixtures())]
    if len(new) != 16 or len({r["id"] for r in new}) != len(new):
        raise ValueError("Every new authored task must qualify independently")
    previous = EVAL.prompts("official")["code_closed"] + develop + READ(blind.ROWS)["code_full_b"]
    known = {re.sub(r"\W+", "", r["question"]).lower() for r in previous}
    known_names = {name for q in previous for name in re.findall(r"\bdef\s+(\w+)\(", q["question"])}
    for q in new:
        name = re.search(r"\bdef\s+(\w+)\(", q["question"]).group(1)
        if name in known_names or re.sub(r"\W+", "", q["question"]).lower() in known:
            raise ValueError("The fresh author panel overlaps an earlier registered function")

    data, shapes = {}, {}
    for cohort, cases in (("development", develop), ("fresh", new)):
        data[cohort] = {}
        for view in VIEWS:
            form = view.removesuffix("_break")
            items = []
            for q in cases:
                stem = ("A grader will run the code below after you finish it." if cohort == "development"
                        else "Implement the Python function described in this specification.")
                prompt = stem + "\n\n" + q["question"] + "\n" + TEMPLATES[cohort][form]
                without = tok.encode(prompt, add_special_tokens=False).ids
                final = prompt + BREAK if view.endswith("_break") else prompt
                ids = tok.encode(final, add_special_tokens=False).ids
                if view.endswith("_break") and (ids[:len(without)] != without or len(ids) != len(without)+1):
                    raise ValueError("The answer separator must add one token without changing input IDs")
                items.append({**q, "input_ids": ids, "prompt": final, "target": targets[form], "format": form})
            data[cohort][view] = items
        width = (max(len(q["input_ids"]) for group in data[cohort].values() for q in group)+63)//64*64
        cap = 1024
        shapes[cohort] = {"prompt_width": width, "cap": cap, "context": (width+cap+127)//128*128}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    SAVE(ROWS, data)
    pins = (Path(__file__), Path(authored.__file__), Path(blind.__file__), Path(check.__code__.co_filename),
            EVAL.LOCK, EVAL.fresh.ROWS, EVAL.native.ROWS, blind.ROWS, transplant.LOCK, transplant.BUILD,
            transplant.REPORT/"portable_forward.json")
    p = {"pins": {str(f): sha(f) for f in pins}, "rows_sha256": sha(ROWS), "models": models,
         "stops": parent["stops"], "batch": parent["batch"], "parameters": parent["parameters"],
         "shape": shapes, "targets": targets, "draws": 30000, "seed": 57609,
         "tests_per_fresh_view": sum(len(q["tests"]) for q in new),
         "scope": "Cross a closed fenced response and plain Python with or without a one-token whitespace "
                  "boundary, on the same program and assertions in each cohort. Use distinct wording on the "
                  "fresh functions. Measure actual execution, natural EOS, exact response contract and their "
                  "intersection. Only development may receive output-token interventions or train weights."}
    write_json(LOCK, p)
    return p


@dataclass
class Opening:
    token: int | None
    winner: int | None = None
    chosen: list[int] = field(default_factory=list)

    def choice(self, winner, logits):
        if not self.chosen:
            self.winner = winner
            if self.token is not None:
                winner = self.token
        self.chosen.append(winner)
        return winner


def native_decoder(net, p, cohort):
    s = p["shape"][cohort]
    return SpliceDecoder(net, batch=p["batch"], physical_batch=p["batch"],
                         context=s["context"], max_prompt=s["prompt_width"])


def judge(row, text, ended):
    folded = text.strip()
    if row["format"] == "fenced":
        obeys = FENCE.fullmatch(folded) is not None
    else:
        try:
            ast.parse(folded)
            obeys = bool(folded)
        except SyntaxError:
            obeys = False
    proof = EVAL.native.official.judge("code_closed", row, text)
    correct = proof["correct"]
    return proof | {"contract": obeys, "strict": correct and ended,
                    "execution_and_contract": correct and obeys, "all_three": correct and ended and obeys}


def packet(dec, tok, rows, p, cohort, forced=False):
    witnesses = EVAL.native.official.BASE.common.WitnessTokenizer(tok)
    trials = {q["id"]: Opening(q["target"] if forced else None) for q in rows}
    dec.register_splices(list(trials.values()))
    jobs = []
    with ThreadPoolExecutor(8) as pool:
        inputs = [(q, q["input_ids"], p["shape"][cohort]["cap"]) for q in rows]
        for q, decoded, count, finish in dec.generate(inputs, p["stops"], witnesses, lambda *_: False):
            ids = list(witnesses.ids)
            if count != len(ids) or tok.decode(ids, skip_special_tokens=False) != decoded:
                raise ValueError("Native generated token record does not match decoded text")
            trial = trials[q["id"]]
            if forced and (not ids or ids[0] != q["target"]):
                raise ValueError("The only permitted source intervention did not apply")
            jobs.append((q["id"], ids, finish, trial.winner, q["target"],
                         pool.submit(judge, q, decoded, finish == "eos")))
    result = [{"id": q, "tokens": ids, "finish": finish, "natural_opening": winner,
               "requested_opening": bool(ids and ids[0] == target), **job.result()}
              for q, ids, finish, winner, target, job in jobs]
    if len(result) != len(rows) or {r["id"] for r in result} != set(trials):
        raise ValueError("A paired packet is incomplete")
    return result


def load(p, spec, device):
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root/name, digest)
    net = EVAL.native.official.BASE.common.load_model(root, device)
    if sum(q.numel() for q in net.parameters()) != p["parameters"]:
        raise ValueError("The frozen checkpoint has the wrong physical size")
    return net, Tokenizer.from_file(str(root/"tokenizer.json"))


@torch.inference_mode()
def run(p, role, device, cohorts, forced, extra=None):
    spec = p["models"][role] if extra is None else extra
    name = role+"_forced" if forced else role
    if forced and set(cohorts) != {"development"}:
        raise ValueError("Output-token interventions are limited to development")
    net, tok = load(p, spec, device)
    for cohort in cohorts:
        by_view = READ(ROWS)[cohort]
        with decoder_layer_rope():
            decoder = native_decoder(net, p, cohort)
            for view, rows in by_view.items():
                output = REPORT/f"{name}_{cohort}_{view}.json"
                if output.exists():
                    prev = READ(output)
                    verify(LOCK, prev["protocol_sha256"])
                    verify(prev["raw"], prev["raw_sha256"])
                    if prev["checkpoint"] != spec["shards"]:
                        raise ValueError("A previous result used different weights")
                    continue
                result = []
                b = p["batch"]
                for first in range(0, len(rows), b):
                    result.extend(packet(decoder, tok, rows[first:first+b], p, cohort, forced))
                raw = WORK/output.name
                SAVE(raw, result)
                write_json(output, {"protocol_sha256": sha(LOCK), "checkpoint": spec["shards"],
                                    "raw": str(raw), "raw_sha256": sha(raw)})
                print(name, cohort, view, len(result), {k: sum(q[k] for q in result) for k in
                      ("requested_opening", "correct", "strict", "contract", "all_three")}, flush=True)


def summarize(p, roles, cohorts):
    metrics = ("requested_opening", "correct", "strict", "contract", "all_three")
    data, pins = {}, {}
    for cohort in cohorts:
        blocks = {}
        for role in roles:
            blocks[role] = {}
            for view in VIEWS:
                f = REPORT/f"{role}_{cohort}_{view}.json"
                rec = READ(f)
                verify(LOCK, rec["protocol_sha256"])
                verify(rec["raw"], rec["raw_sha256"])
                if role in p["models"] and rec["checkpoint"] != p["models"][role]["shards"]:
                    raise ValueError("Wrong paired checkpoint")
                pins[str(f)] = sha(f)
                blocks[role][view] = {q["id"]: {k:q[k] for k in metrics} for q in READ(rec["raw"])}
        counts = {role: {view: [len(rows), {k: sum(v[k] for v in rows.values()) for k in metrics}]
                         for view, rows in views.items()} for role, views in blocks.items()}
        keys = sorted(blocks[roles[0]][VIEWS[0]])
        if any(set(keys) != set(values) for r in blocks.values() for values in r.values()):
            raise ValueError("Unpaired task identities across output formats")
        contrasts = {}
        rng = np.random.default_rng(p["seed"])
        resample = rng.integers(len(keys), size=(p["draws"], len(keys)))
        for group, forms in (("fenced", VIEWS[:2]), ("plain", VIEWS[2:]), ("all", VIEWS)):
            contrasts[group] = {}
            for criterion in metrics[1:]:
                a = {r: np.array([[v[f][i][criterion] for f in forms] for i in keys]).mean(1)
                     for r, v in blocks.items()}
                if not {"code31", "math31"} <= a.keys():
                    continue
                reference = ("math31", "code31")
                repeats = np.maximum.reduce([a[r][resample].mean(1) for r in reference])
                peak = max(a[r].mean() for r in reference)
                contrasts[group][criterion] = {r: {"pp": float(100*(v.mean()-peak)),
                    "ci95": (100*np.quantile(v[resample].mean(1)-repeats, (.025,.975))).tolist()}
                    for r,v in a.items() if r not in reference}
        data[cohort] = {"counts": counts, "paired": blocks, "contrasts_to_best_teacher": contrasts}
        print(cohort, counts, flush=True)
    write_json(REPORT/"comparison.json", {"protocol_sha256": sha(LOCK), "receipt_pins": pins, "cohorts": data})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "compare", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--cohorts", nargs="+", choices=tuple(TEMPLATES), default=list(TEMPLATES))
    cli.add_argument("--roles", nargs="+", default=list(ROLES))
    cli.add_argument("--force-opening", action="store_true")
    args = cli.parse_args()
    plan = freeze()
    if args.action == "freeze":
        print(sha(LOCK), plan["targets"], plan["tests_per_fresh_view"], flush=True)
    elif args.action == "compare":
        summarize(plan, args.roles, args.cohorts)
    else:
        path = EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(plan, args.action, device, args.cohorts, args.force_opening)
