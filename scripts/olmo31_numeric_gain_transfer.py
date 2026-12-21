"""Transfer lexical math margins using only the final RMS gain of stock Code 3.1."""

import argparse
import csv
import json
import re
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from compression_nll import load_checkpoint
from drydistill.fusion_export import Weights
from drydistill.generation import prompt
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_execution_delta_restore as evaluation
from scripts import olmo_code_execution_forks as ops
from scripts import olmo_math_code_middle_transport as archives
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.report_math_code_channel_formal import paired


REPORT = REPORTS / "olmo31_numeric_gain_transfer"
PLAN = REPORT / "plan.json"
CACHE = Path("/tmp/dry_disutil_20261218/olmo31_numeric_gain_transfer")
RAW = Path("results/ifeval_fusion/olmo31_numeric_gain_transfer")
WIKI = Path("data/eval/wiki_train.jsonl")
ROLES = ("code31", "math31", "restore", "uniform")
KEY = "model.norm.weight"
SEED = 20261219
PROGRAMS = (
    ("flat_diagonal_weave(rows)", "Collect entries at even row-plus-column index from ragged integer rows, preserving row order.", "[v for i,r in enumerate(rows) for j,v in enumerate(r) if (i+j)%2==0]", ("[[8,1,4],[],[5,2],[7]]", [8,4,5]), ("[[],[1,9]]", [9]), ("[]", [])),
    ("positive_gap_merge(a,b)", "In sorted order, return the positive differences between successive distinct integers in the union of the two lists.", "[y-x for x,y in zip(sorted(set(a+b)),sorted(set(a+b))[1:])]", ("[2,6,2],[4,6,7]", [2,2,1]), ("[],[3]", []), ("[-5,2],[-3]", [2,5])),
    ("zero_crossing_groups(xs)", "Count contiguous nonzero groups containing at least one positive and one negative number. A zero separates two groups.", "sum(any(x>0 for x in t) and any(x<0 for x in t) for k,g in __import__('itertools').groupby(xs,key=bool) if k for t in [list(g)])", ("[-2,3,0,5,6,0,-7,8]", 2), ("[]", 0), ("[0,-1,-2,0]", 0)),
    ("reverse_middle_lengths(words,k)", "Return the words with length at least k in reverse input order, each replaced by its length.", "[len(w) for w in reversed(words) if len(w)>=k]", ("['abc','z','wxyz'],2", [4,3]), ("[],0", []), ("['','aa'],0", [2,0])),
    ("first_odd_pair_total(xs)", "Return the sum of the first adjacent pair with an odd sum, or None if no pair qualifies.", "next((x+y for x,y in zip(xs,xs[1:]) if (x+y)%2),None)", ("[4,2,5,7]", 7), ("[1,3,5]", None), ("[-2,-3]", -5)),
    ("columns_even_counts(rows)", "Return the even-value count for every column of a ragged integer matrix, skipping missing entries.", "[sum(i<len(r) and r[i]%2==0 for r in rows) for i in range(max(map(len,rows),default=0))]", ("[[2,5],[4],[7,8,0]]", [2,1,1]), ("[[],[]]", []), ("[[3,5]]", [0,0])),
    ("counts_at_last_positions(xs)", "For each distinct integer in the order of its last occurrence, return its frequency in the original list.", "[xs.count(x) for i,x in enumerate(xs) if x not in xs[i+1:]]", ("[2,8,2,3,8,3,8]", [2,2,3]), ("[]", []), ("[4,4,4]", [3])),
    ("increasing_common_indexes(a,b)", "Return the zero-based positions where equal values occur in both lists and exceed the preceding value in both lists. Position zero is excluded.", "[i for i in range(1,min(len(a),len(b))) if a[i]==b[i] and a[i]>max(a[i-1],b[i-1])]", ("[1,3,4,2],[4,3,4,2]", [2]), ("[],[]", []), ("[0,2,4],[0,2]", [1])),
    ("last_half_multiples(values,k)", "Return the sum of values divisible by positive k from indices floor(len(values)/2) onward.", "sum(v for v in values[len(values)//2:] if v%k==0)", ("[9,3,-3,4,6],3", 3), ("[],1", 0), ("[5],5", 5)),
    ("balanced_sandwich_count(values)", "Count contiguous triples where the outer values are equal and the middle value differs.", "sum(a==c and a!=b for a,b,c in zip(values,values[1:],values[2:]))", ("[5,1,5,5,2,5]", 2), ("[2,2,2]", 0), ("[]", 0)),
    ("subtract_ordered_labels(labels,changes)", "Remove the earliest surviving occurrence of each change label in the given order. Return remaining labels in their original order.", "__import__('functools').reduce(lambda a,x:a[:a.index(x)]+a[a.index(x)+1:] if x in a else a,changes,labels)", ("['x','y','x','z'],['x','q']", ["y","x","z"]), ("['a','a'],['a','a','a']", []), ("[],['a']", [])),
    ("min_bucket_ids(pairs)", "Return the keys whose minimum value is even, sorted by key. Each pair is an integer key and integer value.", "[k for k in sorted({key for key,v in pairs}) if min(v for key,v in pairs if key==k)%2==0]", ("[(3,8),(1,4),(3,7),(0,-8)]", [0,1]), ("[]", []), ("[(9,2),(9,-3)]", [])),
    ("clamped_corner_prefix(values,limit)", "Return every nonempty prefix sum clamped between minus limit and limit inclusive, with a nonnegative limit.", "[max(-limit,min(limit,sum(values[:j]))) for j in range(1,len(values)+1)]", ("[4,7,-20,4],6", [4,6,-6,-5]), ("[5,-4],0", [0,0]), ("[],2", [])),
    ("vowel_run_edges(text)", "Return the first and last zero-based position of each maximal run of adjacent English vowels, ignoring case.", "[(a,b-1) for a,b in zip([0]+[i for i in range(1,len(text)) if (text[i].lower() in 'aeiou')!=(text[i-1].lower() in 'aeiou')],[i for i in range(1,len(text)) if (text[i].lower() in 'aeiou')!=(text[i-1].lower() in 'aeiou')]+[len(text)]) if a<b and text[a].lower() in 'aeiou']", ("'AErtIoPua'", [(0,1),(4,5),(7,8)]), ("'sky'", []), ("'o'", [(0,0)])),
    ("vertical_token_differences(rows)", "Sum absolute differences between vertically adjacent cells in the same column. Ignore a column for a pair of rows when either cell is missing.", "sum(abs(a-b) for x,y in zip(rows,rows[1:]) for a,b in zip(x,y))", ("[[1,9],[4],[8,2]]", 7), ("[]", 0), ("[[1],[],[2]]", 0)),
    ("shared_negative_suffix(a,b)", "Return the number of places from the end where both lists have a negative value, stopping at the first nonnegative or unmatched position.", "next((i for i,(x,y) in enumerate(zip(reversed(a),reversed(b))) if x>=0 or y>=0),min(len(a),len(b)))", ("[5,-1,-2],[-5,0,-3,-4]", 2), ("[],[-1]", 0), ("[0],[-2]", 0)),
)


def read(p):
    return json.loads(Path(p).read_bytes())


def checked():
    plan = read(PLAN)
    for path, expected in plan["files"].items():
        verify(Path(path), expected)
    return plan


def pick_positions(values, n):
    return [values[i] for i in np.linspace(0, len(values) - 1, min(n, len(values)), dtype=int)]


def freeze():
    if PLAN.exists():
        return checked()
    history, inputs, settings = archives.sources()
    settings = settings | {"batch_size": 16}
    tokenizer = Tokenizer.from_file(settings["tokenizer"])
    numeric = [i for i in range(tokenizer.get_vocab_size()) if re.fullmatch(r"[0-9]{1,3}", tokenizer.decode([i]).strip())]
    digits = set(numeric)
    gold, guard = {}, {}
    for origin, case, c, m in history:
        row = case["row"]
        question = pools.diag.words(row["question"])
        ids = case["input"]
        if row["task"] == "gsm_diag" and m["correct"] and m["finish"] == "eos" and not c["raw_correct"]:
            overt = m["generated"]
            indexes = [j for j in range(16, len(overt) - 24) if overt[j] in digits]
            if len(indexes) >= 4:
                chosen = pick_positions(indexes, 16)
                gold.setdefault(question, {"id": row["id"], "question": row["question"], "origin": origin,
                    "ids": ids + overt, "positions": [len(ids) + j - 1 for j in chosen], "gold": [overt[j] for j in chosen]})
        elif row["task"] == "mbpp_diag" and c["correct"] and c["finish"] != "length":
            overt = c["generated"]
            guard.setdefault(question, {"id": row["id"], "question": row["question"], "origin": origin,
                "ids": ids + overt, "positions": pick_positions(list(range(len(ids) - 1, len(ids) + len(overt) - 1)), 12)})
    group = {k: sorted(v.values(), key=lambda r: archives.hash_key(f"numericgain-{k}", r["id"]))
             for k, v in (("math", gold), ("code", guard))}
    if len(group["math"]) < 9 or len(group["code"]) < 18:
        raise ValueError("Insufficient archival strict mathematical successes or executable protection")
    wiki = []
    with WIKI.open() as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: archives.hash_key("numericgain-wiki", r["id"]))
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:128]
        if len(ids) == 128:
            wiki.append({"id": row["id"], "ids": ids, "positions": pick_positions(list(range(8, 127)), 16)})
        if len(wiki) == 3:
            break
    if len(wiki) != 3:
        raise ValueError("Expected three general-text protection sequences")
    blocked, old = pools.banned_rows()
    locks = sorted(REPORTS.glob("*/plan.json"))
    for path in locks:
        blocked.extend(pools.row_fields(read(path)))
    blocked.extend(r["question"] for groups in group.values() for r in groups)
    reference = pools.take("numericgain-new-programs", ops.authored(PROGRAMS, "numericgain-blind"), 16, blocked, check_ref=True)
    blocked.extend(r["question"] for r in reference)
    arithmetic = pools.take("numericgain-new-arithmetic", pools.train_rows(), 24, blocked)
    holdout = []
    other = Tokenizer.from_file(str(evaluation.folder("math31") / "tokenizer.json"))
    for row in reference + arithmetic:
        text, limit = prompt(row, settings)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if ids != other.encode(text, add_special_tokens=False).ids:
            raise ValueError("Math teacher uses different lexical IDs for a blind task")
        holdout.append({"row": row, "ids": ids, "limit": 1024 if row["task"] == "gsm_diag" else limit})
    files = (Path(__file__), Path(archives.__file__), Path(evaluation.__file__), Path(pools.__file__), Path(ops.__file__),
             Path(settings["tokenizer"]), Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/olmo_decode.py"), WIKI, *old, *locks, *inputs)
    plan = {"files": {str(p): sha(p) for p in set(files)}, "settings": settings, "parameters": 7_298_011_136,
            "bootstrap": [10_000, SEED], "digits": numeric, "blind": holdout,
            "fit": {"math": group["math"][:6], "code": group["code"][:12], "wiki": wiki[:2]},
            "probe": {"math": group["math"][6:9], "code": group["code"][12:18], "wiki": wiki[2:]},
            "construction": "Fit only model.norm.weight. Math states are body decimal tokens of verified correct EOS Math3.1 trajectories where Code3.1 raw answer is wrong. At those same fixed contexts require Code's top alternative decimal token to beat the gold and Math to prefer the gold by >.05 logits. Target the gap shift capped at 2.0. Exclude first 16 and last 24 continuation tokens. Orthogonally preserve exact top-1/top-2 margin features from correct Code programs and WikiText train. Fit dual ridge .05, norm cap .32 and max coordinate magnitude .020.",
            "control": "Use same hidden inputs, numeric token pairs and guard projection. Reassign the target magnitudes with a fixed random permutation, then match actual total BF16 dose within .5 percent.",
            "admission": "Fixed-prompt strict explicit correct+EOS math and execution code macro, positive paired 95% lower bound vs within-resample best teacher, positive point against same-dose control, and no program count loss versus Code3.1. Confirm only after fresh blind scores."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, plan)
    print("frozen", sha(PLAN), len(holdout), flush=True)
    return plan


def load(role):
    folder = evaluation.folder(role)
    source = Weights(folder)
    for name, digest in source.source["weights"].items():
        verify(folder / name, digest)
    return load_checkpoint(folder, "cuda:5")


def capture(model, entries):
    states = []
    with olmo_layer_rope(model):
        for case in entries:
            def take(_module, args):
                states.append(args[0][0, case["positions"]].float())
            handle = model.model.norm.register_forward_pre_hook(take)
            try:
                x = torch.tensor([case["ids"]], device=model.device)
                h = model.model(x, use_cache=False).last_hidden_state[0, case["positions"]]
            finally:
                handle.remove()
            u = states.pop()
            u = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + model.model.norm.variance_epsilon)
            yield case, u, model.lm_head(h).float()


def norm_control(w, delta, target):
    lo, hi = 0., 4.
    for _ in range(25):
        mid = (lo + hi) / 2
        dose = float(((w + mid * delta).bfloat16().float() - w).square().sum(dtype=torch.float64))
        if dose < target:
            lo = mid
        else:
            hi = mid
    candidates = [(w + a * delta).bfloat16() for a in (lo, hi)]
    energies = [float((a.float() - w).square().sum(dtype=torch.float64)) for a in candidates]
    index = min(range(2), key=lambda i: abs(energies[i] - target))
    if abs(energies[index] / target - 1) > .005:
        raise ValueError("Control RMS gain missed the locked actual BF16 dose tolerance")
    return candidates[index], energies[index]


@torch.inference_mode()
def fit():
    p = checked()
    model = load("math31")
    teachers = {which: {case["id"]: y for case, _, y in capture(model, p[which]["math"])} for which in ("fit", "probe")}
    del model
    torch.cuda.empty_cache()
    model = load("code31")
    gain, head = model.model.norm.weight.float(), model.lm_head.weight
    math, others, event_log = {}, {}, {}
    digit = torch.tensor(p["digits"], device=model.device)
    for phase in ("fit", "probe"):
        rows = []
        for case, u, student in capture(model, p[phase]["math"]):
            teacher = teachers[phase][case["id"]]
            i, a = torch.arange(len(u), device=model.device), torch.tensor(case["gold"], device=model.device)
            top = digit[student.index_select(1, digit).topk(2, dim=-1).indices]
            b = torch.where(top[:, 0] == a, top[:, 1], top[:, 0])
            strong = teacher[i, a] - teacher[i, b]
            weak = student[i, a] - student[i, b]
            chosen = (strong > .05) & (weak < 0)
            rows.append((u[chosen], a[chosen], b[chosen], (strong - weak)[chosen].clamp_max(2), weak[chosen]))
            event_log.setdefault(phase, {})[case["id"]] = {"support": int(chosen.sum()), "proposed": len(i)}
        math[phase] = tuple(torch.cat(a) for a in zip(*rows, strict=True))
        for domain in ("code", "wiki"):
            records = list(capture(model, p[phase][domain]))
            u = torch.cat([s for _, s, _ in records])
            logits = torch.cat([y for _, _, y in records])
            levels, ids = logits.topk(2)
            others[phase, domain] = (u, ids[:, 0], ids[:, 1], levels[:, 0] - levels[:, 1])
    if min(len(math["fit"][0]), len(math["probe"][0])) < 8:
        write_json(REPORT / "fit.json", {"constructible": False, "plan_sha256": sha(PLAN), "events": event_log})
        raise ValueError("Fewer than eight confirmed teacher numeric-margin positions in fit or probe")

    def design(u, a, b):
        return u * (head[a].float() - head[b].float())

    g = ops.row_basis(torch.cat([design(*others["fit", d][:3]) for d in ("code", "wiki")]))
    u, a, b, y, _ = math["fit"]
    x = ops.project(design(u, a, b), g)
    gram = x @ x.T
    gram.diagonal().add_(.05 * gram.diagonal().mean())
    permutation = torch.randperm(len(y), generator=torch.Generator().manual_seed(SEED), device="cpu").to(y.device)
    weight = {}
    for role, target in (("restore", y), ("uniform", y[permutation])):
        d = x.T @ torch.linalg.solve(gram, target)
        if role == "restore":
            d = d * min(1., .32 / float(d.norm()), .02 / float(d.abs().max()))
            fixed = (gain + d).bfloat16()
            dose = float((fixed.float() - gain).square().sum(dtype=torch.float64))
            if not dose:
                raise ValueError("The trained gain produced no physical BF16 change")
        else:
            d = d * .32 / float(d.norm())
            fixed, dose = norm_control(gain, d, weight["restore"][1])
        weight[role] = (fixed, dose)
    readout = {}
    for role, (weight_value, dose) in {"code31": (gain.bfloat16(), 0.), **weight}.items():
        entries = {}
        for phase in ("fit", "probe"):
            for domain in ("math", "code", "wiki"):
                u, a, b, base = (*math[phase][:3], math[phase][-1]) if domain == "math" else others[phase, domain]
                logits = model.lm_head((u * weight_value.float()).bfloat16()).float()
                i = torch.arange(len(u), device=u.device)
                correction = logits[i, a] - logits[i, b] - base
                entries[f"{phase}_{domain}"] = {"n": len(u), "mean_margin_shift": float(correction.mean()),
                    "rms_margin_shift": float(correction.square().mean().sqrt()), "max_decrease": float(-correction.min()),
                    "changed_pair_winners": int(((base + correction > 0) != (base > 0)).sum())}
        readout[role] = {"actual_bf16_squared_movement": dose, "changed_gains": int((weight_value.float()!=gain).sum()), "stages": entries}
        if role != "code31":
            CACHE.mkdir(parents=True, exist_ok=True)
            torch.save(weight_value.cpu(), CACHE / f"{role}.pt")
            readout[role]["tensor_sha256"] = sha(CACHE / f"{role}.pt")
    cost = {phase:{domain:sum(len(r["ids"]) for r in cases) for domain,cases in p[phase].items()} for phase in ("fit","probe")}
    write_json(REPORT / "fit.json", {"plan_sha256": sha(PLAN), "constructible": True, "events": event_log,
        "captured_input_tokens": cost, "guards_rank": len(g), "new_teacher_generation": 0, "backward": 0, "readout": readout})
    print("fixed-context effects", readout, flush=True)


def export():
    p, fitted = checked(), read(REPORT / "fit.json")
    verify(PLAN, fitted["plan_sha256"])
    src = evaluation.folder("code31")
    catalog = Weights(src)
    with ExitStack() as stack:
        readers = {n: stack.enter_context(safe_open(src / n, framework="pt", device="cpu")) for n in catalog.source["weights"]}
        initial = {k: readers[n].get_tensor(k) for k, n in catalog.mapping.items()}
        if sum(t.numel() for t in initial.values()) != p["parameters"]:
            raise ValueError("Unexpected stock Code3.1 parameter inventory")
        for role in ROLES[2:]:
            directory = CACHE / role
            directory.mkdir(parents=True, exist_ok=True)
            for filename in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                shutil.copy2(src / filename, directory / filename)
            file = CACHE / f"{role}.pt"
            verify(file, fitted["readout"][role]["tensor_sha256"])
            weights = initial | {KEY: torch.load(file, weights_only=True, map_location="cpu")}
            target = directory / "model.safetensors"
            save_file(weights, target, metadata={"format": "pt"})
            with safe_open(target, framework="pt", device="cpu") as disk:
                if any(not torch.equal(disk.get_tensor(k).view(torch.int16), v.view(torch.int16)) for k, v in weights.items()):
                    raise ValueError("A physical checkpoint tensor changed during serialization")
            write_json(REPORT / f"{role}.json", {"plan_sha256": sha(PLAN), "fit_sha256": sha(REPORT / "fit.json"),
                "weights_sha256": sha(target), "parameters": p["parameters"], "tensor_count": len(weights), "edited_tensor": KEY})
            print("export", role, sha(REPORT / f"{role}.json"), flush=True)


def run(role):
    p = checked()
    with patch.multiple(evaluation, LOCK=PLAN, WORK=RAW, REPORT=REPORT, ART=CACHE, freeze=lambda: p):
        evaluation.run("blind", role, "cuda:5")


def score():
    p = checked()
    target = ROLES.index("restore")
    with patch.multiple(evaluation, LOCK=PLAN, WORK=RAW, REPORT=REPORT, ART=CACHE, freeze=lambda: p):
        raw = {role: evaluation.checked_rows("blind", role) for role in ROLES}
    ids = {t: [r["row"]["id"] for r in p["blind"] if r["row"]["task"] == t] for t in ("gsm_diag", "mbpp_diag")}
    if any(set(x) != set(ids["gsm_diag"] + ids["mbpp_diag"]) for x in raw.values()):
        raise ValueError("Incomplete blind scores")

    def metric(row, strict):
        return int(row["explicit_correct"] and row["finish"] == "eos") if strict and row["task"]=="gsm_diag" else int(row["correct"])

    report = {}
    for phase in ("strict_eos", "raw"):
        values = {d: np.asarray([[metric(rows[k], phase == "strict_eos") for k in keys] for rows in raw.values()],dtype=float)
                  for d, keys in ids.items()}
        points, bootstrap_points = bootstrap(values, *p["bootstrap"])
        s, b = points["specialty"], bootstrap_points["specialty"]
        report[phase] = {"counts": {k:dict(zip(ROLES, map(int,v.sum(1)),strict=True)) for k,v in values.items()},
                         "means": dict(zip(ROLES, s.tolist(), strict=True)),
                         "vs_best_teacher": paired(s[target]-s[:2].max(),b[target]-b[:2].max(0)),
                         "vs_control": paired(s[target]-s[-1],b[target]-b[-1])}
    strict = report["strict_eos"]
    admitted = (strict["vs_best_teacher"]["paired_95_pp"][0]>0 and strict["vs_control"]["estimate_pp"]>0
                and strict["counts"]["mbpp_diag"]["restore"]>=strict["counts"]["mbpp_diag"]["code31"])
    with (REPORT / "per_item.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "id", *(f"{r}_{k}" for r in ROLES for k in ("raw", "strict", "finish", "new_tokens"))])
        for task, keys in ids.items():
            for key in keys:
                writer.writerow([task, key, *(z for group in raw.values() for row in [group[key]]
                    for z in (metric(row,False),metric(row,True),row["finish"],row["total_new"]))])
    write_json(REPORT / "scores.json", {"plan_sha256": sha(PLAN), "admitted": admitted, "metrics": report,
        "raw_sha256": {r:sha(RAW / f"blind_{r}.json") for r in ROLES}, "per_item_sha256": sha(REPORT/"per_item.csv")})
    print("scores", report, admitted, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","fit","export","blind","score"))
    parser.add_argument("--role", choices=ROLES)
    args = parser.parse_args()
    if args.action == "blind" and args.role:
        run(args.role)
    elif args.action != "blind":
        {"freeze": freeze, "fit": fit, "export": export, "score": score}[args.action]()
    else:
        parser.error("blind requires --role")
