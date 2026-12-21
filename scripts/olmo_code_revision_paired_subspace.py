"""Constrain one donor down-projection direction with native cross-version wins."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import prompt
from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision_diagnostic as diag
from scripts import math_counterfactual_protocol as native
from scripts import screen_olmo_code_revision_disjoint as prior
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json


REPORT = REPORTS / "olmo_code_revision_paired_subspace"
WORK = Path("results/ifeval_fusion/olmo_code_revision_paired_subspace")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_code_revision_paired_subspace")
PLAN = REPORT / "plan.json"
FIT = REPORT / "fit.json"
PROJECTION = "model.layers.31.mlp.down_proj.weight"
MODELS = {"new": Path("data/models/olmo-code31"), "old": Path("data/models/olmo-code"),
          "repair": CACHE / "repair", "control": CACHE / "control"}
ROLE_NAMES = tuple(MODELS)
SEED = 20261219
GUARD_PROGRAMS = (
    ("wet_tiles(a)", "Given a list of heights, `wet_tiles` counts positions strictly taller than the position immediately before them. A list shorter than two has count zero.", "sum(b>a0 for a0,b in zip(a,a[1:]))", ("[1,3,3,4]",2),("[3,2,1]",0),("[-3,-2,1]",2)),
    ("letter_pairs(s)", "Have `letter_pairs` return the adjacent two-character pieces of s, as an ordered list including overlaps.", "[s[i:i+2] for i in range(len(s)-1)]", ("'abc'",["ab","bc"]),("'x'",[]),("'aaa'",["aa","aa"])),
    ("first_cold(xs,t)", "Define `first_cold` to locate the first zero-based index with reading no higher than t. If no such reading occurs return -1.", "next((i for i,x in enumerate(xs) if x<=t),-1)", ("[8,5,3],5",1),("[7,9],2",-1),("[1,2],1",0)),
    ("twice_left(xs)", "`twice_left` must return a new list replacing every element at an even zero-based index by twice its value. Keep the odd-index values.", "[x*2 if i%2==0 else x for i,x in enumerate(xs)]", ("[2,3,4]",[4,3,8]),("[]",[]),("[-1,2,-3]",[-2,2,-6])),
    ("clip_word(s,n)", "Implement `clip_word` for a nonnegative n. Remove exactly n characters from each end of s, returning empty if they would overlap.", "s[n:len(s)-n]", ("'abcd',1","bc"),("'ab',2",""),("'hey',0","hey")),
    ("switches(flags)", "In `switches`, count transitions between unequal consecutive booleans. The first item contributes zero transitions.", "sum(a!=b for a,b in zip(flags,flags[1:]))", ("[True,False,False,True]",2),("[True]",0),("[False,True,False]",2)),
    ("discounted(prices,b)", "`discounted` must add each price less its fixed discount b, with every individual discounted price floored at zero.", "sum(max(p-b,0) for p in prices)", ("[4,7,10],6",5),("[7,4],9",0),("[],2",0)),
    ("reflect_edges(s)", "Build `reflect_edges` which preserves the interior of a string while swapping only the first and last characters. Keep shorter strings unchanged.", "s[-1]+s[1:-1]+s[0] if len(s)>1 else s", ("'wxyz'","zxyw"),("'a'","a"),("'ab'","ba")),
    ("tally_pairs(a,b)", "Return from `tally_pairs` how often matching indices of lists a and b contain equal values. Stop at the shorter list.", "sum(x==y for x,y in zip(a,b))", ("[2,3,9],[2,8,9]",2),("[],[1]",0),("[1,2,3],[1]",1)),
    ("reverse_sign(xs)", "`reverse_sign` should return a new list in reverse order with each integer negated.", "[-x for x in xs[::-1]]", ("[1,-2,4]",[-4,2,-1]),("[]",[]),("[0]",[0])),
    ("skip_marks(s)", "Have `skip_marks` remove all literal hash characters and keep other characters in their original order.", "s.replace('#','')", ("'a##b#'","ab"),("'###'",""),("'a b'","a b")),
    ("pair_sums(xs)", "`pair_sums` outputs list sums of consecutive nonoverlapping pairs, starting at the first item and ignoring an unpaired final item.", "[xs[i]+xs[i+1] for i in range(0,len(xs)-1,2)]", ("[1,2,3,4,9]",[3,7]),("[8]",[]),("[4,-4]",[0])),
)

BLIND_PROGRAMS = (
    ("band_count(xs,lo,hi)", "In `band_count`, count integers strictly between lo and hi. Endpoints are excluded.", "sum(lo<x<hi for x in xs)", ("[1,2,3,4,2],1,4",3),("[4],4,5",0),("[],0,4",0)),
    ("front_zeros(xs)", "Make `front_zeros` return the number of consecutive zero integers beginning at the start of xs. Ignore zeros after a nonzero.", "next((i for i,x in enumerate(xs) if x!=0),len(xs))", ("[0,0,3,0]",2),("[0,0]",2),("[1,0]",0)),
    ("choose_words(words,n)", "`choose_words` keeps only strings of length n and returns them in their original order with repeated input entries retained.", "[w for w in words if len(w)==n]", ("['aa','z','aa','cc'],2",["aa","aa","cc"]),("['','h'],0",[""]),("['x'],4",[])),
    ("pack_counts(xs)", "Have `pack_counts` build an ordinary dictionary from each integer in xs to the number of times it occurs.", "{x:xs.count(x) for x in xs}", ("[2,3,2]",{2:2,3:1}),("[]",{}),("[-1,-1,0]",{-1:2,0:1})),
    ("end_product(xs)", "Define `end_product` to multiply the first and last integers in a nonempty list. For an empty list use 1.", "xs[0]*xs[-1] if xs else 1", ("[3,2,7]",21),("[-3]",9),("[]",1)),
    ("min_jumps(xs)", "`min_jumps` must return the smallest absolute difference between any pair of neighboring numbers, with result zero when there are fewer than two numbers.", "min((abs(a-b) for a,b in zip(xs,xs[1:])),default=0)", ("[1,7,4,5]",1),("[3,-2]",5),("[]",0)),
    ("wrap_letter(s,n)", "`wrap_letter` rotates a string to the right by n characters, wrapping over its length. The empty string stays empty.", "s[-(n%len(s)):]+s[:-(n%len(s))] if s and n%len(s) else s", ("'abcd',1","dabc"),("'abc',6","abc"),("'',1","")),
    ("consecutive_double(xs)", "Return whether there are neighbors x followed by 2*x. Use the exact input ordering.", "any(b==2*a for a,b in zip(xs,xs[1:]))", ("[1,3,6]",True),("[4,2,9]",False),("[0,0]",True)),
    ("join_odd(ws)", "Given a list of strings, `join_odd` joins strings at odd zero-based indices in order, with colon separators.", "':'.join(ws[1::2])", ("['x','a','y','c']","a:c"),("['q']",""),("['','b','a']","b")),
    ("range_equal(a,b)", "In `range_equal` decide whether two nonempty lists of integers have equal range, where range is maximum minus minimum.", "max(a)-min(a)==max(b)-min(b)", ("[1,5],[4,8,5]",True),("[1],[2,3]",False),("[3],[7]",True)),
    ("flat_rows(rows)", "`flat_rows` takes a list of possibly empty inner lists. Concatenate the rows in order into a new flat list.", "[x for row in rows for x in row]", ("[[1,2],[],[3]]",[1,2,3]),("[]",[]),("[[],[0]]",[0])),
    ("between_sign(xs)", "Implement `between_sign` to count all neighboring pairs with strictly opposite signs. A zero has neither sign.", "sum(a*b<0 for a,b in zip(xs,xs[1:]))", ("[-1,2,0,-2,1]",2),("[1,3,8]",0),("[-3,1,-2]",2)),
    ("quota_left(needs,full)", "Return a list of remaining quantities after consuming integer `full` from every requested amount, with every result clamped to zero.", "[max(0,x-full) for x in needs]", ("[5,1,4],3",[2,0,1]),("[],5",[]),("[2,5],0",[2,5])),
    ("dedup_edges(s)", "`dedup_edges` compresses runs of an identical character to one instance, without changing any other ordering.", "''.join(x for i,x in enumerate(s) if i==0 or x!=s[i-1])", ("'aaabbac'","abac"),("''",""),("'abab'","abab")),
    ("subtract_sizes(names)", "`subtract_sizes` returns zero for an empty list of strings. Otherwise subtract the shortest string length from the longest.", "max(map(len,names))-min(map(len,names)) if names else 0", ("['a','abc','xy']",2),("['abc']",0),("[]",0)),
    ("both_have_first(a,b)", "Define `both_have_first` on two lists. Return true exactly when both are nonempty and the first element of a also appears somewhere in b.", "bool(a and b and a[0] in b)", ("[1,4],[3,1]",True),("[],[1]",False),("[8],[3]",False)),
    ("numeric_twin(s)", "`numeric_twin` accepts a string containing decimal digits only. Produce a string with each digit doubled in place as a character, preserving leading zeros.", "''.join(c+c for c in s)", ("'042'","004422"),("''",""),("'5'","55")),
    ("rising_rows(rows)", "In `rising_rows`, count nonempty inner lists whose last item is strictly greater than their first item.", "sum(bool(r) and r[-1]>r[0] for r in rows)", ("[[1,2],[],[5,4],[1,3]]",2),("[[1],[2,2]]",0),("[[0,1],[-2,-1]]",2)),
    ("filter_prefix(words,p)", "`filter_prefix` returns a new list of the strings that start with substring p. Use case-sensitive matching and preserve order.", "[w for w in words if w.startswith(p)]", ("['at','Ant','a','ate'],'at'",["at","ate"]),("['b','a'],''",["b","a"]),("['test'],'T'",[])),
)


def read(path):
    return json.loads(path.read_text())


def manifest(role):
    return MODELS[role] / ("source.json" if role in ("new", "old") else "fusion.json")


def registered():
    plan = read(PLAN)
    for path, digest in plan["files"].items():
        verify(Path(path), digest)
    return plan


def authored(items, split):
    for signature, question, expression, *pairs in items:
        name = signature.split("(")[0]
        yield {"id": f"code-revision-{split}-{name}", "task": "mbpp_diag", "question": question,
               "tests": [f"assert {name}({args}) == {expected!r}" for args,expected in pairs],
               "reference": f"def {signature}:\n    return {expression}\n", "code_source": "authored"}


def freeze():
    if PLAN.exists():
        return registered()
    questions, checked_files = pools.banned_rows()
    known = [prior.CONCURRENT_LOCK, prior.LOCK, Path("reports/delta_geometry/math_fusion_code_readout/signed_protocol.json"),
             Path("reports/delta_geometry/tf_opd_code31_reference/plan.json"),
             Path("reports/delta_geometry/math500_teacher_complementarity/plan.json"),
             Path("reports/delta_geometry/math_delta_gsm1k/plan.json"),
             Path("reports/delta_geometry/math_revision_trajectory/protocol.json"),
             Path("reports/delta_geometry/math_qk_verified_transfer_selection.json")]
    for path in known:
        questions.extend(pools.row_fields(read(path)))
    # Task-specific deterministic order. No previously observed output determines a sampled question.
    math_gsm = pools.take("code-revision-paired-gsm-train", pools.train_rows(), 28, questions)
    blocked = questions + [x["question"] for x in math_gsm]
    math_svamp = pools.take("code-revision-paired-svamp-trace", pools.svamp_rows(), 28, blocked)
    blocked += [x["question"] for x in math_svamp]
    siblings = {prior.code_index(x["row"]) for v in read(prior.CONCURRENT_LOCK)["cohorts"].values()
                for x in v if x["row"]["task"] == "mbpp_diag"}

    def code_pool():
        return (x for x in pools.mbpp_rows(601, 974, "train") if prior.code_index(x) not in siblings)

    guard = pools.take("code-revision-paired-code-trace", authored(GUARD_PROGRAMS, "guard"), 12, blocked, check_ref=True)
    blocked += [x["question"] for x in guard]
    blind_math = pools.take("code-revision-paired-svamp-blind", pools.svamp_rows(), 36, blocked)
    blocked += [x["question"] for x in blind_math]
    official = [r | {"code_source": "MBPP train reserve"} for r in
                pools.take("code-revision-paired-code-blind", code_pool(), 5, blocked, check_ref=True)]
    blocked += [x["question"] for x in official]
    blind_code = official + pools.take("code-revision-paired-authored-blind", authored(BLIND_PROGRAMS, "blind"),
                                       19, blocked, check_ref=True)
    vocab = MODELS["new"] / "tokenizer.json"
    if sha(vocab) != sha(MODELS["old"] / "tokenizer.json"):
        raise ValueError("The two Code versions no longer have identical tokenizer files")
    cfg = read(diag.LOCK)["archived_code_settings"]["config"] | {"tokenizer": str(vocab)}
    tokenizer = Tokenizer.from_file(str(vocab))

    def pack(items):
        result = []
        for x in items:
            text, limit = prompt(x, cfg)
            result.append({"row": x, "input": tokenizer.encode(text, add_special_tokens=False).ids, "limit": limit})
        return result

    files = [Path(__file__), Path(native.__file__), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/generation.py"),
             Path("src/drydistill/code_test.py"), Path("src/drydistill/generation_report.py"),
             diag.LOCK, manifest("old"), manifest("new"), vocab, pools.prior.TRAIN, pools.SVAMP,
             pools.source_math.old_mbpp.CORPUS, *known, *checked_files]
    result = {"files": {str(p): sha(p) for p in files}, "settings": cfg, "math_trace": pack(math_gsm + math_svamp),
              "code_trace": pack(guard), "blind": pack(blind_math + blind_code), "max_positive": 4, "max_guard_code": 6,
              "max_frobenius": 0.30, "rank": 1, "projection": PROJECTION, "seed": SEED,
              "fit": "Take first at most four old-Code correctly ended EOS / new-Code wrong or capped cases by frozen order. Per case score first divergent old next token and last correct old EOS. Project onto exact protected null against code trajectories, early old prefixes and terminal states of the failing new trajectories. In that support choose the rank-one donor right subspace with maximal first-order old token margin gain, averaging branch and EOS equally. Cap dose, no amplification over full donor direction. At matched BF16 dose replace input direction with a seeded orthogonal vector in the same guard nullspace, preserving output direction.",
              "admit": "Beat both full teachers and the matched control in raw macro on blind. Keep Code3.1 math completed and code executions. Raw macro paired 95 percent lower endpoint versus Code3.1 must exceed zero."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, result)
    print(sha(PLAN), {k: len(result[k]) for k in ("math_trace", "code_trace", "blind")}, flush=True)
    return result


def raw_file(stage, role):
    return WORK / f"{stage}_{role}.json"


def load(role, device="cuda:5"):
    path = MODELS[role]
    weights = Weights(path).source["weights"] if role in ("new", "old") else read(manifest(role))["shards"]
    for name, digest in weights.items():
        verify(path / name, digest)
    torch.set_num_threads(6)
    torch.cuda.set_device(device)
    m, info = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
        attn_implementation="sdpa", device_map={"": device}, dtype=torch.bfloat16, output_loading_info=True)
    if any(info.get(k) for k in ("mismatched_keys", "missing_keys", "unexpected_keys", "error_msgs")) or sum(
        x.numel() for x in m.parameters()) != prior.TOTAL:
        raise ValueError("Native same-size strict load failed")
    return m.eval()


@torch.inference_mode()
def generate(role, stage):
    plan = registered()
    cases = plan["blind"] if stage == "blind" else plan["math_trace"] + (plan["code_trace"] if role == "new" else [])
    output = raw_file(stage, role)
    if output.exists():
        raise FileExistsError(output)
    WORK.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(plan["settings"]["tokenizer"])
    m = load(role)
    start = time.perf_counter()
    rows, preflight = native.generate(m, cases, tokenizer, plan["settings"])
    if not all(preflight["top1"]):
        raise ValueError("Native cache verification failed")
    write_json(output, {"plan_sha256": sha(PLAN), "manifest_sha256": sha(manifest(role)), "rows": rows,
                       "preflight": preflight, "shared_gpu_seconds": time.perf_counter() - start})
    print(stage, role, len(rows), sha(output), flush=True)


def records(role, stage, cases):
    path = raw_file(stage, role)
    raw = read(path)
    verify(PLAN, raw["plan_sha256"])
    verify(manifest(role), raw["manifest_sha256"])
    rows = {x["id"]: x for x in raw["rows"]}
    if len(rows) != len(raw["rows"]) or set(rows) != {x["row"]["id"] for x in cases}:
        raise ValueError("Trajectory item IDs differ")
    return rows


def pick(plan):
    old_data = records("old", "trace", plan["math_trace"])
    new_data = records("new", "trace", plan["math_trace"] + plan["code_trace"])
    positives, good_math = [], []
    for c in plan["math_trace"]:
        key = c["row"]["id"]
        a, b = old_data[key], new_data[key]
        if a["correct"] and a["finish"] == "eos" and (not b["correct"] or b["finish"] == "length"):
            positives.append((c, a, b))
        if b["correct"] and b["finish"] == "eos":
            good_math.append((c, b))
    code_guards = [(x, new_data[x["row"]["id"]]) for x in plan["code_trace"]
                   if new_data[x["row"]["id"]]["correct"]]
    print("eligible native old wins", len(positives), "Code3.1 code guards", len(code_guards), flush=True)
    return positives[:plan["max_positive"]], code_guards[:plan["max_guard_code"]], good_math[:4]


def events(positives, protected_code, protected_math, eos):
    targets, guards = [], []
    for case, old, new in positives:
        name = case["row"]["id"]
        a, b = old["generated"], new["generated"]
        shared = next((j for j, (x,y) in enumerate(zip(a,b)) if x != y), min(len(a), len(b)))
        if shared < len(a):
            targets.append((name, "branch", case["input"] + a[:shared], a[shared]))
        targets.append((name, "old_correct_eos", case["input"] + a, eos))
        if len(a) > 32 and len(a) - 32 != shared:
            guards.append((name, "old_partial", case["input"] + a[:-32]))
        guards.extend((name, "new_failed", case["input"] + b[:j]) for j in sorted({max(0,len(b)-8),len(b)}) if j != shared)
    for (case, item), kind in [(x, "program") for x in protected_code] + [(x, "new_correct_math") for x in protected_math]:
        n = len(item["generated"])
        positions = sorted(set(np.linspace(0, n, 8 if kind == "program" else 4, dtype=int).tolist()))
        guards.extend((case["row"]["id"], kind, case["input"] + item["generated"][:j]) for j in positions)
    return targets, guards


@torch.no_grad()
def replay(model, seqs, compute_logits):
    layer = model.model.layers[-1]
    cache = {}
    results = []

    def before(key):
        def hook(_module, args):
            cache[key] = args[0][0, -1].float().clone()
        return hook

    with ExitStack() as stack:
        stack.enter_context(olmo_layer_rope(model))
        for module, label in ((layer.mlp, "residual"), (layer.mlp.down_proj, "g"),
                              (layer.post_feedforward_layernorm, "z")):
            stack.callback(module.register_forward_pre_hook(before(label)).remove)
        for seq in seqs:
            out = model.model(torch.tensor([seq], device=model.device), use_cache=False).last_hidden_state[0, -1]
            results.append(cache.copy() | ({"logits": model.lm_head(out).float()} if compute_logits else {}))
    return results


def margin_derivative(model, selected, desired):
    observed = selected["logits"].clone()
    observed[desired] = -torch.inf
    competing = int(observed.argmax())
    post = model.model.layers[-1].post_feedforward_layernorm
    end = model.model.norm
    readout = (model.lm_head.weight[desired].float() - model.lm_head.weight[competing].float()).detach()
    z = selected["z"].detach().requires_grad_()

    def rms(x, block):
        return x * torch.rsqrt(x.square().mean() + block.variance_epsilon) * block.weight.float().detach()

    margin = readout @ rms(selected["residual"] + rms(z, post), end)
    grad = torch.autograd.grad(margin, z)[0].detach()
    return grad, competing, float(selected["logits"][desired] - selected["logits"][competing])


def fit_vectors(model, states, goals, guards, donor, plan):
    def basis(rows):
        _, s, vh = torch.linalg.svd(rows, full_matrices=False)
        return vh[s > s[0] * 1e-5].T

    G = torch.stack([r["g"] for r in guards])
    Z = basis(G)

    def remove(x):
        return x - (x @ Z) @ Z.T

    cleaned = remove(torch.stack([r["g"] for r in states]))
    if cleaned.norm() <= 1e-6:
        raise ValueError("All native positive states lie in the code protection span")
    S = basis(cleaned)
    derivative = [margin_derivative(model, row, goal[3]) for row, goal in zip(states,goals,strict=True)]
    D = donor @ S
    groups = {kind: sum(x[1] == kind for x in goals) for _, kind, _, _ in goals}
    F = torch.stack([value / groups[goal[1]] for (value, _, _), goal in zip(derivative,goals,strict=True)])
    interaction = (F @ D).T @ (cleaned @ S)
    eig, vectors = torch.linalg.eigh((interaction + interaction.T) / 2)
    v = S @ vectors[:, -1]
    u = donor @ v
    random = torch.randn(len(v), generator=torch.Generator().manual_seed(plan["seed"])).to(v.device)
    control = remove(random)
    control = control - (control @ v) * v
    control = control / control.norm()
    return u, v, control, derivative, {"guard_rank": Z.shape[1], "positive_rank": S.shape[1],
        "maximum_linearized_margin_change": float(eig[-1]), "target_guard_dot_max": float((G @ v).abs().max()),
        "control_guard_dot_max": float((G @ control).abs().max())}


def physical(before, update, scale):
    rounded = (before.float() + scale * update).bfloat16()
    return rounded, float((rounded.float() - before.float()).square().sum(dtype=torch.float64))


def matched(before, update, target):
    lo, hi = 0., 1.
    while physical(before, update, hi)[1] < target:
        hi *= 2
    best = (None, 0., float("inf"))
    for _ in range(26):
        scale = (lo + hi) / 2
        w, energy = physical(before, update, scale)
        if abs(energy - target) < abs(best[2] - target):
            best = w, scale, energy
        if energy < target:
            lo = scale
        else:
            hi = scale
    return best


def fit():
    plan = registered()
    if FIT.exists():
        raise FileExistsError(FIT)
    positives, code, other = pick(plan)
    if not positives or len(code) < 3:
        raise ValueError("Insufficient native old-only wins or Code3.1 execution-positive guards")
    goals, protected = events(positives, code, other, plan["settings"]["stops"][0])
    model = load("new")
    model.requires_grad_(False)
    position = model.model.layers[-1].mlp.down_proj.weight
    before = position.detach().clone()
    states = replay(model, [g[2] for g in goals], True)
    guard_states = replay(model, [g[2] for g in protected], True)
    old = Weights(MODELS["old"])
    leaf = old.mapping[PROJECTION]
    verify(old.path / leaf, old.source["weights"][leaf])
    donor = old.tensor(PROJECTION, model.device).float() - before.float()
    u, v, randomized, derivative, diagnostic = fit_vectors(model, states, goals, guard_states, donor, plan)
    if float(u.norm()) == 0.0:
        raise ValueError("Old Code has no nonzero update projected onto the selected support")
    patch_scale = min(1., plan["max_frobenius"] / float(u.norm()))
    patched, energy = physical(before, u[:, None] * v, patch_scale)
    control, control_scale, control_energy = matched(before, u[:, None] * randomized, energy)
    if energy == 0 or abs(control_energy / energy - 1) > .001:
        raise ValueError("Cannot physically match the two BF16 perturbations")
    CACHE.mkdir(parents=True, exist_ok=True)
    summary = {}
    for role, w, a, e in (("repair", patched, patch_scale, energy), ("control", control, control_scale, control_energy)):
        with torch.no_grad():
            position.copy_(w)
        after = replay(model, [g[2] for g in goals], True)
        after_guard = replay(model, [g[2] for g in protected], True)
        guard_diffs = [float((x["logits"] - y["logits"]).abs().max()) for x,y in zip(after_guard,guard_states,strict=True)]
        path = CACHE / f"{role}_down.safetensors"
        save_file({PROJECTION: w.cpu()}, path)
        summary[role] = {"storage_sha256": sha(path), "scale": a, "squared_displacement": e,
            "coordinates_changed": int((w != before).sum()), "max_guard_logit_change": max(guard_diffs),
            "changed_guard_top1": sum(int(x["logits"].argmax()) != int(y["logits"].argmax()) for x,y in zip(after_guard,guard_states,strict=True)),
            "positions": [{"id": goal[0], "kind": goal[1], "prefix_tokens": len(goal[2]), "old_token": goal[3],
                "pre_edit_margin": base, "post_edit_margin_fixed_competitor": float(row["logits"][goal[3]] - row["logits"][other]),
                "old_token_now_top1": int(row["logits"].argmax()) == goal[3]}
                for goal, row, (_,other,base) in zip(goals, after, derivative, strict=True)]}
    write_json(FIT, {"plan_sha256": sha(PLAN), "positive_ids": [a["row"]["id"] for a, _, _ in positives],
        "positive_teacher_outcomes": [{"id": c["row"]["id"], "old": [a["correct"],a["finish"],len(a["generated"])],
            "new": [b["correct"],b["finish"],len(b["generated"])]} for c,a,b in positives],
        "guard_code_ids": [x["row"]["id"] for x, _ in code], "guard_positions": len(protected),
        "target_positions": len(goals), "replay_tokens_per_full_pass": sum(len(x[2]) for x in goals+protected),
        "trace_sha256": {role: sha(raw_file("trace", role)) for role in ("old","new")},
        "diagnostic": diagnostic, "actual_edits": summary})
    print(sha(FIT), diagnostic, {k: v["squared_displacement"] for k,v in summary.items()}, flush=True)


def export():
    plan = registered()
    data = read(FIT)
    verify(PLAN, data["plan_sha256"])
    for role,digest in data["trace_sha256"].items():
        verify(raw_file("trace",role),digest)
    base = Weights(MODELS["new"])
    torch.set_num_threads(6)
    for role in ("repair", "control"):
        target = MODELS[role]
        target.mkdir(parents=True, exist_ok=True)
        source = CACHE / f"{role}_down.safetensors"
        verify(source,data["actual_edits"][role]["storage_sha256"])
        record = {"method": role, "fit_sha256": sha(FIT), "plan_sha256": sha(PLAN), "shards": {},
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
            "projection": PROJECTION, "actual_squared_displacement": data["actual_edits"][role]["squared_displacement"],
            "teacher_manifest_sha256": sha(manifest("new"))}
        with safe_open(source, framework="pt", device="cpu") as edit:
            for name,digest in base.source["weights"].items():
                old = base.path / name
                verify(old,digest)
                with safe_open(old, framework="pt", device="cpu") as handle:
                    values = {key: edit.get_tensor(key) if key == PROJECTION else handle.get_tensor(key) for key in handle.keys()}
                    same = (old,digest) if PROJECTION not in values else None
                    path, _ = _serialize(target,name,values,record,shared=same)
                    if same is None:
                        with safe_open(path, framework="pt", device="cpu") as audit:
                            if any(not torch.equal(v.view(torch.int16),audit.get_tensor(k).view(torch.int16)) for k,v in values.items()):
                                raise ValueError("Physical BF16 file differs from the intended same-shape edit")
        if record["index"]["metadata"]["total_parameters"] != prior.TOTAL:
            raise ValueError("The physical same-size export changed the budget")
        finalize(role,base,target,{"results":REPORT},record)
        print(role,sha(manifest(role)),flush=True)


def score():
    plan = registered()
    arms = {name: records(name, "blind", plan["blind"]) for name in ROLE_NAMES}
    groups = {k: [c["row"]["id"] for c in plan["blind"] if c["row"]["task"] == task]
              for k, task in (("math", "gsm_diag"), ("code", "mbpp_diag"))}
    result = {}
    for metric in ("raw", "completed"):
        arrays = {key: np.asarray([[r[i]["correct"] and (metric == "raw" or key == "code" or r[i]["finish"] != "length")
                                    for i in ids] for r in arms.values()],dtype=np.float64) for key,ids in groups.items()}
        point, draws = bootstrap(arrays,10_000,SEED)
        result[metric] = {"counts": {k: dict(zip(ROLE_NAMES, a.sum(1).astype(int).tolist(),strict=True)) for k,a in arrays.items()},
            "macro_percent": dict(zip(ROLE_NAMES,point["specialty"].tolist(),strict=True)),
            "repair_vs_pp": {role: {"point": float(point["specialty"][2]-point["specialty"][i]),
                "paired_95": np.quantile(draws["specialty"][2]-draws["specialty"][i],[.025,.975]).tolist()}
                for i,role in enumerate(ROLE_NAMES) if i != 2}}
    a,c = result["raw"],result["completed"]
    admit = (a["macro_percent"]["repair"] > max(a["macro_percent"][r] for r in ("new","old","control"))
        and a["repair_vs_pp"]["new"]["paired_95"][0] > 0
        and a["counts"]["code"]["repair"] >= a["counts"]["code"]["new"]
        and c["counts"]["math"]["repair"] >= c["counts"]["math"]["new"])
    write_json(REPORT/"scores.json", {"plan_sha256":sha(PLAN),"fit_sha256":sha(FIT),"scores":result,"eligible":admit,
        "records":{k:sha(raw_file("blind",k)) for k in ROLE_NAMES}})
    print(result, admit, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","trace","fit","export","blind","score"))
    p.add_argument("--role",choices=ROLE_NAMES)
    a = p.parse_args()
    if a.action == "freeze":
        freeze()
    elif a.action in ("trace","blind"):
        if not a.role or (a.action == "trace" and a.role not in ("new","old")):
            p.error("Select a valid model role")
        generate(a.role,a.action)
    elif a.action == "fit":
        fit()
    elif a.action == "export":
        export()
    else:
        score()
