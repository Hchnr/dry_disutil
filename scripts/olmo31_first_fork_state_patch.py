"""Localize first-fork transfer to a residual state, initial action, or retained KV."""

import argparse
import csv
import json
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from drydistill.generation import early_stop, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_execution_delta_restore as evaluation
from scripts import olmo31_numeric_gain_transfer as unused
from scripts import olmo_math_code_middle_transport as history
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.report_math_code_channel_formal import paired


REPORT = REPORTS / "olmo31_first_fork_state_patch"
PLAN, FORKS = REPORT / "plan.json", REPORT / "forks.json"
RAW = Path("results/ifeval_fusion/olmo31_first_fork_state_patch")
DEPTHS, SELECTED_DEPTH, MAX_SPLIT = (8, 16, 24, 32), 16, 64
ROLES = ("code31", "math31")
INTERVENTIONS = ("code_replay", "state16", "first_token_only")


def read(p):
    return json.loads(Path(p).read_bytes())


def check():
    p = read(PLAN)
    for name, digest in p["sources"].items():
        verify(Path(name), digest)
    return p


def extract(case, c, m, aliases, tokenizer):
    a, b = c["generated"], m["generated"]
    at = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None)
    if at is None or at > MAX_SPLIT or at >= case["limit"] or aliases.intersection(a[:at + 1] + [b[at]]):
        return None
    row = case["row"]
    shared = a[:at]
    if row["task"] == "gsm_diag" and evaluation.m500.explicit_answer(tokenizer.decode(shared), False) == Fraction(row["answer"]):
        return None
    return {"row": row, "ids": case["ids"] + shared, "shared": shared, "split": at,
            "limit": case["limit"], "code_action": a[at], "math_action": b[at]}


def freeze():
    if PLAN.exists():
        return check()
    past = read(unused.PLAN)
    if not (unused.REPORT / "fit.json").exists() or read(unused.REPORT / "fit.json")["constructible"]:
        raise ValueError("The inherited fresh cohort was not sealed as unused")
    if unused.RAW.exists() and any(unused.RAW.glob("blind_*.json")):
        raise ValueError("The proposed fresh cohort was already generated in its source experiment")
    rows, files, settings = history.sources()
    code = Tokenizer.from_file(settings["tokenizer"])
    math = Tokenizer.from_file(str(evaluation.folder("math31") / "tokenizer.json"))
    aliases = {i for i in range(code.get_vocab_size()) if code.id_to_token(i) != math.id_to_token(i)}
    options = {"math": {}, "code": {}}
    for origin, case, c, m in rows:
        row = case["row"]
        if row["task"] == "gsm_diag" and m["correct"] and m["finish"] == "eos" and not c["raw_correct"]:
            task = "math"
        elif row["task"] == "mbpp_diag" and c["correct"] and not m["correct"]:
            task = "code"
        else:
            continue
        case = {"row": row, "ids": case["input"], "limit": 1536 if task == "math" else 384}
        state = extract(case, c, m, aliases, code)
        if state:
            options[task].setdefault(row["question"], state | {"origin": origin})
    archive = {k: sorted(v.values(), key=lambda x: history.hash_key("first-fork-state-"+k, x["row"]["id"]))[:8]
               for k,v in options.items()}
    paths = [Path(__file__), Path(evaluation.__file__), Path(history.__file__), unused.PLAN, unused.REPORT / "fit.json",
             Path(settings["tokenizer"]), evaluation.folder("math31") / "tokenizer.json", *files,
             *(evaluation.receipt(r) for r in ROLES), Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
             Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py")]
    p = {"sources": {str(f): sha(f) for f in paths}, "blind": past["blind"], "settings": past["settings"] | {"batch_size": 16},
         "parameters": past["parameters"], "bootstrap": past["bootstrap"], "archived": archive, "aliases": sorted(aliases),
         "depths_counting_completed_blocks": list(DEPTHS), "decode_depth": SELECTED_DEPTH, "max_split": MAX_SPLIT,
         "policy": "Fresh natural full teacher baselines on every locked item. First different token within 64; condition only on common IDs, two observable different IDs, and no named math final already visible. Do not select by fresh correctness. Frozen depth16 activation from free Math shared-prefix state at the last common position only. Same prefix native Code replay and same modified first token with clean Code KV are both controls. All conditions then continue with unmodified Code weights. All tokens including shared text count against same budget. Layer diagnostics and archive outcomes never select a fresh layer.",
         "no_checkpoint_modification": True, "training": 0}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, p)
    print("locked", sha(PLAN), len(p["blind"]), {k:len(v) for k,v in archive.items()}, flush=True)
    return p


def native(role):
    p = check()
    path = evaluation.folder(role)
    model = unused.Weights(path)
    for name, expected in model.source["weights"].items():
        verify(path / name, expected)
    with patch.multiple(evaluation, LOCK=PLAN, WORK=RAW, freeze=lambda: p):
        evaluation.run("blind", role, "cuda:5")


def freeze_forks(p):
    with patch.multiple(evaluation, LOCK=PLAN, WORK=RAW, freeze=lambda: p):
        by_role = {r: evaluation.checked_rows("blind", r) for r in ROLES}
    tokenizer = Tokenizer.from_file(p["settings"]["tokenizer"])
    ids = {r["row"]["id"] for r in p["blind"]}
    if any(set(r) != ids for r in by_role.values()):
        raise ValueError("An original teacher run disagrees with the frozen blind IDs")
    rows = [extract(r, by_role["code31"][r["row"]["id"]], by_role["math31"][r["row"]["id"]], set(p["aliases"]), tokenizer)
            for r in p["blind"]]
    note = {"plan_sha256": sha(PLAN), "fresh": [r for r in rows if r],
            "excluded_ids": [r["row"]["id"] for r, kept in zip(p["blind"], rows, strict=True) if kept is None],
            "fresh_baseline_sha256": {r: sha(RAW / f"blind_{r}.json") for r in ROLES}}
    if FORKS.exists() and read(FORKS) != note:
        raise ValueError("Changed frozen fork extraction")
    if not FORKS.exists():
        write_json(FORKS, note)
    return note


def pairs(logits, case):
    a, b = case["code_action"], case["math_action"]
    y = logits.reshape(-1).float()
    top = int(y.argmax())
    return {"top1": top, "math_minus_code_margin": float(y[b] - y[a]), "math_is_top1": top == b, "code_is_top1": top == a}


@contextmanager
def attach(model, callback, depths):
    handles = [model.model.layers[d - 1].register_forward_hook(callback(d)) for d in depths]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def collect(model, case):
    states = {}

    def take(depth):
        def hook(_layer, _args, x):
            states[depth] = x[:, -1].detach().clone()
        return hook

    with attach(model, take, DEPTHS):
        raw = model(torch.tensor([case["ids"]], device=model.device), use_cache=False, logits_to_keep=1)
    return states, raw.logits


def prefill(model, case, vector=None, depth=SELECTED_DEPTH, cache=True):
    ids = torch.tensor([case["ids"]], device=model.device)

    def edit(_depth):
        def hook(_layer, _args, x):
            changed = x.clone()
            changed[:, -1] = vector
            return changed
        return hook

    with attach(model, edit, [depth] if vector is not None else []):
        return model(ids, use_cache=cache, logits_to_keep=1)


def put_cache(decoder, native, slot, n):
    for buffer, layer in zip(decoder.cache, native.layers, strict=True):
        k, v = layer.keys, layer.values
        if k.shape[-2] != n or k.shape != v.shape:
            raise ValueError("Native short-context KV shape mismatch")
        buffer[0, slot, :n].copy_(k[0].transpose(0, 1))
        buffer[1, slot, :n].copy_(v[0].transpose(0, 1))


def verify_cache(model, decoder, sample, donor):
    code = prefill(model, sample)
    graft = prefill(model, sample, donor)
    unchanged_prefix = []
    changed_last = []
    for i, (old, new) in enumerate(zip(code.past_key_values.layers, graft.past_key_values.layers, strict=True)):
        unchanged_prefix.append(torch.equal(old.keys[..., :-1, :], new.keys[..., :-1, :]) and torch.equal(old.values[..., :-1, :], new.values[..., :-1, :]))
        if not torch.equal(old.keys[..., -1, :], new.keys[..., -1, :]) or not torch.equal(old.values[..., -1, :], new.values[..., -1, :]):
            changed_last.append(i + 1)
    if not all(unchanged_prefix) or any(i <= SELECTED_DEPTH for i in changed_last) or not changed_last:
        raise ValueError("Graft did not isolate the planned last-position upper cache")
    put_cache(decoder, code.past_key_values, 0, len(sample["ids"]))
    nxt = code.logits.argmax(-1)
    slot = decoder.slots[:1]
    length = torch.tensor([len(sample["ids"])], dtype=torch.int32, device=model.device)
    exact = model(nxt, past_key_values=code.past_key_values, use_cache=True, logits_to_keep=1).logits.flatten().float()
    fast = decoder.forward(nxt, slot, length).flatten().float()
    relative = float((exact - fast).norm() / exact.norm())
    if relative > .06 or exact.argmax() != fast.argmax():
        raise ValueError(f"Exact native cache transfer failed: {relative}")
    return {"unchanged_prior_kv_positions_in_all_layers": True, "last_position_changed_kv_blocks_one_based": changed_last,
            "stock_cache_next_logits_relative_l2": relative, "stock_next_argmax_match": True}


def decode_batches(model, decoder, tokenizer, cases, donor, stops, role, forced):
    result = []
    for start in range(0, len(cases), decoder.batch):
        block = cases[start:start+decoder.batch]
        nums, lengths, active, generated, endings = [0]*decoder.batch, [0]*decoder.batch, [], [], []
        for i, case in enumerate(block):
            key = case["row"]["id"]
            y = prefill(model, case, donor[key][SELECTED_DEPTH] if role == "state16" else None)
            n = len(case["ids"])
            put_cache(decoder, y.past_key_values, i, n)
            nums[i] = forced[key] if role == "first_token_only" else int(y.logits.argmax(-1))
            lengths[i] = n
            active.append(True)
            generated.append([])
            endings.append(None)
        initial = nums[:len(block)]
        while any(active):
            for i, item in enumerate(block):
                if not active[i]:
                    continue
                row, ids = item["row"], generated[i]
                eos = nums[i] in stops
                if not eos:
                    ids.append(nums[i])
                full = item["shared"] + ids
                exhausted = len(full) == item["limit"]
                early = row["task"] == "mbpp_diag" and len(full) % 16 == 0 and early_stop(row, tokenizer.decode(full, skip_special_tokens=False))
                if eos or exhausted or early:
                    active[i] = False
                    nums[i], lengths[i] = 0, 0
                    endings[i] = "eos" if eos else "stop" if early else "length"
            if any(active):
                nums = decoder.step(nums, lengths)
                lengths = [n + 1 if i < len(active) and active[i] else 0 for i,n in enumerate(lengths)]
        for case, first, additions, ending in zip(block, initial, generated, endings, strict=True):
            row = case["row"]
            ids = case["shared"] + additions
            text = tokenizer.decode(ids, skip_special_tokens=False)
            verdict = score(row,text)
            strict = (ending == "eos" and evaluation.m500.explicit_answer(text, True) == Fraction(row["answer"])) if row["task"] == "gsm_diag" else bool(verdict["correct"])
            result.append({"id":row["id"],"task":row["task"],"first_token":first,"raw":int(verdict["correct"]),
                        "strict":int(strict),"finish":ending,"generated":ids,"new_after_fork":len(additions),"verdict":verdict})
        print(role, "through", start + len(block), "of", len(cases), flush=True)
    return result


@torch.inference_mode()
def audit():
    p = check()
    f = freeze_forks(p)
    fresh = f["fresh"]
    cases = [x for group in p["archived"].values() for x in group] + fresh
    if not fresh or len({x["row"]["id"] for x in cases}) != len(cases):
        raise ValueError("No eligible fresh fork or unexpected overlap")
    print("locked forks", sha(FORKS), len(fresh), f["excluded_ids"], flush=True)
    tokenizer = Tokenizer.from_file(p["settings"]["tokenizer"])
    donor_model = unused.load("math31")
    donor, details = {}, {}
    with olmo_layer_rope(donor_model):
        for case in cases:
            k = case["row"]["id"]
            donor[k], y = collect(donor_model, case)
            details[k] = {"math_native": pairs(y,case)}
    math_norm = donor_model.model.norm.weight.detach().float().clone()
    math_head = donor_model.lm_head.weight.detach().clone()
    math_eps = donor_model.model.norm.variance_epsilon
    del donor_model
    torch.cuda.empty_cache()
    model = unused.load("code31")
    with olmo_layer_rope(model), decoder_layer_rope():
        for case in cases:
            k = case["row"]["id"]
            self_states, native_logits = collect(model,case)
            if not torch.equal(prefill(model,case,self_states[SELECTED_DEPTH],cache=False).logits,native_logits):
                raise ValueError("Same-model state patch is not an exact fixed-prefix control")
            x = self_states[32].float()
            x = x * torch.rsqrt(x.square().mean(-1,keepdim=True) + math_eps)
            details[k] |= {"code_native": pairs(native_logits,case), "math_readout_on_code_state": pairs(F.linear((x*math_norm).bfloat16(),math_head),case),
                **{f"state_{depth}":pairs(prefill(model,case,donor[k][depth],depth,cache=False).logits,case) for depth in DEPTHS}}
        del math_head, math_norm
        context = ((max(len(r["ids"]) + r["limit"] - r["split"] for r in fresh) + 63) // 64) * 64
        decoder = Decoder(model,batch=16,context=context)
        verified = verify_cache(model,decoder,fresh[0],donor[fresh[0]["row"]["id"]][SELECTED_DEPTH])
        write_json(REPORT / "local_logits.json", {"plan_sha256":sha(PLAN),"forks_sha256":sha(FORKS),"witness":verified,"rows":details})
        print("cache bridge", verified, flush=True)
        forced = {}
        for role in INTERVENTIONS:
            rows = decode_batches(model,decoder,tokenizer,fresh,donor,p["settings"]["stops"],role,forced)
            if len(rows) != len(fresh):
                raise ValueError("Incomplete causal decoder coverage")
            write_json(RAW/f"{role}.json",{"plan_sha256":sha(PLAN),"forks_sha256":sha(FORKS),"rows":rows})
            if role == "state16":
                forced = {r["id"]:r["first_token"] for r in rows}


def summarize():
    p = check()
    f = freeze_forks(p)
    rows = {}
    for role in INTERVENTIONS:
        data = read(RAW/f"{role}.json")
        verify(FORKS,data["forks_sha256"])
        rows[role] = {r["id"]:r for r in data["rows"]}
    fresh = {r["row"]["id"]:r for r in f["fresh"]}
    if any(set(group)!=set(fresh) for group in rows.values()) or any(rows["state16"][id_]["first_token"]!=rows["first_token_only"][id_]["first_token"] for id_ in fresh):
        raise ValueError("The action control does not match the forced state action on all fresh cases")
    ids = {task:[k for k,v in fresh.items() if v["row"]["task"]==task] for task in ("gsm_diag","mbpp_diag")}
    metrics = {}
    for metric in ("strict","raw"):
        tests = {task:np.asarray([[d[k][metric] for k in keys] for d in rows.values()]) for task,keys in ids.items() if keys}
        p0,d0 = bootstrap(tests,*p["bootstrap"])
        metrics[metric] = {"counts":{k:dict(zip(rows,map(int,v.sum(1)),strict=True)) for k,v in tests.items()},
                           "pairwise":{part:{a:paired(v[i] - v[0],d0[part][i]-d0[part][0]) for i,a in enumerate(rows) if i} | {
                               "state16_minus_same_action":paired(v[1]-v[2],d0[part][1]-d0[part][2])} for part,v in p0.items()}}
    with (REPORT/"per_item.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["id","task","split",*(f"{r}_{k}" for r in rows for k in ("strict","first_token","finish"))])
        for id_,case in fresh.items():
            writer.writerow([id_,case["row"]["task"],case["split"],*(rows[r][id_][k] for r in rows for k in ("strict","first_token","finish"))])
    write_json(REPORT/"scores.json",{"forks_sha256":sha(FORKS),"metrics":metrics,
        "records":{r:sha(RAW/f"{r}.json") for r in rows},"matched_action_cases":len(fresh),"weight_edits":0})
    print(metrics,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","native","audit","score"))
    parser.add_argument("--role",choices=ROLES)
    args=parser.parse_args()
    if args.action=="native" and args.role:
        native(args.role)
    elif args.action!="native":
        {"freeze":freeze,"audit":audit,"score":summarize}[args.action]()
    else:
        parser.error("native requires --role")
