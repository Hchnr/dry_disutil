"""Find small executable program interventions on old native development histories."""

import argparse
import ast
import fcntl
import re
from pathlib import Path

import torch

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo31_independent_compact_code as validation
from scripts import eval_olmo31_static_body_holdout as old
from scripts import olmo31_role_readout_fit_compact as fitted
from scripts.ifeval_run import sha, verify, write_json

READ, SAVE = validation.READ, validation.SAVE
REPORT = validation.REPORT.with_name("olmo31_verified_program_branch")
WORK = validation.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
CASES = WORK / "development_cases.json"
VIEWS = ("artifact", "standalone")
DOSES = (1, 4, 16, 32)
BLOCK = re.compile(r"\A(\s*```python[^\S\n]*\n)(.*?)(\n```)", re.DOTALL)
CASE_ROLES = (0, 1)


def witness_ids(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    if tok.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("A program branch does not round-trip in shared token coordinates")
    return ids


def stable_score(tok, case, outcome, repeats):
    text = tok.decode(outcome["tokens"], skip_special_tokens=False)
    judge = validation.native.official.judge
    fmt = validation.fmt.matching_format("fenced", text)
    first = judge("code_closed", case, text)
    observed = [first["correct"]]
    if first["correct"] and fmt and outcome["finish"] == "eos":
        observed += [judge("code_closed", case, text)["correct"] for _ in range(repeats-1)]
    return outcome | {
        "execution_first": first["correct"], "executed": all(observed), "stable_rollouts": observed,
        "single_block": fmt, "strict": all(observed) and fmt and outcome["finish"] == "eos",
    }


def first_divergence(left, right):
    return next((i for i, (u, v) in enumerate(zip(left, right)) if u != v), min(len(left), len(right)))


def edited_path(tok, raw, case, reference):
    """Replace statements while keeping the recipient's actual fence, header and docstring."""
    if raw["correct"]:
        return None, "old_execution_succeeds"
    text = tok.decode(raw["tokens"], skip_special_tokens=False)
    block = BLOCK.match(text)
    if block is None:
        return None, "no_closed_leading_block"
    try:
        top = ast.parse(block[2])
    except SyntaxError:
        return None, "syntactically_incomplete"
    entry, arglist, body = reference
    direct = [n for n in top.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if len(direct) != 1:
        return None, "no_unique_target_function"
    function = direct[0]
    args = function.args
    expected = ast.parse("def f(" + arglist + "):\n    pass").body[0].args
    if ast.dump(args) != ast.dump(expected) or function.decorator_list or function.end_lineno is None:
        return None, "signature_incompatible"
    children = function.body[int(ast.get_docstring(function, clean=False) is not None):]
    if not children or children[0].lineno <= function.lineno or children[0].col_offset != 4:
        return None, "no_normal_body_boundary"
    lines = block[2].splitlines(keepends=True)
    header = block[1] + "".join(lines[:children[0].lineno-1])
    full = header + body.rstrip() + "\n```"
    if not validation.fmt.matching_format("fenced", full):
        return None, "body_replacement_not_single_block"
    if not all(validation.native.official.judge("code_closed", case, full)["correct"] for _ in range(3)):
        return None, "body_replacement_does_not_pass"
    ids = witness_ids(tok, full)
    # Associate each token with a byte interval; BPE can fuse a line and its first body character.
    seam = len(header)
    body_end = len(full)-len("\n```")
    offsets = tok.encode(full, add_special_tokens=False).offsets
    pivot = first_divergence(raw["tokens"], ids)
    available = [i for i, (_, end) in enumerate(offsets) if end <= body_end and i >= pivot]
    if pivot >= len(offsets) or offsets[pivot][1] <= seam or len(available) < 4:
        return None, "first_fork_outside_nontrivial_body"
    limit = pivot+len(available)//2
    if not pivot < limit < len(ids):
        raise ValueError("The maximum intervention must leave half the changed body unforced")
    return {"case": case, "reference_tokens": ids[:limit], "pivot": pivot,
            "last_observable_body_token": limit-1,
            "old": {k: raw[k] for k in ("id", "tokens", "finish", "correct", "strict", "strict_format")}}, None


def freeze():
    if LOCK.exists():
        prior = READ(LOCK)
        for f, h in prior["pins"].items():
            verify(Path(f), h)
        verify(CASES, prior["cases_sha256"])
        return prior
    base, cohort = old.freeze()
    assets = validation.math_held.freeze()
    model, model_sha = validation.math_held.model_for(assets, "role_readout_fit")
    if model["shards"] != READ(fitted.SOURCE)["shards"]:
        raise ValueError("Wrong frozen fitted dense parent")
    archive = fitted.SOURCE.parent / "author_code" / "role_readout_fit"
    tok = validation.Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))
    prompts = READ(old.ROWS)
    source = {name: (name, args, reference) for _, name, args, _, reference, _ in old.author.fixtures()}
    fresh = validation.freeze()
    old_ids = {case["id"] for x in prompts.values() for case in x}
    new_ids = {case["id"] for x in READ(validation.ROWS).values() for case in x}
    if old_ids & new_ids:
        raise ValueError("Released source functions overlap the sealed 36-function challenge")
    paths = [
        Path(__file__), old.LOCK, old.ROWS, Path(old.author.__file__), fitted.SOURCE, validation.LOCK,
        validation.ROWS, archive / "protocol.json", validation.math_held.LOCK,
        validation.math_held.REPORT / "role_readout_fit/model.json",
        Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/code_test.py"),
    ]
    panel, screening = {}, {}
    for view in VIEWS:
        receipt = archive / f"role_readout_fit_{view}.json"
        raw = READ(receipt)
        verify(archive / "protocol.json", raw["protocol_sha256"])
        verify(raw["raw"], raw["sha256"])
        if raw["shards"] != model["shards"]:
            raise ValueError("The released score is from a different parent")
        paths.extend((receipt, Path(raw["raw"])))
        outcomes = {x["id"]: x for x in READ(raw["raw"])}
        panel[view] = []
        screening[view] = {}
        if set(outcomes) != {r["id"] for r in prompts[view]}:
            raise ValueError("Released score and prompt inventory differ")
        for case in prompts[view]:
            entry, = re.findall(r"(?m)^def (\w+)\(", case["question"])
            row, reason = edited_path(tok, outcomes[case["id"]], case, source[entry])
            if row:
                panel[view].append(row)
            elif reason:
                screening[view][case["id"]] = reason
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    SAVE(CASES, panel)
    plan = {
        "pins": {str(p): sha(p) for p in paths}, "cases_sha256": sha(CASES),
        "parent": model, "parent_revision_sha256": model_sha,
        "batch": base["batch"], "stops": base["stops"], "shape": cohort["shape"]["fresh"],
        "doses": list(DOSES), "screening": screening,
        "source_panel_original_ids": len(old_ids), "previous_held_code_spec": fresh["rows_sha256"],
        "scope": "Use only the old released 24-function source. For each bad program with a valid leading "
                 "function, keep its emitted prefix through the real body boundary, and replace the body "
                 "with the original trusted reference. Intervene only at actual native disagreements "
                 "and force at most half the remaining body prefix. No supplied fence closure or EOS. "
                 "Verify old native unforced tokens first and recheck strict positives three times. "
                 "The separate 36-function bank is only checked for disjoint identities.",
    }
    write_json(LOCK, plan)
    print({g: len(r) for g,r in panel.items()}, sha(LOCK), flush=True)
    return plan


def load(plan, device):
    spec = plan["parent"]
    root = Path(spec["path"])
    for filename, digest in spec["shards"].items():
        verify(root / filename, digest)
    verify(root / "tokenizer.json", spec["metadata"]["tokenizer.json"])
    model = validation.native.official.BASE.common.load_model(root, device)
    if sum(x.numel() for x in model.parameters()) != spec["parameters"]:
        raise ValueError("Wrong fixed model parameter inventory")
    return model, validation.Tokenizer.from_file(str(root/"tokenizer.json"))


def construct_decoder(model, plan):
    shape = plan["shape"]
    with decoder_layer_rope():
        return FixedShapeDecoder(model, plan["batch"], shape["context"], physical_batch=plan["batch"],
                                 max_prompt=shape["prompt_width"])


def paths(dec, plan, rows, dose, fixed=None):
    """Decode a fixed physical batch with at most N changed native body actions."""
    n = len(rows)
    prompt = [q["case"]["input_ids"] for q in rows]
    out = dec.prefill(prompt, list(range(n)))
    answers = [[] for _ in rows]
    changes = [[] for _ in rows]
    ends = [None for _ in rows]
    pad = [0]*(plan["batch"]-n)
    stops = set(plan["stops"])
    for step in range(plan["shape"]["cap"]):
        native = out.argmax(-1).tolist()
        moves, offsets = [0]*n, [0]*n
        for i, example in enumerate(rows):
            if ends[i]:
                continue
            token = native[i]
            if fixed is not None and step < len(fixed[i]):
                token = fixed[i][step]
            elif fixed is None and dose and step < len(example["reference_tokens"]) and len(changes[i]) < dose:
                desired = example["reference_tokens"][step]
                if desired != token:
                    if step < example["pivot"]:
                        raise ValueError("A donor action was needed before the semantic body")
                    changes[i].append({"step": step, "native": token, "selected": desired,
                                       "gap": float(out[i, token])-float(out[i, desired])})
                    token = desired
            if token in stops:
                ends[i] = "eos"
                continue
            answers[i].append(token)
            if step+1 == plan["shape"]["cap"]:
                ends[i] = "length"
            else:
                moves[i], offsets[i] = token, len(prompt[i])+step
        if all(ends):
            return [{"id": row["case"]["id"], "tokens": tokens, "finish": finish, "interventions": edit}
                    for row, tokens, finish, edit in zip(rows, answers, ends, changes, strict=True)]
        dec.step(moves+pad, offsets+pad)
        out = dec.decode_logits[:n]
    raise ValueError("The registered native cap did not close all lanes")


@torch.inference_mode()
def probe(plan, view, device):
    dest = REPORT/f"{view}.json"
    if dest.exists():
        prior = READ(dest)
        verify(LOCK, prior["protocol_sha256"])
        verify(prior["raw"], prior["raw_sha256"])
        return
    model, tok = load(plan, device)
    dec = construct_decoder(model, plan)
    cases = READ(CASES)[view]
    blocked, results, baseline = [], [], []
    for i in range(0, len(cases), plan["batch"]):
        pack = cases[i:i+plan["batch"]]
        keep = []
        for case, replay in zip(pack, paths(dec, plan, pack, 0), strict=True):
            baseline.append(replay)
            native = case["old"]
            if (replay["tokens"], replay["finish"]) == (native["tokens"], native["finish"]):
                keep.append(case)
            else:
                blocked.append(case["case"]["id"])
        if not keep:
            continue
        by_id = {q["case"]["id"]: {"source": q, "doses": {}} for q in keep}
        for dose in plan["doses"]:
            run = paths(dec, plan, keep, dose)
            for example, result in zip(keep, run, strict=True):
                scores = stable_score(tok, example["case"], result, 3)
                by_id[result["id"]]["doses"][str(dose)] = scores
        results.extend(by_id.values())
        print(view, i+len(pack), "tests, stable-parent", len(keep), flush=True)
    output = WORK/f"{view}.json"
    SAVE(output, {"results": results, "baseline_replication": baseline, "excluded_if_native_changed": blocked})
    rec = {"protocol_sha256": sha(LOCK), "raw": str(output), "raw_sha256": sha(output),
           "eligible": len(cases), "matched_original_generation": len(results), "baseline_disagreement": blocked,
           "successful": {str(d): sum(v["doses"][str(d)]["strict"] for v in results) for d in plan["doses"]}}
    write_json(dest, rec)
    print(view, rec, flush=True)


def compare():
    reports, chosen = {}, {}
    for v in VIEWS:
        entry = READ(REPORT/f"{v}.json")
        verify(LOCK, entry["protocol_sha256"])
        verify(entry["raw"], entry["raw_sha256"])
        chosen[v] = []
        reports[v] = {"eligible": entry["eligible"], "matched": entry["matched_original_generation"],
                      "successful": entry["successful"]}
        for row in READ(entry["raw"])["results"]:
            candidates = [x for x in row["doses"].values() if x["strict"] and x["interventions"]]
            if candidates:
                best = min(candidates, key=lambda x:(len(x["interventions"]), x["interventions"][-1]["step"]))
                chosen[v].append({"id": best["id"], "steps": [j["step"] for j in best["interventions"]],
                                  "used_actions": len(best["interventions"])})
    proof = {"protocol_sha256": sha(LOCK), "summary": reports, "minimal_stable_rescues": chosen}
    write_json(REPORT/"comparison.json", proof)
    print(proof, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", *VIEWS, "report"))
    cli.add_argument("--gpu", type=int, choices=(2,3), default=2)
    args = cli.parse_args()
    p = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "report":
        compare()
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.gpu)
        torch.cuda.set_device(device)
        lease = validation.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            probe(p, args.stage, device)
