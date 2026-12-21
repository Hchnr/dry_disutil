"""Cold-score two fixed checkpoints on a sealed, new 36-function Python panel."""

import argparse
import fcntl
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.width_search import load_variable
from scripts import audit_olmo31_contract_strict_format as fmt
from scripts import audit_olmo31_stub_clause as clause
from scripts import eval_olmo31_clause_official_boundary as official
from scripts import eval_olmo31_native_math_holdout as math_held
from scripts import olmo31_independent_compact_code_cases as author
from scripts import olmo31_role_readout_fit_compact as physical
from scripts import olmo31_static_body_holdout_cases as previous
from scripts.ifeval_run import sha, verify, write_json

REPORT = Path("reports/delta_geometry/olmo31_independent_compact_code")
WORK = Path("/tmp/dry_disutil_20261218/olmo31_independent_compact_code")
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
HUMANEVAL = Path("data/diagnostics/humaneval.jsonl")
ROLES = ("math_forward", "role_readout_fit_compact", "role_readout_fit")
PRIMARY = ROLES[:2]
GROUPS = ("original_break", "direct_break")
BATCH = 8
DRAWS = 30000
SEED = 309276
FENCE = "```"
native = math_held.native
READ = math_held.read
SAVE = math_held.PRIVATE_WRITE


def verified(case):
    if len(case.examples) < 6 or len(case.properties) != 2 or len(set(case.tests)) != len(case.tests):
        raise ValueError(f"Missing independent or boundary assertions: {case.name}")
    row = {"id": f"compact-code-new/{case.family}/{case.name}", "family": case.family, "entry": case.name,
           "task": "humaneval", "question": case.stub, "tests": case.tests}
    text = FENCE + "python\n" + case.reference + FENCE
    if not fmt.matching_format("fenced", text):
        raise ValueError(f"The authored reference violated the response format: {case.name}")
    if check(case.reference, case.tests) != "pass":
        raise ValueError(f"Isolated reference assertions failed: {case.name}")
    if check(case.stub + "    return None\n", case.tests) == "pass":
        raise ValueError(f"A constant submission passed the hidden assertions: {case.name}")
    if not native.official.judge("code_closed", row, text)["correct"]:
        raise ValueError(f"The actual native code grader rejected the reference: {case.name}")
    return row


def dedupe(fixtures):
    human = [json.loads(s) for s in HUMANEVAL.read_text(encoding="utf-8").splitlines()]
    previous_names = {x[1] for x in previous.fixtures()}
    old_names = previous_names | {q["entry"] for q in human}
    normalized = lambda text: " ".join(text.split()).casefold()
    old_questions = {normalized(q["question"]) for q in human}
    if len(human) != 164 or len(previous_names) != 24:
        raise ValueError("Excluded task corpus inventory changed")
    overlap = [q.name for q in fixtures if q.name in old_names or normalized(q.stub) in old_questions]
    if overlap or len({q.name for q in fixtures}) != len(fixtures):
        raise ValueError(f"Old or internally duplicated function names: {overlap}")
    return {"human_eval": len(human), "prior_author_functions": len(previous_names),
            "name_or_specification_collisions": len(overlap)}


def encode_cases(tok, rows, original_plan):
    note = READ(clause.LOCK)
    prefix = (note["original_sentence"], note["neutral_sentence"])
    n = note["prefix_tokens"]
    prepared = {}
    for group, first in zip(GROUPS, prefix, strict=True):
        book = []
        for row in rows:
            prompt = (first + "\n\n" + row["question"]
                      + "\nGive the finished definition as a single Markdown code block with language python.")
            before = tok.encode(prompt, add_special_tokens=False).ids
            complete = prompt + " \n\n"
            ids = tok.encode(complete, add_special_tokens=False).ids
            if ids[:len(before)] != before or tok.decode(ids[len(before):]) != " \n\n":
                raise ValueError("Matched final formatting boundary changed")
            if not 0 < len(ids) <= original_plan["prompt_width"]:
                raise ValueError("A new code prompt is outside the old prefill shape")
            book.append(row | {"prompt": complete, "input_ids": ids})
        prepared[group] = book
    for x, y in zip(*prepared.values(), strict=True):
        if (x["id"], x["question"], x["tests"], x["entry"], x["input_ids"][n:]) != (
            y["id"], y["question"], y["tests"], y["entry"], y["input_ids"][n:]
        ) or len(x["input_ids"]) != len(y["input_ids"]):
            raise ValueError("The two wordings changed inputs other than the original prefix prose")
    if len({tuple(x["input_ids"]) for y in prepared.values() for x in y}) != 72:
        raise ValueError("Registered input IDs are not unique per task and format")
    return prepared


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(ROWS, p["rows_sha256"])
        return p
    prior = math_held.freeze()
    spec = {role: math_held.model_for(prior, role)[0] for role in ROLES}
    audit_path = physical.REPORT / "physical_audit.json"
    audit = READ(audit_path)
    verify(physical.LOCK, audit["protocol_sha256"])
    if spec[ROLES[0]]["parameters"] - spec[ROLES[1]]["parameters"] != 34_013_184:
        raise ValueError("Expected the preregistered 0.466 percent physical width difference")
    if (spec[ROLES[1]]["shards"] != {"model.safetensors": audit["model_sha256"]} or
            spec[ROLES[1]]["path"] != audit["checkpoint"] or audit["role_readout_fit_rows"] != [369, 422]):
        raise ValueError("The compact role is not the frozen two-row physical checkpoint")
    stems = READ(official.LOCK)["shape"][official.PANEL]
    if stems["cap"] != 1024:
        raise ValueError("Expected the historical native code decode cap of 1024")
    source = Path(spec[PRIMARY[0]]["path"]) / "tokenizer.json"
    token_sha = sha(source)
    if any(x["metadata"]["tokenizer.json"] != token_sha for x in spec.values()):
        raise ValueError("Code formats require exact shared tokenizer bytes")
    tok = Tokenizer.from_file(str(source))
    suite = author.fixtures()
    families = Counter(q.family for q in suite)
    exclusions = dedupe(suite)
    if len(suite) != 36 or len(families) != 6 or set(families.values()) != {6}:
        raise ValueError("Expected 36 independently authored tasks in six balanced families")
    safe = native.official.linear.controls.panel.probe.safety.outside_scope
    if any(safe(q.stub) for q in suite):
        raise ValueError("All new tasks must be ordinary offline pure functions")
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(verified, suite))
    prepared = encode_cases(tok, rows, stems)
    files = (Path(__file__), Path(author.__file__), Path(previous.__file__), HUMANEVAL,
             Path(native.__file__), Path(native.official.__file__), Path(fmt.__file__),
             Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
             Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/width_search.py"), official.LOCK, clause.LOCK, math_held.LOCK,
             physical.LOCK, audit_path, physical.REGISTER, source,
             *[math_held.REPORT / r / "model.json" for r in ROLES[1:]])
    p = {"pins": {str(f): sha(f) for f in files}, "models": spec, "primary": list(PRIMARY),
         "optional_fixed_dense": ROLES[2], "batch": BATCH, "caps": stems,
         "stops": prior["stops"], "shape": {"code_closed": stems}, "groups": list(GROUPS),
         "families": dict(families), "unique_functions": len(rows),
         "assertion_groups": sum(len(q.tests) for q in suite),
         "invariant_groups": sum(len(q.properties) for q in suite) + len(suite),
         "dedupe": exclusions, "draws": DRAWS, "seed": SEED,
         "metrics": "Primary per-case pass requires existing safe executed assertions, exactly one Python Markdown "
                    "fence for the whole output, and natural EOS. Separately report execution, format, EOS, exact "
                    "trajectories, and family counts. Pair 36 underlying task IDs rather than treating 72 prompts "
                    "as independent, using equal weighting of both wordings.",
         "scope": "Authored new safe offline function specifications without seeing any generations on these tasks. "
                  "Use already frozen physical candidates. Both prompts share the original structure, suffix, "
                  "function signature, hidden tests, tokenizer, separator, and native B8 decoding shape. "
                  "This panel is assessment only. No checkpoint, prompt or parameter choice from its outputs."}
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            saved = READ(LOCK)
            verify(ROWS, saved["rows_sha256"])
            if saved != p | {"rows_sha256": sha(ROWS)} or READ(ROWS) != prepared:
                raise ValueError("Another authoring task changed the fixed bank")
            return saved
        SAVE(ROWS, prepared)
        write_json(LOCK, p | {"rows_sha256": sha(ROWS)})
    return READ(LOCK)


def packet(role, group, start):
    name = f"{group}_{start:02d}.json"
    return REPORT / role / name, WORK / role / name


def read_packet(plan, role, group, start, ids):
    path, raw = packet(role, group, start)
    p = READ(path)
    verify(LOCK, p["protocol_sha256"])
    verify(raw, p["sha256"])
    if p["raw"] != str(raw) or p["model"] != plan["models"][role]:
        raise ValueError("An archived packet points to another model or raw path")
    rows = READ(raw)
    if len(rows) != len(ids) or {q["id"] for q in rows} != set(ids):
        raise ValueError("An archived packet does not match its registered function IDs")
    return rows


@torch.inference_mode()
def run(plan, role, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = plan["models"][role]
    math_held.verify_model(spec, plan)
    root = Path(spec["path"])
    cfg = READ(root / "config.json")
    is_compact = any(k in cfg for k in ("compact_query", "compact_key", "compact_value", "intermediate_sizes"))
    if is_compact != (role == ROLES[1]):
        raise ValueError("Wrong native loader for the registered role")
    loader = load_variable if is_compact else native.official.BASE.common.load_model
    model = loader(root, device)
    if sum(x.numel() for x in model.parameters()) != spec["parameters"]:
        raise ValueError("Cold-loaded parameter inventory changed")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    (REPORT / role).mkdir(exist_ok=True)
    (WORK / role).mkdir(exist_ok=True, mode=0o700)
    rows = READ(ROWS)
    for group in GROUPS:
        data = rows[group]
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in data):
            raise ValueError("Cold tokenization differs from frozen prompt IDs")
        for first in range(0, len(data), plan["batch"]):
            pack = data[first:first + plan["batch"]]
            path, raw = packet(role, group, first)
            ids = [q["id"] for q in pack]
            if path.exists():
                read_packet(plan, role, group, first, ids)
                continue
            got = native.packet(model, tok, pack, plan, "code_closed")
            if len(got) != len(ids) or {q["id"] for q in got} != set(ids):
                raise ValueError("Native score omitted a registered function")
            for row in got:
                text = tok.decode(row["tokens"], skip_special_tokens=False)
                row["single_python_block"] = fmt.matching_format("fenced", text)
                row["joint"] = row["strict"] and row["single_python_block"]
            SAVE(raw, got)
            write_json(path, {"protocol_sha256": sha(LOCK), "raw": str(raw), "sha256": sha(raw), "model": spec})
            print(role, group, f"{first + len(pack)}/{len(data)}", flush=True)


def compare(plan, roles):
    cases = READ(ROWS)
    ids = [q["id"] for q in cases[GROUPS[0]]]
    kinds = {q["id"]: q["family"] for q in cases[GROUPS[0]]}
    if len(ids) != 36 or any(ids != [q["id"] for q in cases[g]] for g in GROUPS):
        raise ValueError("Incomplete or unpaired independent code")
    book, pins = {}, {}
    for role in roles:
        book[role] = {}
        for group in GROUPS:
            parts = {}
            for start in range(0, len(ids), plan["batch"]):
                subset = ids[start:start + plan["batch"]]
                rows = read_packet(plan, role, group, start, subset)
                parts.update((x["id"], x) for x in rows)
                p, _ = packet(role, group, start)
                pins[str(p)] = sha(p)
            book[role][group] = parts
    output = {}
    values = {}
    for role, since in book.items():
        g = {}
        for group, d in since.items():
            g[group] = {"joint": sum(q["joint"] for q in d.values()),
                        "executed": sum(q["correct"] for q in d.values()),
                        "single_python_block": sum(q["single_python_block"] for q in d.values()),
                        "eos": sum(q["finish"] == "eos" for q in d.values()),
                        "caps": sum(q["finish"] == "length" for q in d.values()),
                        "by_family": {k: sum(x["joint"] for ident, x in d.items() if kinds[ident] == k)
                                      for k in plan["families"]}}
        values[role] = np.array([[since[g][key]["joint"] for key in ids] for g in GROUPS], dtype=int)
        output[role] = {"wordings": g, "both": int(values[role].all(axis=0).sum()),
                        "strict": int(values[role].sum()), "parameters": plan["models"][role]["parameters"]}
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    pairs = [(PRIMARY[1], PRIMARY[0])]
    if ROLES[2] in roles:
        pairs.extend([(PRIMARY[1], ROLES[2]), (ROLES[2], PRIMARY[0])])
    paired = {}
    for left, right in pairs:
        d = values[left] - values[right]
        effects = 100*d.mean(axis=0)
        ci = np.quantile(effects[draws].mean(axis=1), [.025, .975]).tolist()
        by_view = {}
        for i, group in enumerate(GROUPS):
            x, y = book[left][group], book[right][group]
            by_view[group] = {"up": [k for j, k in enumerate(ids) if d[i, j] > 0],
                              "down": [k for j, k in enumerate(ids) if d[i, j] < 0],
                              "exact_trace": sum((x[k]["tokens"], x[k]["finish"]) ==
                                                 (y[k]["tokens"], y[k]["finish"]) for k in ids)}
        paired[f"{left}_vs_{right}"] = {"difference_pp": float(effects.mean()), "ci95_pp": ci,
                                        "positive_lower_endpoint": ci[0] > 0, "wordings": by_view}
    name = "comparison" if len(roles) == 2 else "comparison_with_dense"
    write_json(REPORT / f"{name}.json", {"protocol_sha256": sha(LOCK), "functions": len(ids),
               "roles": list(roles), "counts": output, "paired": paired, "packets": pins})
    print(name, output, paired, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "compare", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--with-dense", action="store_true")
    args = cli.parse_args()
    plan = freeze()
    if args.mode == "freeze":
        print(sha(LOCK), plan["unique_functions"], plan["assertion_groups"], plan["caps"], flush=True)
    elif args.mode == "compare":
        compare(plan, ROLES if args.with_dense else PRIMARY)
    else:
        lease_path = native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            run(plan, args.mode, args.gpu)
