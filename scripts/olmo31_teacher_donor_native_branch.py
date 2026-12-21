"""Native fixed-B8 intervention using only sealed teacher-generated completion tokens."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from tokenizers import Tokenizer
import torch

from drydistill import generation
from scripts import eval_olmo31_ffn_tie_replication as completion
from scripts import olmo31_verified_program_branch as branch
from scripts import seal_olmo31_teacher_donor_development as source
from scripts.ifeval_run import sha, verify, write_json


REPORT = source.REPORT.with_name("olmo31_teacher_donor_native_branch")
WORK = source.PRIVATE.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
SOURCE_SHA = "6f627672b21e0787345aeef52e2a12d60d5d44138dc301a2b30e274ff2620882"
PARENT = Path("reports/delta_geometry/olmo31_native_math_holdout/role_readout_fit/model.json")
GROUPS = ("human", "signature")
DOSES = (1, 4, 8, 16)
STOPS = (100257, 100265)
BANNED = set(STOPS) | {100256, *range(100266, 100278)}
REPEATS = 3
BATCH = 8
PARAMETERS = 7_298_011_136
READ = source.read


def private_write(path, value):
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if WORK.stat().st_mode & 0o777 != 0o700 or path.parent != WORK:
        raise ValueError("Refusing to write sensitive records outside the locked private directory")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=WORK, delete=False) as fd:
        tmp = Path(fd.name)
        json.dump(value, fd, indent=2, ensure_ascii=False)
        fd.write("\n")
    tmp.replace(path)


def token_text(tok, ids):
    return tok.decode(ids, skip_special_tokens=False)


def tokenizer_pair(registry, parent):
    teacher = registry["physical_teacher_controls"]["teacher"]
    tpath = Path(teacher["path"]) / "tokenizer.json"
    rpath = Path(parent["path"]) / "tokenizer.json"
    verify(tpath, teacher["tokenizer_sha256"])
    verify(rpath, parent["metadata"]["tokenizer.json"])
    return Tokenizer.from_file(str(tpath)), Tokenizer.from_file(str(rpath))


def eligible_window(teacher, recipient, row):
    ids = row["teacher"]["tokens"]
    extent = row["source_extent"]
    full = token_text(teacher, ids).encode()
    left, right = extent["scored_continuation_byte_span"]
    if len(full) != extent["native_decoded_bytes"] or sha256(full[left:right]).hexdigest() != extent["scored_continuation_sha256"]:
        raise ValueError("Archived scored program extent changed")
    end = 0
    for k in range(len(ids), 0, -1):
        text = token_text(teacher, ids[:k]).encode()
        if len(text) <= right and full.startswith(text):
            end = k
            break
    if extent["exact_scored_token_prefix_length"] is not None and end != extent["exact_scored_token_prefix_length"]:
        raise ValueError("Archived token cut changed")
    first = 0
    for i, token in enumerate(ids[:end//2]):
        before = token_text(teacher, ids[:i]).encode()
        if len(before) < left:
            first = i+1
        text = token_text(teacher, ids[:i+1])
        if token in BANNED or token_text(recipient, ids[:i+1]) != text or "```" in text or "<|end" in text:
            return first, i
        if generation.CODE_END.search(text):
            return first, i
    return first, end//2


def build_groups(archived, registry, parent):
    teacher, recipient = tokenizer_pair(registry, parent)
    rows = {group: [] for group in GROUPS}
    for old, named in zip(archived["donors"], registry["entries"], strict=True):
        if old["manifest_entry"] != named["manifest_entry"] or source.digest(old["input_ids"]) != named["prompt_ids_sha256"]:
            raise ValueError("Donor identity or native source prompt changed")
        ids = old["input_ids"]
        if ids != recipient.encode(old["prompt"], add_special_tokens=False).ids:
            raise ValueError("Cannot reuse the original donor input IDs in this recipient")
        if ids != teacher.encode(old["prompt"], add_special_tokens=False).ids or source.digest(old["teacher"]["tokens"]) != named["teacher_tokens_sha256"]:
            raise ValueError("The archived native token inputs or body changed")
        group = "human" if old["group"] == "full_humaneval_b24" else "signature"
        first, limit = eligible_window(teacher, recipient, old)
        case = {k: old[k] for k in ("input_ids", "prompt", "question", "tests")}
        case.update(id=old["manifest_entry"], source_id=old["id"], task="humaneval")
        rows[group].append({"case": case, "group": group, "source_group": old["group"],
                            "historical_control": old["causal"] is not None,
                            "reference_tokens": old["teacher"]["tokens"][:limit], "first_edit": first})
    return rows


def freeze():
    verify(source.LOCK, SOURCE_SHA)
    registry = READ(source.LOCK)
    verify(source.BODY, registry["private_payload_sha256"])
    parent = READ(PARENT)
    verify(parent["external_receipt"], parent["external_sha256"])
    external = READ(parent["external_receipt"])["models"][parent["external_key"]]
    direct = parent["model"]
    if (any(external[key] != direct[key] for key in ("path", "parameters", "shards")) or
            any(external["sidecars"][key] != value for key, value in direct["metadata"].items())):
        raise ValueError("Dense registered physical recipient changed")
    if parent["model"]["parameters"] != PARAMETERS:
        raise ValueError("Wrong parent parameter budget")
    rows = build_groups(READ(source.BODY), registry, parent["model"])
    if [len(rows[g]) for g in GROUPS] != [6, 6]:
        raise ValueError("Expected two fixed six-active B8 packs")
    plan = {
        "scope": "Development only. Archived Code3.1 actual continuations; no independent confirmation, "
                 "reference solutions or external scores enter the intervention or acceptance.",
        "sha256_by_path": {str(p): sha(p) for p in (Path(__file__), source.LOCK, PARENT,
                           Path(parent["external_receipt"]), Path(generation.__file__),
                           Path(completion.__file__), Path(branch.__file__),
                           Path("src/drydistill/olmo_fixed_shape_decode.py"),
                           Path("src/drydistill/_isolated_python.py"))},
        "private_source_sha256": registry["private_payload_sha256"], "parent": parent["model"],
        "batch": BATCH, "prompt_bucket": 64, "stops": list(STOPS), "doses": list(DOSES), "repeats": REPEATS,
        "groups": {
            "human": {"cap": 384, "context": 640, "prompt_width": 192, "boundary_every": None,
                      "source_decoder": "archived B24; preserved input IDs and EOS-only stop rule"},
            "signature": {"cap": 512, "context": 640, "prompt_width": 64, "boundary_every": 16,
                           "source_decoder": "archived B8; preserved input IDs and legacy program-boundary stop rule"},
        },
        "lanes": {g: [{"id": row["case"]["id"], "lane": i, "source_group": row["source_group"],
                       "historical_control": row["historical_control"],
                       "prompt_ids_sha256": source.digest(row["case"]["input_ids"]),
                       "teacher_prefix_limit_exclusive": len(row["reference_tokens"]),
                       "teacher_body_first_editable": row["first_edit"]}
                      for i, row in enumerate(rows[g])] for g in GROUPS},
        "action": "Follow only the common natural teacher/recipient prefix and causal teacher actions on that same "
                  "full history. In the first half of the archived scored continuation, switch only unequal "
                  "greedy choices up to the registered budget; never inject an EOS, reserved symbol, closing "
                  "fence, or canonical top-level stop token. Let the recipient decode all other steps.",
        "check": "Run the original isolated program scorer exactly three times for each output. For new strict "
                 "transfer require exact repeated native B8 baseline replay with zero test passes, nonzero actual "
                 "edits, three full-output passes, natural EOS and an unforced suffix whose removal yields zero "
                 "passes. Report natural boundary-stop, capped execution and prepassing partials separately.",
        "selection": "Per request choose the strict accepted branch with fewest actual changes, then earliest "
                     "last edit, then smallest registered budget. Freeze all 1/4/8/16 comparisons.",
    }
    REPORT.mkdir(exist_ok=True, parents=True)
    if LOCK.exists():
        if plan != READ(LOCK):
            raise ValueError("Existing branch protocol cannot be altered")
    else:
        write_json(LOCK, plan)
    print("protocol", sha(LOCK), flush=True)
    return plan


def source_plan():
    plan = READ(LOCK)
    for path, expected in plan["sha256_by_path"].items():
        verify(path, expected)
    verify(source.BODY, plan["private_source_sha256"])
    rows = build_groups(READ(source.BODY), READ(source.LOCK), plan["parent"])
    for group in GROUPS:
        if [row["case"]["id"] for row in rows[group]] != [row["id"] for row in plan["lanes"][group]]:
            raise ValueError("The registered case or lane changed")
    return plan, rows


def geometry(plan, group):
    return {"batch": plan["batch"], "shape": plan["groups"][group], "stops": plan["stops"]}


def load_model(plan, gpu, model_spec=None):
    spec = plan["parent"] if model_spec is None else model_spec
    if (spec["parameters"] != plan["parent"]["parameters"] or
            spec["metadata"]["tokenizer.json"] != plan["parent"]["metadata"]["tokenizer.json"]):
        raise ValueError("The physical model must preserve the recipient parameter count and tokenizer")
    for filename, digest in spec["metadata"].items():
        verify(Path(spec["path"]) / filename, digest)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    return branch.load({"parent": spec}, device)


def paths(dec, plan, group, rows, tok, dose):
    shape = plan["groups"][group]
    prompts = [row["case"]["input_ids"] for row in rows]
    n = len(rows)
    logits = dec.prefill(prompts, list(range(n)))
    answers, edits, finish = [[] for _ in rows], [[] for _ in rows], [None] * n
    pad = [0] * (plan["batch"] - n)
    stops = set(plan["stops"])
    period = shape["boundary_every"]
    for step in range(shape["cap"]):
        native = logits.argmax(-1).tolist()
        moves, offsets = [0] * n, [0] * n
        for i, row in enumerate(rows):
            if finish[i] is not None:
                continue
            token = native[i]
            donor = row["reference_tokens"]
            if len(edits[i]) < dose and row["first_edit"] <= step < len(donor) and answers[i] == donor[:step]:
                desired = donor[step]
                if token != desired:
                    edits[i].append({"step": step, "selected": desired, "native": token,
                                     "gap": float(logits[i, token]) - float(logits[i, desired])})
                    token = desired
            if token in stops:
                finish[i] = "eos"
                continue
            answers[i].append(token)
            cap = step + 1 == shape["cap"]
            if period and (cap or (step+1) % period == 0):
                if generation.early_stop(row["case"], token_text(tok, answers[i])):
                    finish[i] = "stop"
                    continue
            if cap:
                finish[i] = "length"
                continue
            moves[i], offsets[i] = token, len(prompts[i]) + step
        if all(finish):
            return [{"id": row["case"]["id"], "tokens": ids, "finish": why, "interventions": changes}
                    for row, ids, why, changes in zip(rows, answers, finish, edits, strict=True)]
        dec.step(moves + pad, offsets + pad)
        logits = dec.decode_logits[:n]
    raise ValueError("The registered decode cap did not close every lane")


def checker(group, tok, case, ids, repeats):
    decoded = token_text(tok, ids)
    fn = generation.score if group == "human" else completion.judge
    if group == "human":
        tally = [fn(case, decoded) for _ in range(repeats)]
    else:
        tally = [fn("code_completion", case, decoded) for _ in range(repeats)]
    return [trial["verdict"] for trial in tally]


def scores(plan, group, tok, rows, outputs, baseline=None):
    def review(task):
        i, (row, observed) = task
        repetitions = checker(group, tok, row["case"], observed["tokens"], plan["repeats"])
        passed = all(r == "pass" for r in repetitions)
        changes = observed["interventions"]
        fixed_len = changes[-1]["step"] + 1 if changes else 0
        tail = len(observed["tokens"]) - fixed_len
        strict = passed and observed["finish"] == "eos"
        partial = None
        fresh = baseline is not None and "pass" not in baseline[i]["verdicts"]
        if passed and fresh and changes:
            partial = checker(group, tok, row["case"], observed["tokens"][:fixed_len], plan["repeats"])
        novel = fresh and bool(changes) and tail > 0 and partial is not None and "pass" not in partial
        return observed | {"case": row["case"], "source_group": row["source_group"],
                           "historical_control": row["historical_control"],
                           "strict": strict, "executed": passed, "verdicts": repetitions,
                           "free_suffix_tokens": tail, "assisted_prefix_verdicts": partial,
                           "new_functional": novel, "accepted_strict": novel and strict}

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(review, enumerate(zip(rows, outputs, strict=True))))


def write_receipt(stem, plan, group, value, **extra):
    dest = WORK / f"{stem}.json"
    payload = {"protocol_sha256": sha(LOCK), "group": group, "shape": geometry(plan, group),
               "rows": value, **extra}
    private_write(dest, payload)
    records = [{k: row[k] for k in ("id", "source_group", "historical_control", "finish", "executed",
                                      "strict", "verdicts", "free_suffix_tokens", "new_functional",
                                      "accepted_strict", "assisted_prefix_verdicts")} |
               {"changed": len(row["interventions"]), "steps": [x["step"] for x in row["interventions"]],
                "generated_tokens": len(row["tokens"])}
               for row in value]
    receipt = dict(protocol_sha256=sha(LOCK), group=group, raw=str(dest), raw_sha256=sha(dest),
                   records=records, **extra)
    write_json(REPORT / f"{stem}.json", receipt)
    print(stem, "strict", sum(row["strict"] for row in value),
          "new", sum(row["accepted_strict"] for row in value), flush=True)
    return receipt


def read_receipt(stem):
    receipt = READ(REPORT / f"{stem}.json")
    verify(LOCK, receipt["protocol_sha256"])
    verify(receipt["raw"], receipt["raw_sha256"])
    return READ(receipt["raw"])


@torch.inference_mode()
def probe(plan, group, rows, gpu):
    model, tok = load_model(plan, gpu)
    decoder = branch.construct_decoder(model, geometry(plan, group))
    key = f"{group}_00"
    if (REPORT / f"{key}.json").is_file():
        baseline = read_receipt(key)["rows"]
    else:
        initial = paths(decoder, plan, group, rows, tok, 0)
        repeat = paths(decoder, plan, group, rows, tok, 0)
        if initial != repeat:
            raise ValueError("Natural native B8 paths are not exact across repeated prefill/decode")
        baseline = scores(plan, group, tok, rows, initial)
        write_receipt(key, plan, group, baseline, dose=0, repeated_native_match=True)
    for dose in plan["doses"]:
        key = f"{group}_{dose:02}"
        if (REPORT / f"{key}.json").is_file():
            read_receipt(key)
            continue
        generated = paths(decoder, plan, group, rows, tok, dose)
        for raw, base in zip(generated, baseline, strict=True):
            if not raw["interventions"]:
                if (raw["tokens"], raw["finish"]) != (base["tokens"], base["finish"]):
                    raise ValueError("A zero-intervention lane diverged from the native replay")
        result = scores(plan, group, tok, rows, generated, baseline)
        write_receipt(key, plan, group, result, dose=dose)


@torch.inference_mode()
def model_score(plan, group, rows, gpu, model_spec, role):
    """Cold 0-intervention endpoint. Uses identical lanes, caps, stopping and scoring."""
    model, tok = load_model(plan, gpu, model_spec)
    dec = branch.construct_decoder(model, geometry(plan, group))
    output = paths(dec, plan, group, rows, tok, 0)
    judged = scores(plan, group, tok, rows, output)
    return write_receipt(f"{role}_{group}", plan, group, judged, dose=0, model_spec=model_spec)


def compare(plan):
    all_records, accepted, prose = {}, {}, []
    for group in GROUPS:
        table = {dose: read_receipt(f"{group}_{dose:02}")["rows"] for dose in (0, *plan["doses"])}
        snapshots = []
        for dose, results in table.items():
            snapshots.append({"dose": dose, "execution": sum(q["executed"] for q in results),
                              "strict": sum(q["strict"] for q in results),
                              "new_functional": sum(q["new_functional"] for q in results),
                              "new_strict": sum(q["accepted_strict"] for q in results),
                              "finish": dict(Counter(q["finish"] for q in results))})
        for i, base in enumerate(table[0]):
            alternatives = [(dose, table[dose][i]) for dose in plan["doses"]]
            passing = [(dose, row) for dose, row in alternatives if row["accepted_strict"]]
            if passing:
                dose, chosen = min(passing, key=lambda q: (len(q[1]["interventions"]),
                                                            q[1]["interventions"][-1]["step"], q[0]))
                accepted[base["id"]] = {"case": base["case"], "group": group,
                                        "geometry": geometry(plan, group), "lane": i, "dose": dose,
                                        "natural": base, "witness": chosen}
            all_records[base["id"]] = {"group": group, "historical_control": base["historical_control"],
                                        "base_strict": base["strict"], "base_executed": base["executed"],
                                        "strict_doses": [dose for dose, row in passing],
                                        "functional_doses": [dose for dose, row in alternatives if row["new_functional"]],
                                        "selected_dose": accepted[base["id"]]["dose"] if passing else None}
        prose.append({"group": group, "by_dose": snapshots})
    payload = WORK / "accepted.json"
    private_write(payload, {"protocol_sha256": sha(LOCK), "accepted": accepted})
    result = {"protocol_sha256": sha(LOCK), "accepted_bundle": str(payload), "accepted_sha256": sha(payload),
              "summary": prose, "requests": all_records, "accepted_strict": len(accepted),
              "accepted_previously_used": sum(x["witness"]["historical_control"] for x in accepted.values())}
    write_json(REPORT / "comparison.json", result)
    print("accepted", sorted(accepted), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("compare")
    probe_parser = sub.add_parser("probe")
    model_parser = sub.add_parser("model-score")
    for command in (probe_parser, model_parser):
        command.add_argument("group", choices=GROUPS)
        command.add_argument("--gpu", type=int, required=True)
    model_parser.add_argument("--role", required=True)
    model_parser.add_argument("--receipt", type=Path, required=True)
    model_parser.add_argument("--key", default="model")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
        return
    plan, rows = source_plan()
    if args.command == "compare":
        compare(plan)
    elif args.command == "probe":
        probe(plan, args.group, rows[args.group], args.gpu)
    else:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", args.role):
            raise ValueError("Invalid immutable external role label")
        model_spec = READ(args.receipt)[args.key]
        registry = REPORT / f"model_{args.role}.json"
        frozen = {"protocol_sha256": sha(LOCK), "model": model_spec,
                  "external_receipt": str(args.receipt), "external_sha256": sha(args.receipt)}
        if registry.exists() and READ(registry) != frozen:
            raise ValueError("External role already enrolled with different weights")
        if not registry.exists():
            write_json(registry, frozen)
        result = f"{args.role}_{args.group}"
        if (REPORT / f"{result}.json").is_file():
            read_receipt(result)
        else:
            model_score(plan, args.group, rows[args.group], args.gpu, model_spec, args.role)


if __name__ == "__main__":
    main()
