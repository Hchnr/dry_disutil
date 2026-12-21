"""Seal archived Code3.1 Python donors without generation or execution scoring."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

from tokenizers import Tokenizer

from scripts.ifeval_run import sha, verify, write_json

REPO = Path("reports/delta_geometry")
TEMP = Path("/tmp/dry_disutil_20261218")
REPORT = REPO / "olmo31_teacher_donor_development"
PRIVATE = TEMP / REPORT.name
LOCK = REPORT / "protocol.json"
BODY = PRIVATE / "donors.json"
HUMAN_FILE = Path("data/diagnostics/humaneval.jsonl")
MODEL = {"teacher": Path("data/models/olmo-code31"), "control": Path("data/models/olmo-math31")}
HUMAN = (70, 90, 113, 114, 136, 158)
AUTHORS = (("code_signature", "only_common_unique"), ("code_alternate", "longest_plateau"))
SHORT = {"letter_positions/end": (27, 1), "open_positions/end": (7, 1),
         "open_positions/start": (1, 1), "ready_positions/start": (5, 4)}
BOUNDARY = re.compile(r"\n(?:class |def |#|if __name__|print\(|@|```)")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def unique(root, pattern):
    paths = list(root.rglob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one archived source for {pattern}, found {len(paths)}")
    return paths[0]


class Evidence:
    def __init__(self):
        self.public = {}
        self.private = {}

    def pin(self, path, expected=None, alias=None):
        path = Path(path)
        hash_value = sha(path)
        if expected is not None:
            verify(path, expected)
        if alias is None:
            self.public[str(path)] = hash_value
        else:
            self.private[alias] = {"path": str(path), "sha256": hash_value}
        return path


def teachers(evidence):
    models, tokenizers = {}, {}
    for arm, root in MODEL.items():
        source = read(evidence.pin(root / "source.json"))
        config = read(evidence.pin(root / "config.json"))
        t = evidence.pin(root / "tokenizer.json")
        models[arm] = {"path": str(root), "repo": source["repo"], "revision": source["revision"],
                       "tokenizer_sha256": sha(t), "pad_id": config["pad_token_id"],
                       "parameter_count": 7_298_011_136}
        tokenizers[arm] = Tokenizer.from_file(str(t))
    return models, tokenizers


def input_ids(tok, prompt, archived=None):
    x = tok["teacher"].encode(prompt, add_special_tokens=False).ids
    y = tok["control"].encode(prompt, add_special_tokens=False).ids
    if x != y or (archived is not None and archived != x):
        raise ValueError("Same-interface teacher input IDs did not match")
    return x


def score_body_metadata(tokenizer, ids, use_think_delimiter):
    """Describe the legacy grader's source extent, without executing any code."""
    text = tokenizer.decode(ids, skip_special_tokens=False)
    start = text.rfind("</think>") + len("</think>") if use_think_delimiter and "</think>" in text else 0
    after = text[start:]
    stop = BOUNDARY.search(after)
    before = stop.start() if stop else len(after)
    program = after[:before]
    span = [len(text[:start].encode()), len(text[:start+before].encode())]
    # Match exact native tokens if the archived text cut was on a token boundary.
    # On a split token, retain the original full stream and the independently known byte span.
    cut = None
    if start == 0:
        for n in range(len(ids), -1, -1):
            if tokenizer.decode(ids[:n], skip_special_tokens=False) == program:
                cut = n
                break
    return {"native_decoded_bytes": len(text.encode()), "scored_continuation_byte_span": span,
            "scored_continuation_sha256": sha256(program.encode()).hexdigest(),
            "exact_scored_token_prefix_length": cut,
            "source_extraction": "split at canonical top-level code boundary after final thinking delimiter"
            if use_think_delimiter else "split at canonical top-level code boundary"}


def verified_target(kind, case, inp, a, b, geom, tok, proof, action=None):
    if not a["correct"] or b["correct"]:
        raise ValueError(f"Archive no longer contains a Code-only execution success for {case['id']}")
    rep = case.get("entry", case.get("pair", case["id"].rsplit("/", 1)[-1]))
    meta = score_body_metadata(tok["teacher"], a["tokens"], kind != "full_humaneval_b24")
    return {"group": kind, "id": case["id"], "function": rep,
            "prompt": case.get("prompt", case["question"]), "question": case["question"],
            "tests": case["tests"], "input_ids": inp, "geometry": geom, "attestation": proof,
            "teacher": a, "control": b, "source_extent": meta, "causal": action}


def roster(evidence):
    protocol = evidence.pin(unique(REPO, "official_guard_disjoint/protocol.json"))
    cfg = read(protocol)
    rows = read(evidence.pin(unique(TEMP, "official_guard_disjoint/cases.json"), cfg["cases_sha256"],
                             "prior_official_guard_case_registry"))
    public_ids = {q["id"] for q in rows["code_completion"]}
    if len(public_ids) != 36 or public_ids != {q["id"] for q in rows["code_closed"]}:
        raise ValueError("The selected 36 official code IDs changed")
    ancestry = {q for ids in cfg["exclusions"].values() for q in ids
                if isinstance(q, str) and q.startswith("HumanEval/")}
    fit_lock = evidence.pin(REPO / "olmo31_verified_stub_branch/readout/protocol.json")
    fit = read(fit_lock)
    old, = (f for f in fit["pins"] if f.endswith("/author_holdout/rows.json"))
    old_code = read(evidence.pin(old, fit["pins"][old], "current_body_old_author_case_registry"))
    function_names = {q["id"].rsplit("/", 1)[-1] for items in old_code.values() for q in items}
    if len(function_names) != 24:
        raise ValueError("Unexpected current body developmental origin")
    return public_ids, ancestry, function_names


def human(evidence, tok, model, exclude):
    path = evidence.pin(unique(REPO, "humaneval_guard_protocol.json"))
    p = read(path)
    root = path.parent
    geometry_roles = read(evidence.pin(root / "protocol.json"))["models"]
    for arm, name in (("teacher", "code31"), ("control", "math31")):
        if (geometry_roles[name]["revision"] != model[arm]["revision"] or
            geometry_roles[name]["tokenizer_sha256"] != model[arm]["tokenizer_sha256"]):
            raise ValueError("HumanEval archive resolves to another raw teacher")
        model[arm]["shards"] = geometry_roles[name]["shards"]
    dataset = [json.loads(q) for q in evidence.pin(HUMAN_FILE, p["pins"][str(HUMAN_FILE)]).read_text().splitlines()]
    ids = [q["id"] for q in dataset]
    if ids != p["case_ids"] or len(dataset) != 164:
        raise ValueError("The full HumanEval prompt and batch order changed")
    packed = [input_ids(tok, case["question"]) for case in dataset]
    by_role, proofs = {}, {}
    for arm, name in (("teacher", "code31"), ("control", "math31")):
        proof = evidence.pin(root / f"{name}_humaneval_guard.json")
        record = read(proof)
        verify(path, record["pins"][str(path)])
        if name != record["role"] or [q["id"] for q in record["rows"]] != ids:
            raise ValueError("HumanEval evidence used another role or case order")
        by_role[arm] = {q["id"]: q for q in record["rows"]}
        proofs[arm] = str(proof)
    passed = [key for key in ids if key not in exclude and
              by_role["teacher"][key]["correct"] and by_role["teacher"][key]["score"] == "pass" and
              by_role["teacher"][key]["eos"] and not by_role["control"][key]["correct"] and
              by_role["control"][key]["eos"] and by_role["control"][key]["score"] == "wrong"]
    wanted = [f"HumanEval/{i}" for i in HUMAN]
    if set(wanted) != set(passed):
        raise ValueError("The exact registered natural-EOS teacher-only development subset changed")
    result = []
    for key in wanted:
        i = ids.index(key)
        begin = i // p["batch"] * p["batch"]
        lengths = [len(q) for q in packed[begin:begin+p["batch"]]]
        geom = {"decoder": "native BF16 masked left-padding with Transformers generate",
                "physical_batch": p["batch"], "actual_packet_items": len(lengths), "lane": i-begin,
                "packet_start": begin, "input_width": max(lengths), "left_pad_width": max(lengths)-len(packed[i]),
                "pad_id": model["teacher"]["pad_id"], "stops": p["tokens_stopping"], "cap": p["cap"],
                "positioned_under_original_olmo_layer_rope": True}
        pair = [by_role[r][key] | {"verdict": by_role[r][key]["score"],
                                 "finish": "eos" if by_role[r][key]["eos"] else "length"}
                for r in ("teacher", "control")]
        result.append(verified_target("full_humaneval_b24", dataset[i], packed[i], *pair, geom, tok,
                      {"protocol": str(path), "native_execution_attestations": proofs}))
    return result


def authors(evidence, tok, model):
    root = REPO / "olmo31_ffn_tie_rounding/teacher_branch/code_writeback_confirmation"
    lock = evidence.pin(root / "protocol.json")
    p = read(lock)
    registry = read(evidence.pin(TEMP / root.relative_to(REPO) / "cases.json", p["cases_sha256"],
                                 "matched_author_code_case_registry"))
    roles = {"teacher": "code", "control": "math31"}
    manifests = {}
    for arm, role in roles.items():
        f = evidence.pin(root / f"{role}_model.json")
        rec = read(f)
        verify(lock, rec["protocol_sha256"])
        if rec["model"]["shards"] != model[arm]["shards"] or rec["model"]["metadata"]["tokenizer.json"] != model[arm]["tokenizer_sha256"]:
            raise ValueError("The matched author archive used a different raw teacher")
        manifests[arm] = f
    result = []
    for view, name in AUTHORS:
        rows = registry[view]
        n, case = next((i, q) for i, q in enumerate(rows) if q["id"].rsplit("/", 1)[-1] == name)
        ids = input_ids(tok, case["prompt"], case["input_ids"])
        start = n // p["batch"] * p["batch"]
        pair, checks = [], {}
        order = {q["id"] for q in rows[start:start+p["batch"]]}
        for arm, role in roles.items():
            f = evidence.pin(root / f"{role}_{view}_{start:02d}.json")
            raw = read(f)
            verify(lock, raw["protocol_sha256"])
            verify(manifests[arm], raw["model_receipt_sha256"])
            packet = read(evidence.pin(raw["path"], raw["sha256"], f"matched_author_{view}_{arm}_outputs"))
            if {q["id"] for q in packet} != order or len(packet) != len(order):
                raise ValueError("An author-code packet changed its frozen IDs")
            pair.append(next(q for q in packet if q["id"] == case["id"]))
            checks[arm] = str(f)
        if any(q["finish"] != "eos" for q in pair) or pair[1]["verdict"] != "wrong":
            raise ValueError("The author code body was not a matched natural EOS / assertion contrast")
        geom = {"decoder": "native BF16 FixedShapeDecoder with code_completion boundary stop",
                "physical_batch": p["batch"], "actual_packet_items": len(order), "lane": n-start,
                "packet_start": start, "stops": p["stops"], **p["shapes"][view],
                "prompt_bucket_multiple": 64, "view": view}
        result.append(verified_target("matched_author_b8", case, ids, *pair, geom, tok,
                     {"protocol": str(lock), "native_execution_attestations": checks}))
    return result


def natural(evidence, tok, model):
    root = unique(REPO, "new_role_pairs/natural_sources/protocol.json").parent
    lock = evidence.pin(root.parent / "protocol.json")
    choose = evidence.pin(root / "protocol.json")
    p, trial = read(lock), read(choose)
    result_file = evidence.pin(root / "result.json")
    proved = read(result_file)
    verify(choose, proved["protocol_sha256"])
    if set(proved["original_wins"]) != SHORT.keys() or set(trial["selected"]) != SHORT.keys():
        raise ValueError("Natural role donor selection no longer matches the archive")
    ancestor = evidence.pin(root / "weight_transfer/protocol.json")
    if set(read(ancestor)["causal_prefixes"]) != SHORT.keys():
        raise ValueError("Archived earlier weight-transfer provenance changed")
    registry = read(evidence.pin(unique(TEMP, "new_role_pairs/cases.json"), p["cases_sha256"],
                                 "short_action_role_case_registry"))
    histories, files = {}, {}
    for arm, role in (("teacher", "code31"), ("control", "anchor")):
        receipt = evidence.pin(root.parent / role / "natural.json")
        f = read(receipt)
        replay = evidence.pin(root / f"{role}.json")
        checked = read(replay)
        verify(lock, f["protocol_sha256"])
        verify(choose, checked["protocol_sha256"])
        if (f["checkpoint"]["shards"] != model[arm]["shards"] or checked["checkpoint"] != f["checkpoint"]):
            raise ValueError("Natural replay used a different native checkpoint")
        histories[arm] = read(evidence.pin(f["raw"], f["raw_sha256"], f"short_action_{arm}_natural_outputs"))
        if any(q["applied"] for q in histories[arm].values()):
            raise ValueError("The raw teacher or control outputs have forced tokens")
        if checked["cases"].keys() != SHORT.keys():
            raise ValueError("The archived natural replay verified a different set")
        if any(checked["cases"][k]["natural_pass"] != histories[arm][k]["correct"] or
               checked["cases"][k]["tokens"] != len(histories[arm][k]["tokens"]) for k in SHORT):
            raise ValueError("The raw witness does not match exact unforced replay attestations")
        files[arm] = str(receipt)
    width = (max(len(row["input_ids"]) for row in registry)+63)//64*64
    cap = p["limits"]["code_completion"]
    context = (width+cap+127)//128*128
    records = []
    for n, case in enumerate(registry):
        key = case["id"]
        if key not in SHORT:
            continue
        ids = input_ids(tok, case["question"], case["input_ids"])
        teacher, math = (histories[a][key] for a in ("teacher", "control"))
        step, size = SHORT[key]
        a, b = teacher["tokens"], math["tokens"]
        if a[:step] != b[:step] or a[step] == b[step] or step+size > len(a)//2:
            raise ValueError("The recorded native common history or incomplete action segment changed")
        proof = proved["by_prompt"][key]
        shortest = min(int(n) for n, good in proof["same_history_code_action"].items() if good)
        if step != proof["pivot"] or size != shortest:
            raise ValueError("The prefix does not match the shortest archived working span")
        action = {"common_generated_ids": a[:step], "pivot_zero_based": step,
                  "shortest_tested_correct_action_ids": a[step:step+size],
                  "windows_and_attested_execution": proof["same_history_code_action"],
                  "previously_used_in_archived_weight_transfer": True}
        shape = {"decoder": "native BF16 SpliceDecoder, natural arm with no applied tokens",
                 "physical_batch": p["batch"], "queue_position": n, "queue_items": len(registry),
                 "prompt_bucket_multiple": 64, "prompt_width": width, "context": context, "cap": cap,
                 "stops": p["stops"]}
        records.append(verified_target("short_action_b8", case, ids, teacher, math, shape, tok,
             {"protocol": str(lock), "native_execution_attestations": files,
              "causal_attestation": str(result_file), "older_fit_reuse": str(ancestor)}, action))
    return records


def save_private(rows):
    if BODY.exists():
        if BODY.stat().st_mode & 0o777 != 0o600 or read(BODY) != rows:
            raise ValueError("The existing sealed private payload changed")
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=PRIVATE, delete=False) as f:
        tmp = Path(f.name)
        json.dump(rows, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(BODY)


def seal():
    evidence = Evidence()
    evidence.pin(Path(__file__).resolve())
    model, tok = teachers(evidence)
    public, ancestor, old_author = roster(evidence)
    records = (human(evidence, tok, model, public | ancestor) +
               authors(evidence, tok, model) + natural(evidence, tok, model))
    names = {q["function"] for q in records}
    if len(records) != 12 or len(names) != 11 or names & old_author:
        raise ValueError("The requests do not give 11 distinct functions outside the current old author fit")
    if any(set(q["input_ids"]) & {100256, *range(100266,100276)} for q in records):
        raise ValueError("A teacher-only reserved vocabulary ID entered a shared donor prompt")
    for source in model.values():
        if source["pad_id"] != model["teacher"]["pad_id"]:
            raise ValueError("Raw teachers disagreed on masked padding semantics")
    for n, row in enumerate(records, 1):
        row["manifest_entry"] = f"donor-{n:02d}"
    payload = {"mode": "private development traces only", "donors": records,
               "source_private_receipts": evidence.private,
               "future_exclusions": {"underlying_function_names": sorted(names),
                   "case_ids": [q["id"] for q in records],
                   "prompt_token_digests": [digest(q["input_ids"]) for q in records]}}
    PRIVATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    if PRIVATE.stat().st_mode & 0o777 != 0o700:
        raise ValueError("The development payload directory is not private")
    save_private(payload)
    by_group = Counter(q["group"] for q in records)
    proof = {"scope": "Development donor traces from preexisting native, actual Code3.1 executions where raw "
                      "Math3.1 failed under the same prompt. Only archived attestations were read. "
                      "No inference, scoring, or reference implementation is used for the donor token stream. "
                      "The four archived short-action cases are positive controls for the current project; "
                      "their recorded actions were previously used in a different weight-transfer branch.",
             "receipt_sha256": evidence.public,
             "source_private_receipt_sha256": {k: v["sha256"] for k, v in evidence.private.items()},
             "physical_teacher_controls": model, "private_payload": str(BODY), "private_payload_sha256": sha(BODY),
             "requests": len(records), "underlying_functions": len(names), "requests_by_group": dict(by_group),
             "native_finish": dict(Counter(q["teacher"]["finish"] for q in records)),
             "old_explicit_official_exclusion_counts": {"prior_public_code_ids": len(public),
                                                       "documented_ancestor_humaneval_ids": len(ancestor),
                                                       "current_author_development_functions": len(old_author)},
             "entries": [{"manifest_entry": q["manifest_entry"], "group": q["group"], "geometry": q["geometry"],
                     "prompt_ids_sha256": digest(q["input_ids"]), "teacher_tokens_sha256": digest(q["teacher"]["tokens"]),
                     "teacher_generated_tokens": len(q["teacher"]["tokens"]), "teacher_finish": q["teacher"]["finish"],
                     "teacher_verdict": q["teacher"]["verdict"], "math_verdict": q["control"]["verdict"],
                     "native_scored_token_prefix_length": q["source_extent"]["exact_scored_token_prefix_length"],
                     "older_weight_transfer_reuse": q["causal"] is not None,
                     **({"short_action_pivot": q["causal"]["pivot_zero_based"],
                         "short_action_length": len(q["causal"]["shortest_tested_correct_action_ids"])}
                        if q["causal"] else {})} for q in records],
             "exclusions": "Keep all manifest underlying functions, alternate interfaces of those functions, "
                           "registered IDs and prompt-token digests out of any independent confirmation afterward. "
                           "The HumanEval members exclude all 36 selected old official code IDs and the explicit "
                           "historical HumanEval fit and inherited guard exclusion IDs. All 11 functions are outside "
                           "the current released 24-function body-source development bank. Public familiarity and "
                           "unrecorded pretraining exposure are separate from these manifest-level exclusions. "
                           "No scores from the prospective 24 or the separate 36-function confirmation bank, "
                           "and no arithmetic cases, enter the construction."}
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and read(LOCK) != proof:
        raise ValueError("Public donor protocol changed")
    if not LOCK.exists():
        write_json(LOCK, proof)
    print(sha(LOCK), sha(BODY), len(records), len(names), dict(by_group), flush=True)


if __name__ == "__main__":
    seal()
