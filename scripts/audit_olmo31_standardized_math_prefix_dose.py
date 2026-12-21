"""Use full native replay to measure how much donor prefix is needed on expert-only mathematics."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_standardized_math_teachers as teachers
from scripts import eval_olmo31_standardized_math_fusion as merged
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

REPORT = merged.REPORT / "prefix_dose"
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
DOSES = (1, 8, 32, 128)


def freeze():
    p = merged.freeze()
    if LOCK.exists():
        lock = teachers.read(LOCK)
        for file, digest in lock["sources"].items():
            verify(Path(file), digest)
        return p, lock
    sources = (Path(__file__), Path(merged.__file__), merged.LOCK, teachers.LOCK)
    lock = {"sources": {str(path): sha(path) for path in sources}, "doses": DOSES,
            "qualify": "Require exact donor number and real EOS while the original fusion lacks the exact number. "
                       "At the first different ordinary token, freeze nested donor prefixes and equal-length own "
                       "prefixes that still leave generation budget. Exclude a donor prefix already scored correct, "
                       "both before and after parsing the standardized answer line. Report outcome-level comparisons "
                       "and strictly verified rescues only when the own replay reproduces the original full output."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    return p, lock


def raw_rows(p, role):
    is_fusion = role == "fixed_masked"
    path = (merged.WORK if is_fusion else teachers.WORK) / f"{role}.json"
    raw = teachers.read(path)
    verify(merged.LOCK if is_fusion else teachers.LOCK, raw["protocol_sha256"])
    if raw["model"] != p["models"][role] or raw["role"] != role or len(raw["rows"]) != len(p["cases"]):
        raise ValueError(f"Incorrect baseline role or incomplete coverage: {role}")
    rows = {r["id"]: r for r in raw["rows"]}
    if rows.keys() != {case["id"] for case in p["cases"]}:
        raise ValueError("Baseline extras or missing rows")
    return rows, sha(path)


def select(p, lock, rows, tok):
    candidates = []
    reserved = set(p["reserved_aliases"]) | set(p["stops"])
    for case in p["cases"]:
        key = case["id"]
        own = rows["fixed_masked"][key]
        if own["exact"]:
            continue
        for role in teachers.ROLES:
            donor = rows[role][key]
            if not donor["strict"]:
                continue
            first = next((i for i, (a, b) in enumerate(zip(own["tokens"], donor["tokens"])) if a != b), None)
            for dose in lock["doses"]:
                if first is None:
                    continue
                cut = first + dose
                if cut >= min(len(own["tokens"]), len(donor["tokens"]), p["cap"]):
                    continue
                prefix, opposite = donor["tokens"][:cut], own["tokens"][:cut]
                if reserved.intersection(prefix) or reserved.intersection(opposite):
                    continue
                scored = teachers.mark(case, tok, prefix, "length")
                if scored["exact"] or scored["standardized_exact"]:
                    continue
                candidates.append({"id": f"{key}/{role}/{dose}", "case": case, "role": role, "cut": cut,
                                   "first": first, "dose": dose, "donor": prefix, "own": opposite})
    return candidates


@torch.inference_mode()
def run(device):
    p, lock = freeze()
    if OUT.exists():
        verify(LOCK, teachers.read(OUT)["protocol_sha256"])
        return
    loaded = {role: raw_rows(p, role) for role in merged.ROLES}
    rows = {role: pair[0] for role, pair in loaded.items()}
    spec = p["models"]["fixed_masked"]
    path = Path(spec["path"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    cases = select(p, lock, rows, tok)
    write_json(REPORT / "selected.json",
               {"protocol_sha256": sha(LOCK), "arms": cases, "raw_sha256": {r: q[1] for r, q in loaded.items()}})
    result = {}
    if cases:
        for name, digest in spec["shards"].items():
            verify(path / name, digest)
        torch.cuda.set_device(device)
        torch.set_num_threads(4)
        model = load_checkpoint(path, device)
        start = monotonic()
        with decoder_layer_rope():
            decoder = Decoder(model, batch=p["batch"], context=p["context"])
            for arm in ("own", "donor"):
                items = [(case, case["case"]["input_ids"] + case[arm], p["cap"] - case["cut"]) for case in cases]
                witness = teachers.WitnessTokenizer(tok)
                scored = {}
                for data, _, count, finish in decoder.generate(items, p["stops"], witness, lambda *_: False):
                    tokens = list(witness.ids)
                    if len(tokens) != count or (finish == "length") != (count == p["cap"] - data["cut"]):
                        raise ValueError("The paired replay token budget changed")
                    local = teachers.mark(data["case"], tok, data[arm] + tokens, finish)
                    scored[data["id"]] = local
                    if len(scored) % 6 == 0:
                        print(arm, len(scored), len(cases), round(monotonic() - start, 1), flush=True)
                if scored.keys() != {case["id"] for case in cases}:
                    raise ValueError("Missing paired replay outputs")
                result[arm] = scored
    summaries, histogram = [], Counter()
    for case in cases:
        key = case["id"]
        own, donor = (result[role][key] for role in ("own", "donor"))
        before = rows["fixed_masked"][case["case"]["id"]]
        exact = own["tokens"] == before["tokens"] and own["finish"] == before["finish"]
        support = exact and donor["strict"]
        summaries.append({"id": key, "force_donor_tokens_after_fork": case["dose"], "first_disagreement": case["first"],
                          "exact_own_replay": exact, "verified_rescue": support, "donor": donor, "own": own})
        histogram[case["dose"], "trials"] += 1
        histogram[case["dose"], "exact_own"] += int(exact)
        histogram[case["dose"], "verified_rescue"] += int(support)
        histogram[case["dose"], "donor_strict"] += int(donor["strict"])
    table = {dose: {kind: histogram[dose, kind] for kind in ("trials", "exact_own", "verified_rescue", "donor_strict")}
             for dose in lock["doses"]}
    write_json(OUT, {"protocol_sha256": sha(LOCK), "selection_sha256": sha(REPORT / "selected.json"),
                     "dose_table": table, "rows": summaries})
    print(table, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    stages.add_parser("run").add_argument("device")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.device)
