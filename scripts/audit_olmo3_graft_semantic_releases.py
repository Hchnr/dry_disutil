"""Compare local executable semantic edits to intact donor continuations on revealed prompts."""

import argparse
import difflib
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo3_archive_prefix_bridge as bridge
from scripts import eval_olmo3_graft_prompt_invariance as panel
from scripts import olmo3_graft_second_archive as second
from scripts.ifeval_run import sha, verify, write_json


graft, prior = panel.graft, panel.prior
REPORT = panel.REPORT / "semantic_releases"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"
SOURCES = {
    "prompt-invariance-slice-0": {
        "repair": (("range(i + 1, n)", "range(i, n)"), ("total == marker:", "total == marker % period:")),
        "foil": (("range(i + 1, n)", "range(i - 1, n)"), ("total == marker:", "total == marker % period:")),
    },
    "prompt-invariance-inventory-1": {
        "repair": (("if i != j:", "if i < j:"),),
        "symmetry": (("if i != j:", "if i > j:"),),
        "foil": (("if i != j:", "if i == j:"),),
    },
    "prompt-invariance-inventory-3": {
        "repair": (("for group1, group2 in groups:", "for group1, group2 in (groups,):"),),
        "foil": (("for group1, group2 in groups:", "for group1, group2 in (groups[0],):"),),
    },
}


def source_tapes():
    return {row["id"]: row["tokens"] for row in prior.pinned(second.REQUIREMENTS)["b1_selected"]
            if row["id"] in {graft.POSITIVE, graft.SHORT}}


def exact_swap(text, changes):
    for before, after in changes:
        if text.count(before) != 1:
            return None
        text = text.replace(before, after, 1)
    return text


def encode_continuation(tokenizer, original, revised, eos):
    """Keep native segmentation through the longest complete shared token prefix."""
    for end in range(len(original), -1, -1):
        prefix = tokenizer.decode(original[:end], skip_special_tokens=False)
        if not revised.startswith(prefix):
            continue
        tail = tokenizer.encode(revised[len(prefix):], add_special_tokens=False).ids
        candidate = [*original[:end], *tail]
        if tokenizer.decode(candidate, skip_special_tokens=False) == revised:
            return [*candidate, eos]
    raise ValueError("Retokenized continuation could not round-trip exactly")


def freeze(gpu):
    if LOCK.exists():
        frozen = prior.pinned(LOCK)
        if frozen["gpu"] != gpu:
            raise ValueError("Use the same preregistered native GPU")
        return frozen
    source = panel.freeze()
    spec = prior.READ(graft.MODEL)
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    cases = prior.READ(panel.CASES)
    paths = source_tapes()
    rows, pins = [], [Path(__file__), Path(bridge.__file__), panel.LOCK, panel.CASES, graft.MODEL, graft.FREE,
                       second.REQUIREMENTS, second.FREE]
    skip = []
    for shape in (4, 1):
        filename = f"{graft.ROLE}_b{shape}.json"
        receipt, raw = panel.REPORT / filename, panel.WORK / filename
        verify(raw, prior.READ(receipt)["raw_sha256"])
        pins.extend((receipt, raw))
        outputs = {row["id"]: row for row in prior.READ(raw)["rows"]}
        for case in cases:
            key = case["id"]
            if key not in SOURCES:
                continue
            archive = outputs[key]
            if archive["strict"] or archive["terminal"] not in source["stops"]:
                raise ValueError("The local semantic cases must be natural-EOS execution failures")
            original = archive["tokens"]
            text = tok.decode(original, skip_special_tokens=False)
            targets = {}
            for tag, edits in SOURCES[key].items():
                revised = exact_swap(text, edits)
                if revised is None:
                    break
                targets[tag] = encode_continuation(tok, original, revised, archive["terminal"])
            if len(targets) != len(SOURCES[key]):
                skip.append({"id": key, "shape": shape, "reason": "revealed native text did not use the frozen local syntax"})
                continue
            donor = paths[case["archive_origin"]]
            if case["setting"] != "same_name":
                origin, = (item for item in prior.pinned(graft.archive.LOCK)["cases"] if item["id"] == case["archive_origin"])
                donor_text = tok.decode(donor[:-1], skip_special_tokens=False)
                renamed = re.sub(rf"\b{re.escape(origin['function'])}\b", case["function"], donor_text)
                donor = encode_continuation(tok, donor[:-1], renamed, donor[-1])
            targets["full_donor"] = donor
            desired = {tag: prior.OLD.score(case, tok, case["input_ids"], words, set(source["stops"]))
                       for tag, words in targets.items()}
            if not all(result["strict"] == (tag != "foil") for tag, result in desired.items()):
                raise ValueError(f"The isolated semantic control or correct suffix failed for {key}/{shape}")
            mutable = set(prior.pinned(graft.REQUIREMENTS)["editable"])
            for tag, words in targets.items():
                if tag == "full_donor":
                    continue
                matcher = difflib.SequenceMatcher(None, original, words[:-1], autojunk=False)
                for mode, i0, i1, j0, j1 in matcher.get_opcodes():
                    if mode != "equal":
                        mutable.update(original[i0:i1])
                        mutable.update(words[j0:j1])
            batch, lane = bridge.group(cases, key)
            rows.append({"id": key, "batch": batch, "lane": lane, "shape": shape, "mutable": sorted(mutable),
                         "sealed_native": bridge.tokens(archive), "targets": targets,
                         "isolated_target_assertions": {tag: result["correct"] for tag, result in desired.items()}})
    if not rows:
        raise ValueError("Archived syntax supplied no eligible controls")
    frozen = {"pins": {str(path): sha(path) for path in pins}, "models": {graft.ROLE: spec}, "gpu": gpu,
              "cap": 192, "stops": source["stops"], "max_rank": 8, "max_gap": 3.0, "doses": [1, 2, 4],
              "local_rows": rows, "skipped": skip,
              "scope": "Revealed wording cases only. Compare local edits to the recipient's actual erroneous text "
                       "with an intact verified donor and a deliberately incorrect semantic foil. Same native "
                       "B1/B4 padding, native logit/mutability gate, release after budget or first blocker. "
                       "Never force EOS. Report any unlike prefix, intervention positions or unmatched dose."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, frozen)
    return frozen


@torch.inference_mode()
def screen(plan):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    results = []
    with prior.gpu_lease(plan["gpu"]) as device:
        net, tokenizer = prior.model(plan, graft.ROLE, device)
        for case in plan["local_rows"]:
            shape = case["shape"]
            settings = plan | {"mutable": case["mutable"]}
            native = bridge.generate(net, tokenizer, settings, case, shape, all_lanes=True)
            if native["tokens"] != case["sealed_native"]:
                raise ValueError("The previously revealed focal trace did not repeat in registered geometry")
            alternatives = {}
            for name, words in case["targets"].items():
                matched = bridge.compatible_segments(case["sealed_native"], words, tokenizer)
                if matched is None:
                    raise ValueError("The alternate schedule has no actual decision change")
                prefix, suffix = matched
                record = {"first_offset": len(prefix), "first_target": suffix[0], "tries": []}
                for dose in ([1] if name == "full_donor" else plan["doses"]):
                    result = bridge.generate(net, tokenizer, settings, case, shape,
                                             bridge=(prefix, suffix, dose, None))
                    record["tries"].append({"budget": dose, **result})
                    if result["strict"] or len(result["forced_steps"]) < dose:
                        break
                alternatives[name] = record
            results.append({"id": case["id"], "shape": shape, "native": native, "alternatives": alternatives})
            print("semantic release", case["id"], shape,
                  {name: [(len(x["forced_steps"]), x["strict"], x["blocker"]) for x in r["tries"]]
                   for name, r in alternatives.items()}, flush=True)
    outcome = {"pins": {str(LOCK): sha(LOCK)}, "results": results, "skipped": plan["skipped"]}
    write_json(OUTCOME, outcome)
    return outcome


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--freeze-only", action="store_true")
    args = cli.parse_args()
    protocol = freeze(args.gpu)
    print("registered paths", [(x["id"], x["shape"]) for x in protocol["local_rows"]],
          "skipped", protocol["skipped"], flush=True)
    if not args.freeze_only:
        screen(protocol)
