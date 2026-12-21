"""Test mean prompt-effect transfer at the same verified Python declaration."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_branch_replay import BranchBuffers, BranchReplayDecoder, BranchSplice
from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_clause_signature_state as state
from scripts import eval_olmo31_paired_body_blind as blind
from scripts.ifeval_run import sha, verify, write_json

READ = state.READ
REPORT = state.REPORT / "shared_clause_effect"
WORK = state.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = WORK / "rows.json"
DEVELOPMENT = "development"
HELD = "independent"
GROUP = "code_full_b"
DEPTH = 15


def prompt_pair(tok, original, first, replacement, width):
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    text = original["prompt"]
    if not text.startswith(first + "\n\n"):
        raise ValueError("The matched-position prompt opening changed")
    revised = replacement + text[len(first):]
    ids, updated = original["input_ids"], encode(revised)
    if (ids != encode(text) or len(updated) != len(ids)
            or ids[width:] != updated[width:] or ids[:width] == updated[:width]):
        raise ValueError("The neutral instruction changed the shared suffix")
    signature, name = state.ladder.stub_for(original)
    seed = encode("```python\n" + signature)
    return {"case": original, "name": name, "seeds": {"signature": seed},
            "neutral": original | {"input_ids": updated, "prompt": revised}}


def freeze():
    parent = state.freeze()
    held = blind.freeze()
    note = READ(state.clause.LOCK)
    original = READ(state.ladder.CASES)[GROUP]
    if LOCK.exists():
        p = READ(LOCK)
        for f, digest in p["pins"].items():
            verify(Path(f), digest)
        verify(ROWS, p["rows_sha256"])
        return parent, p
    tok = Tokenizer.from_file(str(Path(parent["fixed"][state.ROLE]["path"]) / "tokenizer.json"))
    prompts = {
        DEVELOPMENT: [q["case"] for q in original],
        HELD: READ(blind.ROWS)[GROUP],
    }
    pairs = {
        cohort: [prompt_pair(tok, case, note["original_sentence"], note["neutral_sentence"], note["prefix_tokens"])
                 for case in cases]
        for cohort, cases in prompts.items()
    }
    if len({q["case"]["family"] for q in pairs[DEVELOPMENT]}) < 5:
        raise ValueError("Too few development function families for cross-fit direction estimates")
    if {q["case"]["id"] for q in pairs[DEVELOPMENT]} & {q["case"]["id"] for q in pairs[HELD]}:
        raise ValueError("The independent cohort overlaps direction estimation")
    paths = (Path(__file__), Path(state.__file__), state.LOCK, state.ladder.CASES, state.clause.LOCK,
             state.clause.ROWS, blind.LOCK, blind.ROWS)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    state.ladder.PAIR.SAVE(ROWS, pairs)
    protocol = {
        "pins": {str(f): sha(f) for f in paths}, "rows_sha256": sha(ROWS), "layer_one_based": DEPTH + 1,
        "cohorts": {cohort: len(cases) for cohort, cases in pairs.items()},
        "shape": {DEVELOPMENT: parent["shape"]["new"][GROUP], HELD: held["shape"][GROUP]},
        "arms": ["original", "neutral", "matched_donor", "shared", "opposite"],
        "scope": "All developmental paired hidden differences enter the estimate equally, regardless of output "
                 "tokens or execution verdict. For development, exclude the query's entire function family. "
                 "For independent functions, the same developmental average is applied to every case. "
                 "No independent hidden-state target or dose enters either shared intervention. Use the "
                 "identical forced declaration in all arms and free program-body continuation afterward.",
    }
    write_json(LOCK, protocol)
    return parent, protocol


def use_shape(parent, layout):
    return parent | {"shape": {"new": {GROUP: layout}}}


def neutral_rows(rows):
    return [q | {"case": q["neutral"]} for q in rows]


def paired_states(model, parent, layout, rows):
    plan = use_shape(parent, layout)
    current = state.capture(model, plan, rows, DEPTH)
    neutral = state.capture(model, plan, neutral_rows(rows), DEPTH)
    return current, neutral


def residual(pair):
    skip, branch, _ = pair
    return (skip + branch).float()


def shared_displacement(recipient, vector):
    target = (residual(recipient) + vector).to(recipient[0].dtype)
    return state.displacement(recipient, (target, torch.zeros_like(target), -1))


def apply(native, tok, rows, controls, config):
    traces = {}
    def create(q, *_):
        k = q["case"]["id"]
        seed = tuple(q["seeds"]["signature"])
        arms = {len(seed): (DEPTH, controls[k])} if controls else {}
        trial = BranchSplice(common=seed, hold_through=len(seed), patches=arms)
        traces[k] = trial
        return trial
    with patch.object(state.ladder.PAIR.REPLAY, "make_splice", create):
        raw = state.ladder.PAIR.REPLAY.release(native, tok, rows, "code_closed", config)
    result = {}
    for q in rows:
        k, seed = q["case"]["id"], q["seeds"]["signature"]
        if raw[k]["tokens"][:len(seed)] != seed:
            raise ValueError("The code declaration prefix is different")
        if traces[k].matched_at != ([len(seed)] if controls else []):
            raise ValueError("The intervention did not apply at the registered position")
        # BranchSplice includes its chosen EOS in the raw in-graph trace.
        chosen = traces[k].emitted[len(seed)]
        result[k] = state.ladder.outcome(tok, raw[k], q["name"]) | {"native_body_first": chosen}
    return raw, result


@torch.inference_mode()
def run(parent, p, cohort, device):
    destination = REPORT / f"{cohort}.json"
    if destination.exists():
        receipt = READ(destination)
        verify(LOCK, receipt["protocol_sha256"])
        for arm in receipt["arms"].values():
            verify(Path(arm["raw"]), arm["raw_sha256"])
        return
    spec = parent["fixed"][state.ROLE]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    model = state.ladder.ORACLE.BASE.common.load_model(root, device)
    if sum(q.numel() for q in model.parameters()) != parent["parameters"]:
        raise ValueError("Wrong source model size")
    rows = READ(ROWS)
    development = rows[DEVELOPMENT]
    dev, donor = paired_states(model, parent, p["shape"][DEVELOPMENT], development)
    by_id = {q["case"]["id"]: q["case"]["family"] for q in development}
    effects = {k: residual(donor[k]) - residual(dev[k]) for k in dev}
    full_mean = torch.stack(list(effects.values())).mean(0)
    geometries = {"develop_mean_norm": float(full_mean.norm()),
                  "develop_typical_individual_norm": float(torch.stack([d.norm() for d in effects.values()]).median())}
    case_mean = {}
    if cohort == DEVELOPMENT:
        receiver, sender = dev, donor
        for k in receiver:
            case_mean[k] = torch.stack([d for i, d in effects.items() if by_id[i] != by_id[k]]).mean(0)
    else:
        receiver, sender = paired_states(model, parent, p["shape"][cohort], rows[cohort])
        case_mean = dict.fromkeys(receiver, full_mean)
    projected = {k: shared_displacement(receiver[k], case_mean[k]) for k in receiver}
    oracle = {k: state.displacement(receiver[k], sender[k]) for k in receiver}
    geometries["per_case"] = {}
    for k in receiver:
        displacement = residual(sender[k]) - residual(receiver[k])
        geometries["per_case"][k] = projected[k][2] | {
            "shared_on_actual_difference_cosine": float(torch.nn.functional.cosine_similarity(
                displacement, case_mean[k], dim=0)),
            "individual_norm": float(displacement.norm()),
        }
    layout = p["shape"][cohort]
    batch = parent["batch"]
    config = {"batch": batch, "stops": parent["stops"], "limits": {"code_closed": layout["cap"]}}
    report = {}
    with decoder_layer_rope():
        native = BranchReplayDecoder(model, batch=batch, physical_batch=batch, context=layout["context"],
                                     max_prompt=layout["prompt_width"], controls=BranchBuffers(model, (DEPTH,), batch))
        for arm in p["arms"]:
            inputs = neutral_rows(rows[cohort]) if arm == "neutral" else rows[cohort]
            replace = {"matched_donor": {k: v[0] for k, v in oracle.items()},
                       "shared": {k: v[0] for k, v in projected.items()},
                       "opposite": {k: v[1] for k, v in projected.items()}}.get(arm)
            raw, scores = apply(native, tok, inputs, replace, config)
            path = WORK / f"{cohort}_{arm}.json"
            state.ladder.PAIR.SAVE(path, raw)
            report[arm] = {"raw": str(path), "raw_sha256": sha(path), "outcomes": scores}
            print(cohort, arm, sum(q["correct"] for q in scores.values()), len(scores), flush=True)
    if cohort == DEVELOPMENT:
        original = READ(state.ladder.REPORT / f"{state.ROLE}_{GROUP}_signature.json")
        neutral = READ(state.clause.REPORT / f"{state.ROLE}.json")
        for arm, old in (("original", original), ("neutral", neutral)):
            verify(Path(old["raw"]), old["raw_sha256"])
            archived, repeated = READ(old["raw"]), READ(report[arm]["raw"])
            if any(archived[k]["tokens"] != repeated[k]["tokens"] for k in archived):
                raise ValueError("The fixed-position qualification failed exact archived output")
    write_json(destination, {"protocol_sha256": sha(LOCK), "geometry": geometries, "arms": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("freeze", DEVELOPMENT, HELD))
    parser.add_argument("--gpu", type=int, default=0)
    options = parser.parse_args()
    parent, plan = freeze()
    if options.cohort == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{options.gpu}.lease").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{options.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(parent, plan, options.cohort, device)
