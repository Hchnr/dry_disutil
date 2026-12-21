"""Test teacher-conditioned decisions on the compact pupil's actual fallback paths."""

import argparse
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_reentry_early_teacher as prefix_search
from scripts import audit_olmo3_state_control_forks as causal
from scripts import eval_olmo3_fallback_memory as study
from scripts.ifeval_run import sha, write_json


prior, driver = study.prior, study.driver
LOCK, DONORS, OUT = [study.receipt(key) for key in ("fork_protocol", "donors", "causal_source")]
STYLES = ("signature", "loop_header")
TEACHERS = ("code31", "think")


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan, cases = study.freeze(), prior.READ(study.SOURCE)
    old = study.saved("student")
    tok = Tokenizer.from_file(str(Path(plan["model"]["path"]) / "tokenizer.json"))
    targets = []
    for i, row in enumerate(cases):
        if any(old[str(shape)][i]["strict"] for shape in (1, 4)):
            continue
        raw = prefix_search.loop_prefix(tok, row, old["4"][i]["tokens"])
        anchors = {name: value for name, value in raw.items()
                   if name in STYLES and old["1"][i]["tokens"][:len(value)] == value}
        targets.append({"index": i, "id": row["id"], "family": row["family"], "anchors": anchors})
    pins = (Path(__file__), Path(causal.__file__), Path(prefix_search.__file__), study.LOCK,
            study.receipt("student"), study.receipt("think"))
    result = {"pins": {str(p): sha(p) for p in pins}, "targets": targets, "rank": 8, "gap": 4.,
              "max_actions": 2, "gpu": {"donor": 3, "release": 4},
              "scope": "Actual train-only reciprocal fallback state teacher paths. Source teacher receives either "
                       "the unmodified prompt or the native pupil's matched signature or loop header. If neither "
                       "works, one already registered source test may be appended to the teacher prompt only. "
                       "Require exact-prefix same-action own-spec execution in B1 and B4, natural EOS, failure "
                       "on reciprocal semantics, and a same-action-count alternative that fails. "
                       "No blind program, score, or generation enters this protocol."}
    write_json(LOCK, result)
    return result


def teacher_inputs(batch, tok, lane, demonstrate):
    if not demonstrate:
        return batch
    row = batch[lane]
    # The teacher receives one existing training test, never the student's eventual target or a held test.
    prompt_row = row | {"question": row["question"] + " For example, " +
                         row["tests"][0].removeprefix("assert ") + "."}
    prompt = prior.OLD.prior.code_prompt(prompt_row)
    copied = list(batch)
    copied[lane] = prompt_row | {"prompt": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids}
    return copied


@torch.inference_mode()
def donors(lock):
    if DONORS.exists():
        return study.saved("donors")
    plan, rows = study.freeze(), prior.READ(study.SOURCE)
    baseline = study.saved("student")
    plain_think = study.saved("think")["4"]
    tok = Tokenizer.from_file(str(Path(plan["model"]["path"]) / "tokenizer.json"))
    seen = defaultdict(list)
    attempts = []
    with prior.gpu_lease(lock["gpu"]["donor"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role in TEACHERS:
            teacher, ttok = driver.source.open_role(prior.pinned(driver.source.LOCK), role, device)
            for item in lock["targets"]:
                i, key = item["index"], item["id"]
                lane, start = i % 4, i - i % 4
                group = rows[start:start + 4]
                options = {"plain": plain_think[i]} if role == "think" else {}
                for name, serial in item["anchors"].items():
                    heads = {k: driver.words(r)[:len(serial)] for k, r in enumerate(baseline["4"][start:start + 4])}
                    edited, _ = driver.generate(teacher, ttok, plan, group, anchors=heads, scored=[lane])
                    options[name] = edited[lane]
                for name, got in options.items():
                    words = driver.words(got)
                    valid = causal.semantic(tok, rows, i, got)
                    if ttok.decode(words) != tok.decode(words):
                        raise ValueError("Teacher and pupil decode a proposed literal continuation differently")
                    info = {"id": key, "teacher": role, "anchor": name, "eligible": valid,
                            "strict": got["strict"], "tokens": words}
                    attempts.append(info)
                    if valid and words not in [q["tokens"] for q in seen[key]]:
                        seen[key].append(info)
                if role == "think" and not seen.get(key) and item["anchors"]:
                    name = max(item["anchors"], key=lambda k: len(item["anchors"][k]))
                    serial = item["anchors"][name]
                    heads = {k: driver.words(r)[:len(serial)] for k, r in enumerate(baseline["4"][start:start + 4])}
                    shaped = teacher_inputs(group, ttok, lane, True)
                    edited, _ = driver.generate(teacher, ttok, plan, shaped, anchors=heads, scored=[lane])
                    got = edited[lane]
                    valid = causal.semantic(tok, rows, i, got)
                    info = {"id": key, "teacher": role, "anchor": f"{name}_training_example", "eligible": valid,
                            "strict": got["strict"], "tokens": driver.words(got)}
                    attempts.append(info)
                    if valid:
                        seen[key].append(info)
                print("fallback teacher", role, key, len(seen[key]), flush=True)
            del teacher
            torch.cuda.empty_cache()
    data = {"eligible": dict(seen), "attempts": attempts}
    study.store("donors", data, (LOCK,))
    return data


@torch.inference_mode()
def release(lock, limit=None):
    if OUT.exists():
        return study.saved("causal_source")
    found = donors(lock)["eligible"]
    plan = study.freeze() | {"max_rank": lock["rank"], "max_gap": lock["gap"]}
    seen, rows = study.saved("student"), prior.READ(study.SOURCE)
    traces, qualified = [], {}
    eligible = [x for x in lock["targets"] if x["id"] in found]
    if limit is not None:
        eligible = eligible[:limit]
    with prior.gpu_lease(lock["gpu"]["release"]) as device:
        torch.set_float32_matmul_precision("highest")
        model, tok = prior.model({"models": {"pupil": plan["model"]}}, "pupil", device)
        for target in eligible:
            index, key = target["index"], target["id"]
            for dose in (1, lock["max_actions"]):
                if key in qualified:
                    break
                for donor in found[key]:
                    by_shape = {}
                    for shape in (4, 1):
                        r = causal.release_for(model, tok, plan, rows, seen, index, shape, donor["tokens"], dose)
                        if r:
                            by_shape[str(shape)] = r
                        if not r.get("release", {}).get("semantic_own_only") or not r.get("foil", {}).get("same_dose"):
                            break
                    record = {"id": key, "family": target["family"], "teacher": donor["teacher"],
                              "anchor": donor["anchor"], "budget": dose, "states": by_shape,
                              "qualified": causal.accepted(by_shape)}
                    traces.append(record)
                    moments = {s: (q["release"]["strict"], q["release"]["actions"], q.get("foil", {}).get("strict"))
                               for s, q in by_shape.items()}
                    print("fallback causal", key, donor["teacher"], donor["anchor"], dose, moments, flush=True)
                    if record["qualified"]:
                        qualified[key] = record
                        break
    result = {"qualified": qualified, "trials": traces}
    if limit is None:
        study.store("causal_source", result, (LOCK, DONORS, Path(__file__)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("donors", "release"))
    args = p.parse_args()
    plan = freeze()
    result = donors(plan) if args.stage == "donors" else release(plan)
    print(sorted(result.get("qualified", result.get("eligible", {}))), flush=True)
