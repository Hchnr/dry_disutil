"""Freeze independent order and general code panels for a protected FFN update."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import random

from tokenizers import Tokenizer

from scripts import fit_olmo31_sorting_ffn_margins as previous
from scripts.ifeval_run import sha, write_json


source, study, suite, guard = previous.source, previous.study, previous.suite, previous.guard
REPORT, WORK = previous.REPORT / "protected_readout_metric", previous.WORK / "protected_readout_metric"
LOCK = REPORT / "protocol.json"
NEW_FAMILIES = (
    ("reversal_band_indexes", "(values[i] % 11 - i, -i)", "values[i] >= threshold - i % 2"),
    ("grain_edge_indexes", "(abs(values[i] - i), -i % 10, i)", "(2 * values[i] + i) % 5 != threshold % 5"),
    ("circular_window_indexes", "((i - threshold) % len(values), -i)", "values[i] + 2 * i < 3 * threshold"),
    ("double_axis_indexes", "(-abs(2 * values[i] + i), -i)", "values[i] * i != threshold"),
    ("delta_ring_indexes", "((i + 1) % 4, abs(threshold - values[i]), -i)", "values[i] <= threshold + i"),
    ("adjacent_twist_indexes", "(abs(values[i] - values[i - 1]), -i)", "(values[i] + i) % 3 <= threshold % 3"),
    ("balance_tile_indexes", "(-(values[i] * i) % 7, -i)", "abs(values[i]) + i % 3 < abs(threshold) + 5"),
    ("alternating_gap_indexes", "(-abs(values[i] + i - threshold), i % 2, i)", "values[i] * 2 - i >= threshold"),
    ("pivot_fold_indexes", "(abs(values[i] % 4 - i), -i % 3, -i)", "values[i] != (threshold + i) % 8"),
    ("radial_offset_indexes", "((values[i] * 3 - 2 * threshold + i) % 6, -i)", "values[i] + i <= threshold + 5"),
    ("negative_lag_indexes", "(values[i] // 3, abs(i - threshold), -i)", "values[i] % 9 != (threshold + i) % 9"),
    ("cascade_near_indexes", "((values[i] + values[i - 1]) % 7, -i)", "values[i] - values[i - 1] >= threshold"),
)


def sorting(tokenizers):
    pick = random.Random(202612202217)
    cases = []
    old = set()
    earlier = suite.freeze()
    for name in ("source", "held"):
        old.update(q["function"] for q in study.READ(Path(earlier[name])))
    old.update(q["function"] for q in study.READ(Path(source.freeze()["holdout"])))
    for name, key, condition in NEW_FAMILIES:
        if name in old:
            raise ValueError("Previous function name reused in new sorting holdout")
        header = f"def {name}(values, threshold):"
        body = f"[i for i in sorted(range(len(values)), key=lambda i: {key}) if {condition}]"
        env = {}
        exec(compile(header + f"\n    return {body}\n", "<local-author-oracle>", "exec"), env)
        oracle = env[name]
        samples = [([], 0), ([-3], 0), ([2, 2, 2], 1)]
        for _ in range(1600):
            v = [pick.randint(-9, 11) for _ in range(pick.randint(5, 15))]
            t = pick.randint(-8, 8)
            result = oracle(v, t)
            if result != sorted(result) and (v, t) not in samples:
                samples.append((v, t))
            if len(samples) >= 11:
                break
        if len(samples) < 11:
            raise ValueError(f"Coverage of actual ordering disagreement too small for {name}")
        for mode, chosen in (("visit", body), ("index", f"sorted({body})")):
            wanted = [oracle(v, t) if mode == "visit" else sorted(oracle(v, t)) for v, t in samples]
            tests = [f"assert {name}({v!r}, {t}) == {value!r}" for (v, t), value in zip(samples, wanted, strict=True)]
            case = suite.signature({"id": f"protected-sorting-{name}-{mode}", "function": name,
                                    "family": name, "heading": header, "mode": mode, "tests": tests},
                                   key, condition, tokenizers)
            foil = f"sorted({body})" if mode == "visit" else body
            if not guard.generation.score(case, f"    return {chosen}\n")["correct"]:
                raise ValueError(f"Author oracle does not meet {case['id']}")
            if guard.generation.score(case, f"    return {foil}\n")["correct"]:
                raise ValueError(f"Order-insensitive tests for {case['id']}")
            cases.append(case)
    pick.shuffle(cases)
    return cases


def author_test(tokenizer):
    rows = [json.loads(l) for l in guard.CORPUS.read_text().splitlines()]
    seen = guard.cases(guard.freeze(), "fit") + guard.cases(guard.freeze(), "canary")
    existing = guard.load_rows(guard.PUBLIC)
    blocked = {"names": {q["function"] for q in seen} | {q["entry"] for q in existing},
               "shingles": set().union(*(guard.shingles(q["question"]) for q in seen + existing))}
    ordered = sorted((q for q in rows if 11 <= q["task_id"] <= 510),
                     key=lambda q: sha256(f"olmo31-readout-guard-20261220/{q['task_id']}".encode()).digest())
    chosen = []
    for record in ordered:
        candidate = guard.fixture(record, blocked, tokenizer)
        if candidate is None:
            continue
        chosen.append(candidate)
        blocked["names"].add(candidate["function"])
        if len(chosen) == 36:
            break
    if len(chosen) != 36:
        raise ValueError("The fresh MBPP author-test panel is incomplete")
    return chosen


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    plan = study.freeze()
    tokenizers = [Tokenizer.from_file(str(Path(plan["models"][role]["path"]) / "tokenizer.json"))
                  for role in study.ROLES]
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    sort_path, mbpp_path = WORK / "sorting_test.json", WORK / "mbpp_test.json"
    cases = sorting(tokenizers)
    broad = author_test(tokenizers[0])
    for q in broad:
        if any(t.encode(q["question"], add_special_tokens=False).ids != q["input_ids"] for t in tokenizers):
            raise ValueError("Different teacher tokenization on author test")
    write_json(sort_path, cases)
    write_json(mbpp_path, broad)
    refs = (Path(__file__), source.OUT, source.LOCK, previous.LOCK, previous.PROOF,
            study.LOCK, guard.CORPUS, guard.PUBLIC, guard.LOCK, sort_path, mbpp_path)
    data = {"pins": {str(p): sha(p) for p in refs}, "sorting": str(sort_path), "mbpp": str(mbpp_path),
            "n_sorting": len(cases), "n_mbpp": len(broad), "math_regression": "frozen official_gsm8k_blind36",
            "protection": {"positions_per_program": 12, "alternatives": 2, "strengths": [16.0, 4.0],
                           "score_temperature": 1.0, "ridge_convention": "mean protected rank-one leverage"},
            "scope": "Frozen new signature families and fixed-hash MBPP author test ID interval 11..510. "
                     "Only archived native MBPP source training activations and old source action constraints "
                     "enter fitting. The fit never reads held outputs, oracle answers, or HumanEval traces."}
    write_json(LOCK, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    r = freeze()
    print(r["n_sorting"], r["n_mbpp"], flush=True)
