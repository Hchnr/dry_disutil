"""对 HumanEval 的三组随机断言做独立复判，正式生成记录始终只读。

从仓库根目录运行 python scripts/check_random_tests.py。正式队列未完成时，
加 --completed-only 可先复核已封存模型，队列结束后再按默认选项生成全表。
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from drydistill import generation
from drydistill.generation_report import ROOT, TEACHERS, read_scores

QUESTIONS = ("HumanEval/38", "HumanEval/50", "HumanEval/53")
SEEDS = (0, 20261217)
OUTPUT = Path("reports/f/random_tests.csv")


def completed_names(allow_partial):
    cfg = json.loads(Path("configs/fusion.json").read_text())
    names = ["olmo-base", *TEACHERS, *cfg["m1"], *cfg["m2"]]
    names.remove("double")
    if json.loads((ROOT / "gate.json").read_text())["start_m3"]:
        names.extend(cfg["m3"])
    missing = [n for n in names if not (ROOT / n / "formal.done.json").is_file()]
    if missing and not allow_partial:
        raise RuntimeError(f"正式生成尚未全部封存，缺少 {missing}")
    if missing:
        print("本次未复判", ", ".join(missing))
    return [n for n in names if n not in missing]


def audit(names):
    if not names:
        raise RuntimeError("没有已完成的正式记录")
    # 与正式报告共用完整性、题号、模型和协议校验，不修改原始计分。
    read_scores(ROOT, names, "formal")
    path = Path("data/diagnostics/humaneval.jsonl")
    manifest = json.loads(path.with_name("manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[path.name]:
        raise ValueError("HumanEval 题目或测试文件摘要不匹配")
    tasks = {q["id"]: q for q in generation.load_rows("humaneval")}
    scorer = {
        f: hashlib.sha256(Path(generation.__file__).with_name(f).read_bytes()).hexdigest()
        for f in ("generation.py", "code_test.py", "_isolated_python.py")
    }
    rows = []
    for name in names:
        folder = ROOT / name
        config = json.loads((folder / "formal.config.json").read_text())
        if any(config["scorer_hashes"][k] != h for k, h in scorer.items()):
            raise ValueError(f"{name} 的原始抽取器或隔离执行器与当前源码不一致")
        records = {
            r["id"]: r
            for r in map(json.loads, (folder / "formal.jsonl").read_text().splitlines())
            if r["id"] in QUESTIONS
        }
        for qid in QUESTIONS:
            original = records[qid]
            if original["correct"] != int(original["verdict"] == "pass"):
                raise ValueError(f"{name} {qid} 原始计分不一致")
            task = tasks[qid]
            verdicts = {}
            for seed in SEEDS:
                # 先在原隔离环境内装入候选函数，再在测试开始前固定标准库随机状态。
                tests = [f"__import__('random').seed({seed})", *task["tests"]]
                result = generation.score({**task, "tests": tests}, original["text"])
                verdicts[f"seed_{seed}"] = result["verdict"]
            rows.append(
                {
                    "name": name,
                    "id": qid,
                    "original": original["verdict"],
                    **verdicts,
                    "score_changed": int(
                        any((v == "pass") != bool(original["correct"]) for v in verdicts.values())
                    ),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed-only", action="store_true", help="仅复判已有完成标记的模型")
    args = parser.parse_args()
    rows = audit(completed_names(args.completed_only))
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"{len(rows)} 条原始生成，{len(rows) * len(SEEDS)} 次复判，"
        f"{sum(r['score_changed'] for r in rows)} 条得分变化。{OUTPUT}"
    )


if __name__ == "__main__":
    main()
