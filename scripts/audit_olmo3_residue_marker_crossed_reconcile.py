"""Reconcile generic wrapped labels and repeat only unresolved full ranks."""

from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo3_residue_marker_crossed as crossed
from scripts import audit_olmo3_residue_marker_crossed_archive as archive
from scripts.ifeval_run import sha, write_json


prior,study = crossed.prior,crossed.study
LOCK,REPEAT,OUT = (study.REPORT/f"{name}.json" for name in (
    "crossed_remaining_rank_protocol","crossed_remaining_rank_outcome","crossed_semantic_outcome"))


def unresolved(row):
    return row["stratum"]!="literal" and any(r["winner"]!=row["correct"] or r["best_rival"]!=row["alternate"]
                                             for r in row["arms"].values())


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    source = prior.pinned(archive.OUT)
    plan = prior.pinned(archive.LOCK)
    if len(source["rows"])!=source["expected"]:
        raise ValueError("The original paired capture has not finished")
    required = {(row["id"],str(row["shape"])) for row in source["rows"] if unresolved(row)}
    again = {}
    for name,proto in plan["proposals"].items():
        attempts = {k:r for k,r in proto["shapes"].items() if (name,k) in required}
        if attempts:
            again[name] = proto|{"stratum":"wrapped","shapes":attempts}
    dependencies = (Path(__file__),Path(crossed.__file__),archive.OUT,archive.LOCK)
    result = plan|{"pins":{str(path):sha(path) for path in dependencies},"proposals":again,
                   "scope":"The generic recorder treated nonliteral extended labels as literal when naming rank. "
                           "Preserve original full-vocabulary winners and exact score pairs. Repeat only native states "
                           "whose mathematically correct rank cannot be inferred from explicitly recorded top two. "
                           "Same GPU, shapes, held tokens and native A/A checks."}
    write_json(LOCK,result)
    print("repeat full ranks only",list(again),flush=True)
    return prior.pinned(LOCK)


def preserved(row):
    if row["stratum"]=="literal":
        return row
    adjusted = {}
    for key,arm in row["arms"].items():
        if arm["winner"]!=row["correct"] or arm["best_rival"]!=row["alternate"]:
            raise ValueError("Missing targeted true-correct rank repeat")
        adjusted[key] = arm|{"correct_rank":2,"correct_logit":arm["correct_logit"]-arm["pair_margin"],
                            "pair_margin":-arm["pair_margin"],"best_rival":arm["winner"],
                            "correct_minus_all_rivals":-arm["pair_margin"]}
    return row|{"correct":row["alternate"],"alternate":row["correct"],"correct_text":row["alternate_text"],
                "alternate_text":row["correct_text"],"arms":adjusted}


def run():
    plan = freeze()
    replacements = {}
    if plan["proposals"]:
        with patch.multiple(crossed,LOCK=LOCK,OUT=REPEAT,freeze=freeze):
            crossed.run()
        evidence = prior.pinned(REPEAT)
        if len(evidence["rows"])!=evidence["expected"]:
            raise ValueError("A targeted exact rank replay is incomplete")
        replacements = {(r["id"],r["shape"]):r for r in evidence["rows"]}
    source_rows = prior.pinned(archive.OUT)["rows"]
    merged = []
    for row in source_rows:
        name = (row["id"],row["shape"])
        if name in replacements:
            actual = replacements[name]
            if row["correct"]!=actual["alternate"] or row["alternate"]!=actual["correct"]:
                raise ValueError("Replayed mathematical actions changed")
            check = {key:(v["winner"],v["pair_margin"]) for key,v in actual["arms"].items()}
            expected = {key:(v["winner"],-v["pair_margin"]) for key,v in row["arms"].items()}
            actual.update(stratum=row["stratum"],original_winners_and_margin_repeated=check==expected)
            merged.append(actual)
        else:
            merged.append(preserved(row))
    deps = (Path(__file__),archive.OUT,archive.LOCK,LOCK)
    if plan["proposals"]:
        deps = (*deps,REPEAT)
    write_json(OUT,{"pins":{str(path):sha(path) for path in deps},"n":len(merged),"rows":merged})
    print(OUT,flush=True)


if __name__=="__main__":
    run()
