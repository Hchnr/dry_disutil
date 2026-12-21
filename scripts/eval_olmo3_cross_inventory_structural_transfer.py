"""Freeze and score a new two-geometry structural transfer program panel."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import eval_olmo3_cross_shape_public_mbpp as runner
from scripts import olmo3_archive_branch_graft as graft
from scripts import olmo3_cross_inventory_structural_programs as author
from scripts import olmo3_graft_second_archive as second
from scripts.ifeval_run import sha, verify, write_json

PRIOR = graft.prior
REPORT = graft.REPORT / "cross_inventory_structural_transfer"
WORK = graft.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
SEALED = REPORT / "baseline_sealed.json"
JOINT = REPORT / "candidate_registration.json"
RESULT = REPORT / "paired.json"
GPU, SIZE, CAP, SEED = 3, 20, 768, 202612200714
BASE = graft.ROLE


def normalized(x):
    return " ".join(re.findall(r"[a-z0-9]+",x.casefold()))


def history():
    roster = list(PRIOR.pinned(graft.archive.LOCK)["cases"])
    inputs = [graft.archive.LOCK]
    for name in ("author_transfer","prompt_invariance"):
        path = graft.REPORT/name/"protocol.json"
        private = graft.WORK/name/"cases.json"
        frozen = PRIOR.pinned(path)
        verify(private,frozen["cases_sha256"])
        cases = PRIOR.READ(private)
        if [q["id"] for q in cases]!=frozen["cases"]:
            raise ValueError(f"Earlier registered program roster changed at {name}")
        roster.extend(cases)
        inputs.extend((path,private))
    return roster,inputs


def freeze():
    if LOCK.exists():
        plan = PRIOR.pinned(LOCK)
        verify(CASES,plan["cases_sha256"])
        return plan
    previous = PRIOR.freeze()
    baseline = PRIOR.READ(graft.MODEL)
    gate = PRIOR.pinned(graft.FREE)
    verify(graft.MODEL,PRIOR.pinned(graft.FIT)["pins"][str(graft.MODEL)])
    if (not gate["ready_for_public"] or baseline["parameters"]!=runner.PARAMETERS or
            any(gate[b]["exact_registered_paths"]!=gate[b]["registered_paths"] for b in ("B1","B4"))):
        raise ValueError("The first-graft baseline is not the verified physical archive model")
    ancestor = previous["models"][PRIOR.PARENT]
    base_path = Path(baseline["path"])/"tokenizer.json"
    ancestor_path = Path(ancestor["path"])/"tokenizer.json"
    verify(base_path,baseline["files"]["tokenizer.json"])
    verify(ancestor_path,ancestor["files"]["tokenizer.json"])
    if sha(base_path)!=sha(ancestor_path):
        raise ValueError("The first-graft tokenizer differs from the exact original shared tokenizer")
    tokenizer = Tokenizer.from_file(str(base_path))
    roster,earlier = history()
    forbidden_ids = {q["id"] for q in roster}
    forbidden_fns = {q["function"] for q in roster if "function" in q}
    forbidden_prompt_ids = {tuple(q["input_ids"]) for q in roster if "input_ids" in q}
    forbidden_texts = {normalized(q["question"]) for q in roster if "question" in q}
    cases,oracle_digests = [],{}
    for record in author.inventory():
        case = {k:v for k,v in record.items() if k!="oracle"}
        prompt = PRIOR.OLD.prior.code_prompt(case)
        ids = tokenizer.encode(prompt,add_special_tokens=False).ids
        text = normalized(case["question"])
        if (case["id"] in forbidden_ids or case["function"] in forbidden_fns or
                tuple(ids) in forbidden_prompt_ids or text in forbidden_texts):
            raise ValueError(f"The new authored task overlaps an earlier protected case: {case['id']}")
        if not runner.source.panel.program_score(case,"```python\n"+record["oracle"]+"\n```")[0]:
            raise ValueError(f"Author oracle did not pass the production isolated evaluator: {case['id']}")
        cases.append(case|{"prompt":prompt,"input_ids":ids})
        oracle_digests[case["id"]] = sha256(record["oracle"].encode()).hexdigest()
        forbidden_ids.add(case["id"])
        forbidden_fns.add(case["function"])
        forbidden_prompt_ids.add(tuple(ids))
        forbidden_texts.add(text)
    distribution = Counter(q["stratum"] for q in cases)
    if len(cases)!=SIZE or dict(distribution)!={"continuity":6,"structural":14}:
        raise ValueError("Expected exactly 14 structural and six continuity programs")
    if any(sum(q["stratum"]=="continuity" for q in cases[i:i+4]) not in (1,2) for i in range(0,SIZE,4)):
        raise ValueError("Each frozen B4 group must contain both strata")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    runner.source.fixed.reserved.write_private(CASES,cases)
    deps = (Path(__file__),Path(author.__file__),Path(runner.__file__),Path(PRIOR.OLD.__file__),Path(graft.__file__),
            Path(second.__file__),PRIOR.LOCK,graft.MODEL,graft.FIT,graft.FREE,graft.RELOAD,base_path,ancestor_path,
            Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py"),*earlier)
    plan = {"pins":{str(path):sha(path) for path in deps},"cases_sha256":sha(CASES),"cases":[q["id"] for q in cases],
            "oracle_sha256_by_case":oracle_digests,"strata":dict(distribution),"families":dict(Counter(q["family"] for q in cases)),
            "assertions":sum(len(q["tests"]) for q in cases),"source_same_function_paraphrases_held_out":True,
            "excluded_earlier_case_ids":sorted({q["id"] for q in roster}),"b4_groups":[[q["id"] for q in cases[i:i+4]] for i in range(0,SIZE,4)],
            "gpu":GPU,"shapes":[4,1],"models":{BASE:baseline},"cap":CAP,"stops":previous["stops"],"parameters":runner.PARAMETERS,
            "candidate_role":second.ROLE,"tokenizer_sha256":sha(base_path),"baseline_scores_sealed":True,
            "scope":"Twenty new authored closed functions: fourteen structural graph, tree, DP, interval, stack, and map tasks; six "
                    "continuity controls near indexed/window/matching families with different outputs or predicates. Keep all source "
                    "same-function paraphrases out. Verify fixed oracles in isolation. Same exact prompt IDs and batch order for "
                    "the shared physical tokenizer, cached BF16 native B1 and B4, isolated assertions plus real EOS. Baseline only "
                    "until a gate-approved second archive candidate is explicitly requested. No model output enters authoring or fitting."}
    write_json(LOCK,plan)
    return plan


def seal_baseline(plan):
    pins = {str(LOCK):sha(LOCK)}
    for shape in plan["shapes"]:
        path,receipt = runner.raw_paths(BASE,shape)
        audit = PRIOR.READ(receipt)
        verify(path,audit["raw_sha256"])
        verify(LOCK,audit["registration_sha256"])
        raw = PRIOR.READ(path)
        if [r["id"] for r in raw["rows"]]!=plan["cases"] or raw["role"]!=BASE or raw["shape"]!=shape or raw["gpu"]!=GPU:
            raise ValueError("Existing-graft baseline disagrees with frozen cohort or geometry")
        if path.stat().st_mode&0o077:
            raise ValueError("Raw baseline predictions need private file permissions")
        pins[str(receipt)] = sha(receipt)
    write_json(SEALED,{"pins":pins,"role":BASE,"shapes":plan["shapes"],"cases":len(plan["cases"]),
                        "baseline_outputs_private":True,"baseline_outcomes_reported":False})


def register(plan):
    PRIOR.pinned(SEALED)
    fit,reload,free,requirements = (PRIOR.pinned(path) for path in (second.FIT,second.RELOAD,second.FREE,second.REQUIREMENTS))
    if (not fit["published"] or not reload["reload_pass"] or reload["positions"]!=len(requirements["positions"]) or
        not free["ready_for_public"] or not all(free[k]["exact_registered_paths"]==free[k]["registered_paths"] and
                                              not free[k]["missed_required"] and free["strict_donor_tokens"][k]<=128
                                              for k in ("B1","B4"))):
        raise ValueError("The second physical donor failed the archive cost or exact-path gate")
    verify(second.MODEL,fit["pins"][str(second.MODEL)])
    raw=second.WORK/"joint_free.json"
    verify(raw,free["raw_sha256"])
    all_rows=PRIOR.READ(raw)
    for batch in ("B1","B4"):
        focal,=(r for r in all_rows[batch] if r["id"]==free["new_strict_case"])
        if (not focal["strict"] or focal["terminal"] not in plan["stops"] or
                len(focal["tokens"])+1!=free["strict_donor_tokens"][batch]):
            raise ValueError("The physical second donor gate does not match its own raw native EOS")
    result=runner.register_joint(plan,second.MODEL)
    evidence={str(path):sha(path) for path in (SEALED,second.FIT,second.RELOAD,second.FREE,second.REQUIREMENTS)}
    if not evidence.items()<=result["pins"].items():
        if any(runner.raw_paths(second.ROLE,shape)[1].exists() for shape in plan["shapes"]):
            raise ValueError("Candidate archive admission changed after scoring began")
        result["pins"].update(evidence)
        write_json(JOINT,result)
    return result["model"]


def compare(plan):
    PRIOR.pinned(JOINT)
    runner.summarize(plan,False)
    report=PRIOR.pinned(RESULT)
    cases=PRIOR.READ(CASES)
    for role,item in report["results"].items():
        b4,b1=(PRIOR.READ(runner.raw_paths(role,shape)[0])["rows"] for shape in (4,1))
        item["strict_both_by_stratum"]=dict(Counter(q["stratum"] for q,a,b in zip(cases,b4,b1,strict=True)
                                                  if a["strict"] and b["strict"]))
    write_json(RESULT,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","baseline","candidate","compare"))
    args=parser.parse_args()
    plan=freeze()
    with patch.multiple(runner,REPORT=REPORT,WORK=WORK,LOCK=LOCK,CASES=CASES,JOINT=JOINT,COUNTS=RESULT,
                        CONTROLS=(BASE,),SIZE=SIZE,GPU=GPU,SEED=SEED,JOINT_ROLE=second.ROLE):
        if args.stage=="baseline":
            runner.score(plan,plan["models"])
            seal_baseline(plan)
        elif args.stage=="candidate":
            runner.score(plan,{second.ROLE:register(plan)})
        elif args.stage=="compare":
            compare(plan)
        else:
            print(f"Frozen {len(plan['cases'])} author programs and {plan['assertions']} isolated assertions",flush=True)


if __name__ == "__main__":
    main()
