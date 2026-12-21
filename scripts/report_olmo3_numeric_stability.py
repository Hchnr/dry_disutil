"""Audit initial token divergence under physical and repeated arithmetic decoding."""

from unittest.mock import patch

from scripts import eval_olmo3_reciprocal_numeric_holdout as bench
from scripts.audit_olmo3_paired_head_numeric_states import first_difference
from scripts.ifeval_run import sha, verify, write_json


def contrast(a,b,edited):
    result={"n":len(a),"strict_before":0,"strict_after":0,"eos_before":0,"eos_after":0,
            "identical_tokens_and_terminal":0,"first_divergence_on_edited_id":0,
            "first_divergence_on_other_ids":0,"wins":[],"losses":[],"first_differences":{}}
    if len(a)!=len(b):
        raise ValueError("Arithmetic case count differs")
    for x,y in zip(a,b,strict=True):
        if x["id"]!=y["id"]:
            raise ValueError("Arithmetic identities differ")
        first=first_difference(x,y)
        result["strict_before"]+=bool(x["strict"])
        result["strict_after"]+=bool(y["strict"])
        result["eos_before"]+=x["terminal"] is not None
        result["eos_after"]+=y["terminal"] is not None
        if x["strict"]!=y["strict"]:
            result["wins" if y["strict"] else "losses"].append(x["id"])
        if first is None:
            if (x["tokens"],x["terminal"])!=(y["tokens"],y["terminal"]):
                raise ValueError("A truncated aligned prefix had no recorded first divergence")
            result["identical_tokens_and_terminal"]+=1
            continue
        hit=bool(set(first[1:])&edited)
        result["first_divergence_on_edited_id" if hit else "first_divergence_on_other_ids"]+=1
        result["first_differences"][x["id"]]={"generated_offset":first[0],"tokens":[first[1],first[2]],
                                                "involves_edited_id":hit}
    return result


def replica(plan):
    path=bench.REPORT/"second_half_replica_protocol.json"
    register=bench.read(path)
    verify(bench.LOCK,register["source_protocol_sha256"])
    cases=bench.cases_on(plan,"holdout",4)
    if register["ordered_ids"]!=[q["id"] for q in cases]:
        raise ValueError("Second-half replica membership changed")
    directory=bench.WORK/"second_half_on_gpu3"
    with patch.multiple(bench,WORK=directory,cases_on=lambda *_:cases):
        return {role:bench.checked(plan,role,"holdout",3) for role in ("baseline","joint")}


def report():
    p=bench.freeze()
    edited=set(bench.spec_for(p,"joint")["changed_readout_rows"])
    first={r:bench.checked(p,r,"holdout",3) for r in ("baseline","joint")}
    loops={"primary_first_46_gpu3":contrast(first["baseline"],first["joint"],edited)}
    candidate=bench.WORK/"second_half_on_gpu3"
    other=None
    if all((candidate/f"{r}_holdout_gpu3.json").exists() for r in ("baseline","joint")):
        extra=replica(p)
        other={r:bench.checked(p,r,"holdout",4) for r in ("baseline","joint")} if all(
            bench.raw_path(r,"holdout",4).is_file() for r in ("baseline","joint")) else None
        loops["replica_second_46_gpu3"]=contrast(extra["baseline"],extra["joint"],edited)
        loops["all_92_gpu3"]=contrast(first["baseline"]+extra["baseline"],first["joint"]+extra["joint"],edited)
        if other:
            for r in ("baseline","joint"):
                loops[f"{r}_same_physical_second_half_gpu4_vs_gpu3"]=contrast(other[r],extra[r],set())
    if other is None and all(bench.raw_path(r,"holdout",4).is_file() for r in ("baseline","joint")):
        other={r:bench.checked(p,r,"holdout",4) for r in ("baseline","joint")}
    if other:
        loops["primary_all_92_paired_by_card"]=contrast(first["baseline"]+other["baseline"],
                                                        first["joint"]+other["joint"],edited)
    for name,vals in loops.items():
        print(name,{k:v for k,v in vals.items() if k!="first_differences"},flush=True)
    write_json(bench.REPORT/"initial_token_stability.json",{"protocol_sha256":sha(bench.LOCK),"edited_ids":sorted(edited),
                                                         "results":loops})


if __name__ == "__main__":
    report()
