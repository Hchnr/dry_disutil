"""Audit paired native correctness and delivery costs on the frozen structural transfer panel."""

import stat
from collections import Counter
from pathlib import Path

from scripts import eval_olmo3_cross_inventory_structural_transfer as panel
from scripts.ifeval_run import sha, verify, write_json

OUT = panel.REPORT / "paired_effects.json"


def exact_signflip(values):
    """Two-sided exact sign randomization for the sum of fixed paired magnitudes."""
    values = [int(v) for v in values if v]
    observed = abs(sum(values))
    sums = Counter({0:1})
    for value in values:
        updated = Counter()
        for total,count in sums.items():
            updated[total+value]+=count
            updated[total-value]+=count
        sums = updated
    favorable = sum(count for total,count in sums.items() if abs(total)>=observed)
    return {"nonzero_pairs":len(values),"extreme_sign_flips":favorable,"total_equal_sign_flips":2**len(values),
            "two_sided_exact_p":favorable/(2**len(values))}


def cost(rows,cases,shape):
    lengths = [len(r["tokens"])+int(r["terminal"] is not None) for r in rows]
    boundaries = tuple(range(0,len(rows),shape))
    prompt_widths = [max(len(case["input_ids"]) for case in cases[i:i+shape]) for i in boundaries]
    round_counts = [max(lengths[i:i+shape]) for i in boundaries]
    return lengths,{"delivered_tokens_including_native_eos":sum(lengths),"generation_rounds_including_prefill_action":sum(round_counts),
                    "padded_prefill_input_slots":shape*sum(prompt_widths),"post_prefill_padded_forward_slots":shape*sum(n-1 for n in round_counts),
                    "native_eos":sum(r["terminal"] is not None for r in rows),"code_assertions_all_pass":sum(r["correct"] for r in rows),
                    "strict":sum(r["strict"] for r in rows)}


def score_audit(plan,cases,role,shape):
    raw = panel.WORK/f"{role}_b{shape}.json"
    receipt = panel.REPORT/raw.name
    meta = panel.PRIOR.READ(receipt)
    verify(raw,meta["raw_sha256"])
    registration = panel.LOCK if role==panel.BASE else panel.JOINT
    verify(registration,meta["registration_sha256"])
    result = panel.PRIOR.READ(raw)
    if (any(result[k]!=meta[k] for k in ("n","role","shape","gpu","registration_sha256")) or
        (meta["n"],meta["role"],meta["shape"],meta["gpu"])!=(len(cases),role,shape,plan["gpu"])):
        raise ValueError("Case cohort or scoring device drifted")
    rows = result["rows"]
    for row,case in zip(rows,cases,strict=True):
        eos = row["terminal"] in plan["stops"]
        if (row["id"]!=case["id"] or row["strict"]!=(eos and row["correct"]) or (row["finish"]=="eos")!=eos or
                (not eos and len(row["tokens"])!=plan["cap"]) or len(row["tokens"])+int(eos)>plan["cap"]):
            raise ValueError("One result violates the native EOS, order or token budget contract")
    if stat.S_IMODE(raw.stat().st_mode)!=0o600:
        raise ValueError("Raw generated programs must remain private")
    counts = cost(rows,cases,shape)
    counts[1]["full_scoring_wall_seconds"] = meta["inference_wall_seconds"]
    return rows,counts,receipt


def by_b4_group(delta):
    return exact_signflip([sum(delta[i:i+4]) for i in range(0,len(delta),4)])


def flips(before,after,cases):
    delta = [int(b)-int(a) for a,b in zip(before,after,strict=True)]
    return {"wins":[q["id"] for q,d in zip(cases,delta,strict=True) if d>0],
            "losses":[q["id"] for q,d in zip(cases,delta,strict=True) if d<0],"net":sum(delta),
            "ties":sum(d==0 for d in delta),"paired_sign_flip":exact_signflip(delta)}


def main():
    plan = panel.freeze()
    baseline = panel.PRIOR.pinned(panel.SEALED)
    registry = panel.PRIOR.pinned(panel.JOINT)
    result = panel.PRIOR.pinned(panel.RESULT)
    fit,reload,free = (panel.PRIOR.pinned(f) for f in (panel.second.FIT,panel.second.RELOAD,panel.second.FREE))
    if (not baseline["baseline_outputs_private"] or not fit["published"] or not reload["reload_pass"] or not free["ready_for_public"] or
            any(free[k]["exact_registered_paths"]!=free[k]["registered_paths"] for k in ("B1","B4")) or
            max(free["strict_donor_tokens"].values())>128 or registry["role"]!=panel.second.ROLE):
        raise ValueError("The current result must be bound to both intact archive gates")
    cases = panel.PRIOR.READ(panel.CASES)
    names = (panel.BASE,panel.second.ROLE)
    all_rows,reports,paired_cost,receipts = {},{role:{} for role in names},{},[]
    for shape in plan["shapes"]:
        outputs = [score_audit(plan,cases,role,shape) for role in names]
        first,after = outputs
        native,(original,cost_before),r1=first
        changed,(updated,cost_after),r2=after
        receipts.extend((r1,r2))
        all_rows[shape]=(native,changed)
        for name,c in zip(names,(cost_before,cost_after),strict=True):
            reports[name][f"B{shape}"]=c
            public = result["results"][name][f"b{shape}"]
            if c["strict"]!=public["strict"] or c["delivered_tokens_including_native_eos"]!=public["delivered_tokens"]:
                raise ValueError("Authoritative paired result differs from recomputation")
        delta=[b-a for a,b in zip(original,updated,strict=True)]
        both=[i for i,(a,b) in enumerate(zip(native,changed,strict=True)) if a["strict"] and b["strict"]]
        paired_cost[f"B{shape}"]={"strict":flips([r["strict"] for r in native],[r["strict"] for r in changed],cases),
                                 "delivered_delta":sum(delta),"delivered_relative_percent":100*sum(delta)/sum(original),
                                 "n_shorter":sum(d<0 for d in delta),"n_longer":sum(d>0 for d in delta),
                                 "same_full_tokens_and_eos":sum(a["tokens"]==b["tokens"] and a["terminal"]==b["terminal"]
                                                                for a,b in zip(native,changed,strict=True)),
                                 "delivered_token_cost_signflip":exact_signflip(delta),
                                 "delivered_token_cost_b4_group_signflip":by_b4_group(delta),
                                 "both_strict_count":len(both),"both_strict_delivered_before":sum(original[i] for i in both),
                                 "both_strict_delivered_after":sum(updated[i] for i in both)}
    masks=tuple([a["strict"] and b["strict"] for a,b in zip(all_rows[1][i],all_rows[4][i],strict=True)] for i in range(2))
    overall=flips(*masks,cases)
    overall["before"]=sum(masks[0]);overall["after"]=sum(masks[1])
    overall["b4_group_signflip"]=by_b4_group([int(b)-int(a) for a,b in zip(*masks,strict=True)])
    effects={shape:[int(b["strict"])-int(a["strict"]) for a,b in zip(*rows,strict=True)] for shape,rows in all_rows.items()}
    reversed_shapes=[case["id"] for case,a,b in zip(cases,effects[1],effects[4],strict=True) if a*b<0]
    for shape,values in effects.items():
        paired_cost[f"B{shape}"]["strict"]["b4_group_signflip"]=by_b4_group(values)
    for i,name in enumerate(names):
        if sum(masks[i])!=result["results"][name]["strict_both"]:
            raise ValueError("Authoritative strict-both result differs")
    strata = {}
    for key in sorted({q["stratum"] for q in cases}):
        selected=[i for i,q in enumerate(cases) if q["stratum"]==key]
        members=[cases[i] for i in selected]
        m=[[x[i] for i in selected] for x in masks]
        strata[key]={"n":len(selected),"strict_both_before":sum(m[0]),"strict_both_after":sum(m[1]),"paired":flips(*m,members)}
        for shape,(a,b) in all_rows.items():
            picked=[[rows[i]["strict"] for i in selected] for rows in (a,b)]
            strata[key][f"B{shape}_strict_before"]=sum(picked[0])
            strata[key][f"B{shape}_strict_after"]=sum(picked[1])
    receipt={"pins":{str(f):sha(f) for f in (Path(__file__),panel.LOCK,panel.SEALED,panel.JOINT,panel.RESULT,
                                              panel.second.FIT,panel.second.RELOAD,panel.second.FREE,*receipts)},
             "n":len(cases),"gpu":plan["gpu"],"baseline_role":names[0],"candidate_role":names[1],
             "candidate_archive":{"reload_positions":reload["positions"],"donor_tokens":free["strict_donor_tokens"],
                                  "exact_registered":{k:[free[k]["exact_registered_paths"],free[k]["registered_paths"]] for k in ("B1","B4")}},
             "arms":reports,"paired_strict_both":overall,"paired_by_shape":paired_cost,"strata":strata,
             "strict_effect_sign_reversals_between_shapes":reversed_shapes,
             "cost_scope":"Delivered tokens include native EOS, capped output includes all generated tokens. Strict requires isolated "
                          "author assertions and native EOS. Both-strict conditional costs use the same successful case IDs. No filler rows. "
                          "Full scoring wall time includes isolated program checks, not just device inference. The exact sign-flip test "
                          "is descriptive for this fixed authored panel. Grouped results flip all four cases in an original B4 batch together. No multiplicity adjustments."}
    write_json(OUT,receipt)
    print({k:receipt[k] for k in ('n','gpu','candidate_archive','arms','paired_strict_both','paired_by_shape','strata')},flush=True)


if __name__ == "__main__":
    main()
