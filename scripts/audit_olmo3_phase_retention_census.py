"""Census natural mathematical phase boundaries from pinned, already generated receiver tapes."""

import argparse
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo3_reciprocal_numeric_long_probe as long_probe
from scripts import olmo3_phase_arithmetic_memo as memo
from scripts.ifeval_run import sha, verify, write_json

TRIAL, BENCH = memo.PREVIOUS, memo.BENCH
PARSER, ARGUMENT = TRIAL.MATH, memo.argument
REPORT = memo.REPORT / "archived_phase_census"
LOCK = REPORT / "protocol.json"
OUTPUT = REPORT / "counts.json"
THINK = 100269
RENDERED_CLOSER = re.compile(r"(?m)^[ \t]*(?P<closer></think>)[ \t]*(?=\r?$)")
TAIL_BUDGET = 28


def files_for():
    """List cohort tapes without looking at their text or decoded answers."""
    return {
        "previous_768": {"cap": 768, "batch": 12, "kind": "rows", "paths": [BENCH.raw_path("joint","holdout",g) for g in (3,4)], "primary": True},
        "short_support_256": {"cap": 256, "batch": 8, "kind": "rows", "paths": [TRIAL.path_for("support","student",0)], "primary": True},
        "different_support_384": {"cap": 384, "batch": 1, "kind": "native_cases", "paths": [memo.WORK/f"experiment_gpu{g}.json" for g in (3,4)], "primary": True},
        "previous_2048_reruns": {"cap": 2048, "batch": 12, "kind": "rows", "paths": [long_probe.WORK/"joint_holdout_gpu3.json"], "primary": False},
        "previous_768_gpu3_reruns": {"cap": 768, "batch": 12, "kind": "rows", "paths": [BENCH.WORK/"second_half_on_gpu3"/"joint_holdout_gpu3.json"], "primary": False},
        "short_support_256_b1_screen": {"cap": 256, "batch": 1, "kind": "native_cases", "paths": [TRIAL.WORK/"discovery.json"], "primary": False},
    }


def read_group(cohort):
    for name in cohort["paths"]:
        raw = BENCH.read(Path(name))
        if cohort["kind"]=="rows":
            yield from raw["rows"]
        else:
            yield from (row["native"] for row in raw["cases"].values() if "native" in row)


def freeze():
    if LOCK.exists():
        protocol = BENCH.read(LOCK)
        for filepath,digest in protocol["pins"].items():
            verify(Path(filepath),digest)
        return protocol
    report = files_for()
    short = BENCH.read(TRIAL.LOCK)
    old = BENCH.read(BENCH.LOCK)
    phase = BENCH.read(memo.LOCK)
    student = short["models"]["student"]
    if BENCH.object_hash(student)!=BENCH.object_hash(old["models"]["joint"]):
        raise ValueError("The archive receiver checkpoint does not match")
    tok_path = Path(student["path"])/"tokenizer.json"
    verify(tok_path,student["files"]["tokenizer.json"])
    paired = BENCH.read(TRIAL.REPORT/"action_results.json")
    phase_summary = BENCH.read(memo.REPORT/"branch_summary.json")
    eos_support = BENCH.read(TRIAL.REPORT/"answer_boundary"/"fit.json")
    seen = {case["id"] for case in short["support"]} | {x["case"]["id"] for x in phase["supports"]}
    revealed = set(paired["screened_ids"]) | {case["id"] for case in phase_summary["cloned_comparisons"]}
    observed_boundary = set(eos_support["boundaries"])
    source_math = TRIAL.path_for("support","math31",0)
    paths = {Path(__file__),Path(PARSER.__file__),Path(ARGUMENT.__file__),Path(memo.__file__),tok_path,BENCH.LOCK,
             TRIAL.LOCK,memo.LOCK,long_probe.LOCK,BENCH.REPORT/"second_half_replica_protocol.json",source_math,
             TRIAL.REPORT/"action_results.json",memo.REPORT/"branch_summary.json",TRIAL.REPORT/"answer_boundary"/"fit.json",
             TRIAL.REPORT/"discovery.json",TRIAL.REPORT/"fit.json"}
    long_ids = BENCH.read(long_probe.LOCK)["ids"]
    expected = {"previous_768":[q["id"] for gpu in (3,4) for q in old["holdout"][gpu-3::2]],
                "short_support_256":[q["id"] for q in short["support"]],
                "different_support_384":[e["case"]["id"] for gpu in (3,4) for e in phase["supports"][gpu-3::2]],
                "previous_2048_reruns":long_ids,
                "previous_768_gpu3_reruns":[q["id"] for q in old["holdout"][1::2]],
                "short_support_256_b1_screen":paired["screened_ids"]}
    for label,cohort in report.items():
        paths.update(cohort["paths"])
        cohort["paths"] = list(map(str,cohort["paths"]))
        observed = [row["id"] for row in read_group(cohort)]
        if len(observed)!=len(set(observed)) or set(observed)!=set(expected[label]):
            raise ValueError(f"Saved continuation cohort changed at {label}")
        cohort["ids"] = observed
        for name in cohort["paths"]:
            raw = BENCH.read(Path(name))
            expected_lock = memo.LOCK if label=="different_support_384" else long_probe.LOCK if label=="previous_2048_reruns" else TRIAL.LOCK if label.startswith("short_") else BENCH.LOCK
            if label=="previous_768_gpu3_reruns":
                replica = BENCH.read(BENCH.REPORT/"second_half_replica_protocol.json")
                verify(BENCH.LOCK,replica["source_protocol_sha256"])
                if replica["ordered_ids"]!=observed:
                    raise ValueError("GPU3 replica changed its registered ordering")
            if label=="short_support_256_b1_screen":
                verify(Path(name),BENCH.read(TRIAL.REPORT/"fit.json")["discovery_sha256"])
            elif raw["protocol_sha256"]!=sha(expected_lock):
                raise ValueError(f"Unexpected tape protocol {name}")
            if label.startswith("previous_") and raw["spec_sha256"]!=BENCH.object_hash(student):
                raise ValueError(f"Replayed checkpoint changed at {name}")
    result = {"pins":{str(p):sha(p) for p in sorted(paths)},"groups":report,"think_token":THINK,
              "receiver_parameters":student["parameters"],"scorer":str(Path(PARSER.__file__)),"tokenizer":str(tok_path),
              "atomic_only_sanity_check": {"protocol_sha256":"7a28d138d6a65f3f5b6ec23fea082d6634b8a9547c66f2fa397fb85bfd5ba99b",
                                            "primary_had_atomic_token":0,"cohort_unchanged":True},
              "prior_short_B1_screen_or_phase_fork":sorted(revealed),"prior_EOS_boundary_diagnostic":sorted(observed_boundary),
              "all_previous_short_and_phase_pilot_supports":sorted(seen),"min_tail_tokens":TAIL_BUDGET,
              "availability": "Only existing raw natural joint-student token continuations, caps and terminal IDs. "
                  "Primary distinct questions are the prior published arithmetic holdout, short supports and separate phase archive. "
                  "Reruns are paired and never additive. Other artifacts either change receiver, modify the generation path, "
                  "or lack a matching raw tape or archived source proof. No access to the current unopened holdout begins.",
              "before": "Pinned exact last formal numeric declaration before the first generated standalone closing-think tag (including the exact multi-token spelling); "
                  "or no such parseable declaration and matching numerically verified operation from a strict teacher-native trace. "
                  "Earlier, overwritten declarations and lexical mentions do not qualify.",
              "after": "First and later parseable declarations after the closing-think token, with every value parsed by "
                  "the frozen rational parser. Final correctness uses the original pinned last declaration; native EOS is separate.",
              "phase_candidate": "Verified before tag, failed strict continuation, and 28 or more generation steps left. "
                  "A ready matched contrast additionally requires an existing verified native teacher equation and exact same-size "
                  "coherently corrupted memo, plus an unexposed question."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,result)
    print("frozen",{k:len(v["ids"]) for k,v in report.items()},sha(LOCK),flush=True)
    return result


def declarations(text):
    matches = list(PARSER.DECLARATION.finditer(text))
    values = []
    for i,event in enumerate(matches):
        stop = matches[i+1].start() if i+1<len(matches) else len(text)
        value = PARSER.final_rational(text[event.start():stop])
        if value is not None:
            values.append(str(value))
    return values


def reference_operations(tok):
    source = BENCH.read(TRIAL.path_for("support","math31",0))
    if source["model_sha256"]!=BENCH.object_hash(BENCH.read(TRIAL.LOCK)["models"]["math31"]):
        raise ValueError("Short official source changed")
    choices = {}
    for row in source["rows"]:
        if not row["strict"]:
            continue
        raw = tok.decode(row["tokens"],skip_special_tokens=False)
        verified = [x for x in ARGUMENT.indexed_equations(raw) if str(x["c"])==row["answer"]]
        choices[row["id"]] = {"keys":[memo.equation_key(x) for x in verified],
                              "suitable_memo":any(memo.memo_variants(tok,x) is not None for x in verified)}
    for member in BENCH.read(memo.LOCK)["supports"]:
        choices[member["case"]["id"]] = {"keys":[member["memo"]["teacher_operation"]],"suitable_memo":True}
    return choices


def boundary_at(tok,tokens,char_offset):
    low,high = 0,len(tokens)
    while low<high:
        mid = (low+high)//2
        if len(tok.decode(tokens[:mid],skip_special_tokens=False)) < char_offset:
            low = mid+1
        else:
            high = mid
    return low


def displayed_tag(tok,tokens,decoded,mark):
    start_char,end_char = mark.span("closer")
    start_token = boundary_at(tok,tokens,start_char)
    end_token = boundary_at(tok,tokens,end_char)
    head = tok.decode(tokens[:start_token],skip_special_tokens=False)
    tail = tok.decode(tokens[:end_token],skip_special_tokens=False)
    if tail[:end_char]!=decoded[:end_char] or tail[end_char:].strip():
        raise ValueError("The rendered close tag is not an exact native token boundary")
    if len(head)>start_char:
        start_token -= 1
    ids = tokens[start_token:end_token]
    return {"ids":ids,"visible":tok.decode(ids,skip_special_tokens=False),"end_token_offset":end_token,
            "start_token_offset":start_token}


def classify(tok,row,q,source,cap):
    key = row["id"]
    gold = q["gold"]
    tokens = row["tokens"]
    stop = row["terminal"]
    eos = stop is not None
    if (row["strict"]!=(eos and row["correct"]) or (eos and (stop not in TRIAL.bench.STOPS or len(tokens)>=cap))
        or (not eos and len(tokens)!=cap)):
        raise ValueError(f"Inconsistent native token budget at {key}")
    if tok.token_to_id("</think>")!=THINK:
        raise ValueError("Different closing-think coordinate")
    decoded = tok.decode(tokens,skip_special_tokens=False)
    markers = list(RENDERED_CLOSER.finditer(decoded))
    archived_end = PARSER.final_rational(decoded.rsplit("</think>",1)[-1])
    if archived_end is None and q["short_compatible"]:
        archived_end = PARSER.rational(decoded.rsplit("</think>",1)[-1])
    if row["correct"]!=(str(archived_end)==gold):
        raise ValueError(f"Pinned exact parser did not reproduce stored numeric score for {key}")
    out = {"id":key,"source":q.get("source","GSM8K"),"grade":q.get("grade"),"eos":eos,"strict":row["strict"],
           "correct_final":row["correct"],"final_numeric":row["answer"],"closing_tag_count":len(markers),"atomic_closer_count":tokens.count(THINK),
           "cap":cap,"teacher_memo_available":source is not None and source["suitable_memo"],"category":"no_closing_tag"}
    if not markers:
        return out
    tag_sequences = [displayed_tag(tok,tokens,decoded,marker) for marker in markers]
    index = tag_sequences[0]["end_token_offset"]
    pre = decoded[:markers[0].start("closer")]
    after = decoded[markers[0].end("closer"):]
    pre_last = PARSER.final_rational(pre)
    pre_prior = declarations(pre)
    pre_declared = str(pre_last)==gold
    if source is None:
        matched_proof = False
    else:
        matched_proof = any(memo.equation_key(x) in source["keys"] for x in ARGUMENT.indexed_equations(pre))
    verified = pre_declared or (pre_last is None and matched_proof)
    post = declarations(after)
    if not post:
        stage = "no_parseable_post_answer"
    elif post[0]!=gold:
        stage = "first_post_wrong"
    elif any(x!=gold for x in post[1:]):
        stage = "first_post_right_later_wrong"
    else:
        stage = "first_post_right_no_later_wrong"
    out.update(category=stage,displayed_tag_sequences=tag_sequences,pre_verified=verified,pre_declared_exact=pre_declared,pre_matches_teacher_proof=matched_proof,
               pre_earlier_correct=gold in pre_prior,post_values=post,post_first_correct=bool(post and post[0]==gold),
               post_first_wrong_later_right=bool(post and post[0]!=gold and gold in post[1:]),
               tag_after_tokens=index,tokens_left_after_tag=cap-index,
               phase_failed=verified and not row["strict"],
               phase_budget=verified and not row["strict"] and cap-index>=TAIL_BUDGET)
    if verified and not row["strict"]:
        out["failure_kind"] = "correct_but_no_eos" if row["correct"] else "wrong_final_value" if row["answer"] is not None else "no_final_scalar"
    return out


def measures(rows,protocol):
    adds = lambda key:sum(bool(row.get(key)) for row in rows)
    eligible = [r for r in rows if r.get("phase_budget")]
    ready = [r for r in eligible if r["teacher_memo_available"]]
    known = set(protocol["prior_short_B1_screen_or_phase_fork"])
    inspected = known|set(protocol["prior_EOS_boundary_diagnostic"])
    prior = set(protocol["all_previous_short_and_phase_pilot_supports"])
    counts = {"rows":len(rows),"eos":adds("eos"),"exact_final":adds("correct_final"),"strict":adds("strict"),
              "has_tag":sum(r["closing_tag_count"]>0 for r in rows),
              "has_atomic_tag":sum(r["atomic_closer_count"]>0 for r in rows),"pre_verified":adds("pre_verified"),
              "pre_declared_exact":adds("pre_declared_exact"),"pre_matches_teacher_proof":adds("pre_matches_teacher_proof"),
              "post_first_correct":adds("post_first_correct"),"post_first_wrong_later_right":adds("post_first_wrong_later_right"),
              "post_status":dict(Counter(r["category"] for r in rows)),"phase_failures":adds("phase_failed"),
              "phase_failure_types":dict(Counter(r["failure_kind"] for r in rows if r.get("phase_failed"))),
              "phase_failed_with_budget":len(eligible),"has_source_memo":adds("teacher_memo_available"),
              "eligible_ids":[r["id"] for r in eligible],"archived_memo_ready_ids":[r["id"] for r in ready]}
    spells = Counter(tuple(x["ids"]) for r in rows for x in r.get("displayed_tag_sequences",[]))
    counts["displayed_tag_token_sequence_types"] = [{"ids":list(ids),"occurrences":qty} for ids,qty in spells.most_common()]
    for name,exclude in (("excluding_already_screened_or_forked",known),("also_excluding_prior_EOS_diagnostic",inspected),
                         ("excluding_all_previous_short_and_phase_supports",prior)):
        counts[name] = {"eligible":sum(r["id"] not in exclude for r in eligible),"archived_memo_ready":sum(r["id"] not in exclude for r in ready)}
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","scan"))
    args = parser.parse_args()
    protocol = freeze()
    if args.mode=="freeze":
        return
    tok = Tokenizer.from_file(protocol["tokenizer"])
    old = BENCH.read(BENCH.LOCK)
    short = BENCH.read(TRIAL.LOCK)
    phase = BENCH.read(memo.LOCK)
    cases = {q["id"]:q|{"short_compatible":False} for q in old["holdout"]}
    cases.update((q["id"],q|{"short_compatible":True}) for q in short["support"])
    cases.update((q["id"],q|{"short_compatible":True}) for q in (x["case"] for x in phase["supports"]))
    if len(cases)!=128:
        raise ValueError("Expected 128 independent archived recipient questions")
    sources = reference_operations(tok)
    groups,unique = {},[]
    for name,cohort in protocol["groups"].items():
        rows = [classify(tok,row,cases[row["id"]],sources.get(row["id"]),cohort["cap"]) for row in read_group(cohort)]
        if rows and [r["id"] for r in rows]!=cohort["ids"]:
            raise ValueError(f"Frozen roster changed at {name}")
        groups[name] = {"summary":measures(rows,protocol),"rows":rows}
        if cohort["primary"]:
            unique.extend(rows)
    pilot = {key:row["audit"] for name in protocol["groups"]["different_support_384"]["paths"]
             for key,row in BENCH.read(Path(name))["cases"].items()}
    marker_parity = [{"id":r["id"],"archived_pilot_offset":None if pilot[r["id"]] is None else pilot[r["id"]]["offset"],
                      "census_displayed_offset":r.get("tag_after_tokens")}
                     for r in groups["different_support_384"]["rows"]]
    result = {"protocol_sha256":sha(LOCK),"unique_primary":measures(unique,protocol),"groups":groups,
              "previous_pilot_marker_parity":marker_parity}
    write_json(OUTPUT,result)
    print(result["unique_primary"],flush=True)


if __name__ == "__main__":
    main()
