"""Transport only a teacher's verified numeric right operand in the student's own proof."""

import argparse
import re
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import olmo3_verified_proof_transport as proof
from scripts.ifeval_run import sha, verify, write_json

PREVIOUS = proof.previous
REPORT = PREVIOUS.REPORT / "verified_argument_transport"
WORK = PREVIOUS.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
CANDIDATE = REPORT / "candidate.json"


def indexed_equations(text):
    normalized = text
    for label,symbol in proof.ALIASES.items():
        normalized = normalized.replace(label,symbol.ljust(len(label)))
    previous = 0
    rows = []
    for line in normalized.splitlines(keepends=True):
        search = 0
        while match := proof.EQUATION.search(line,search):
            search = match.start("b")
            try:
                a,b,c = [proof.number(match[name]) for name in ("a","b","c")]
                op = match["op"]
                if proof.OPS[op](a,b) != c:
                    continue
            except (ValueError, ZeroDivisionError):
                continue
            start,stop = previous+match.start("b"),previous+match.end("b")
            while start<stop and text[start].isspace():
                start += 1
            rows.append({"a":a,"b":b,"c":c,"op":op,"source":text[start:stop],"range":(start,stop)})
        previous += len(line)
    return rows


def exact_token_window(tok,tokens,bounds):
    offsets = {len(tok.decode(tokens[:i],skip_special_tokens=False)):i for i in range(len(tokens)+1)}
    if all(bound in offsets for bound in bounds):
        return tuple(offsets[bound] for bound in bounds)
    return None


def aligned(tok,q,native,donors):
    native_text = tok.decode(native["tokens"],skip_special_tokens=False)
    student_equations = indexed_equations(native_text)
    output = {}
    known = set()
    for row in student_equations:
        fixed_operand_seen = row["a"] in known
        known.add(row["c"])
        if not fixed_operand_seen or str(row["c"])==q["gold"]:
            continue
        span = exact_token_window(tok,native["tokens"],row["range"])
        if span is None:
            continue
        offset,end = span
        base = native["tokens"][offset:end]
        for role,donor in donors.items():
            text = tok.decode(donor["tokens"],skip_special_tokens=False)
            for source in indexed_equations(text):
                if str(source["c"])!=q["gold"] or (source["a"],source["op"])!=(row["a"],row["op"]) or source["b"]==row["b"]:
                    continue
                source_span = exact_token_window(tok,donor["tokens"],source["range"])
                if source_span is None or re.fullmatch(r"\d+(?:/\d+)?",source["source"]) is None:
                    continue
                force = donor["tokens"][source_span[0]:source_span[1]]
                numerator,sep,denominator = source["source"].partition("/")
                replacement = str((int(numerator[0])+1)%10)+numerator[1:]+sep+denominator
                wrong = tok.encode(replacement,add_special_tokens=False).ids
                if len(force)!=len(base) or len(wrong)!=len(base) or list(base) in (force,wrong) or not 1<=len(force)<=5:
                    continue
                payload = {"offset":offset,"force_length":len(force),"donor_roles":[role],"donor_block":force,
                           "corrupted_block":wrong,"student_argument":row["source"],"donor_text":source["source"],
                           "corrupted_argument":replacement,"shared_operand":str(row["a"]),"op":row["op"],
                           "student_result":str(row["c"]),"teacher_result":str(source["c"])}
                output.setdefault((offset,tuple(force)),payload)
    return sorted(output.values(),key=lambda x:(x["offset"],x["force_length"],x["donor_block"]))[:2]


def freeze():
    if LOCK.exists():
        result = PREVIOUS.bench.read(LOCK)
        for path,digest in result["pins"].items():
            verify(Path(path),digest)
        return result
    parent = proof.freeze()
    previous = PREVIOUS.freeze()
    old = PREVIOUS.bench.read(PREVIOUS.WORK/"discovery.json")["cases"]
    tok = Tokenizer.from_file(str(Path(previous["models"]["student"]["path"])/"tokenizer.json"))
    donors = {role:proof.action.scores_by_id(previous,role) for role in ("math31","think")}
    supports = []
    for item in parent["supports"]:
        q,native = item["case"],item["archived_student"]
        source = {role:donors[role][q["id"]] for role in old[q["id"]]["teacher_strict"]}
        proposals = aligned(tok,q,native,source)
        if proposals:
            supports.append({"case":q,"archived_student":native,"proposals":proposals})
    paths = [Path(__file__),proof.LOCK,Path(proof.__file__),*map(Path,parent["pins"])]
    config = {"pins":{str(path):sha(path) for path in paths},"cap":parent["cap"],"stops":parent["stops"],
              "supports":supports,"student_competition_max_gap":8.0,"max_changed_readout_rows":4,
              "row_relative_limit":parent["row_relative_limit"],"holdout_count":parent["holdout_count"],
              "target": "An already verified student value is the shared arithmetic left operand. Keep its native lexical history. "
                        "Select only an independently successful teacher's changed numeric operand when the verified result is "
                        "correct, the student calculation's result is incorrect, and the operand token spans align exactly. "
                        "Force the original teacher operand, native operand, or same-length first-digit-corrupted operand. "
                        "Release before equals sign/result/answer/EOS. Gate on teacher-only exact natural strict success."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,config)
    print([(s["case"]["id"],s["proposals"]) for s in supports],flush=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","fit","holdout"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args = parser.parse_args()
    config = freeze()
    if args.mode=="freeze":
        return
    if args.gpu is None:
        parser.error("GPU mode requires --gpu")
    with patch.multiple(proof,REPORT=REPORT,WORK=WORK,LOCK=LOCK,FIT=FIT,CANDIDATE=CANDIDATE):
        if args.mode=="fit":
            for gpu in (3,4):
                if config["supports"][gpu-3::2]:
                    continue
                torch.save({},proof.states_path(gpu))
                write_json(proof.traces_path(gpu),{"protocol_sha256":sha(LOCK),"frames_sha256":sha(proof.states_path(gpu)),
                                                  "gpu":gpu,"cases":{}})
        with PREVIOUS.device_lease(args.gpu):
            if args.mode=="probe":
                proof.probe(config,args.gpu)
            elif args.mode=="fit":
                proof.fit(config,args.gpu)
            else:
                fit = PREVIOUS.bench.read(FIT)
                verify(LOCK,fit["protocol_sha256"])
                verify(CANDIDATE,fit["candidate_sha256"])
                plan = PREVIOUS.freeze()
                with patch.multiple(PREVIOUS,FIT=FIT,CANDIDATE=CANDIDATE,LOCK=LOCK,WORK=WORK):
                    PREVIOUS.evaluate(plan,"student","holdout",args.gpu)
                    PREVIOUS.evaluate(plan,"candidate","holdout",args.gpu)


if __name__ == "__main__":
    main()
