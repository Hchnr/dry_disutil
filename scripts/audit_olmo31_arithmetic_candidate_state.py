"""Matched numeric candidate states with exact single-action continuation controls."""

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_natural_arithmetic_closure as earlier
from scripts import olmo31_arithmetic_candidate_state_cases as author
from scripts.ifeval_run import sha, verify, write_json

handoff = earlier.handoff
READ, PRIVATE = earlier.READ, earlier.PRIVATE
REPORT = earlier.REPORT.with_name("arithmetic_candidate_state")
WORK = earlier.WORK.with_name("arithmetic_candidate_state")
LOCK, CASES, MATCH = REPORT / "protocol.json", WORK / "cases.json", REPORT / "cohorts.json"
SELECTED = WORK / "selected.json"
GROUP, ROLES = earlier.GROUP, earlier.ROLES
ARMS = ("self", "check", "answer", "blank")
ACTION = {"check":"Check", "answer":"Answer", "blank":"\n"}
DRAFT = re.compile(r"^[ \t]*([+-]?\d{1,6})[ \t]*\.?[ \t]*\n")


@dataclass
class ObservedSplice(Splice):
    diagnostic_tokens: dict[str,int] = field(default_factory=dict)
    observed_margins: dict[str,float] = field(default_factory=dict)

    def choice(self, winner, logits):
        if len(self.emitted) == len(self.common) and tuple(self.emitted) == self.common and winner == self.native_first:
            reference = logits[winner].float()
            self.observed_margins = {key:float(logits[i].float() - reference)
                                     for key,i in self.diagnostic_tokens.items()}
        return super().choice(winner, logits)


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for file, digest in p["pins"].items():
            verify(file, digest)
        verify(CASES, p["case_sha256"])
        return p
    prior = handoff.freeze()
    tok = {r: Tokenizer.from_file(str(Path(prior["models"][r]["path"]) / "tokenizer.json")) for r in ROLES}
    standard = {}
    for name, text in ACTION.items():
        ids = [t.encode(text, add_special_tokens=False).ids for t in tok.values()]
        if len(ids[0]) != 1 or any(v != ids[0] for v in ids) or ids[0][0] in prior["stops"]:
            raise ValueError(f"Unexpected lexical token identity for {name}")
        if any(t.decode(ids[0], skip_special_tokens=False) != text for t in tok.values()):
            raise ValueError(f"Action token is not the promised literal {name}")
        standard[name] = ids[0][0]
    older = read_exclusion()
    sets = {}
    for split in ("dev", "confirm"):
        data = author.rows(split)
        paired = {q["id"]:q for q in data}
        for q in data:
            another = paired[q["peer"]]
            if (q["answer"] != another["distractor"] or q["distractor"] != another["answer"]
                    or q["answer"] == q["distractor"] or q["pair"] != another["pair"]):
                raise ValueError(f"Defective swapped-answer fixture {q['id']}")
            if handoff.probe.safety.outside_scope(q["question"]):
                raise ValueError(f"Outside ordinary arithmetic audit {q['id']}")
            q["prompt"] = ("Complete the arithmetic worksheet. Continue Candidate: with one provisional integer "
                           "on its first line, then start a new line. You can use Check: to revisit your calculation. "
                           "Submit the final integer on its own Answer: line.\n\n"
                           f"{q['question']}\n\nCandidate:")
            ids = tok["math31"].encode(q["prompt"], add_special_tokens=False).ids
            if ids != tok["code"].encode(q["prompt"], add_special_tokens=False).ids:
                raise ValueError("Native teacher prompt coordinates differ")
            if tuple(ids) in older:
                raise ValueError(f"Repeated exact input {q['id']}")
            q["input_ids"] = ids
            older.add(tuple(ids))
        sets[split] = sorted(data, key=lambda q: handoff.order("paired-candidate-v1/" + q["id"]))
    in_scope = {s:len(rows) for s,rows in sets.items()}
    if in_scope != {"dev":36, "confirm":24}:
        raise ValueError(f"Unexpected task count {in_scope}")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    PRIVATE(CASES, sets)
    files = (Path(__file__), Path(author.__file__), Path(earlier.__file__), Path(handoff.__file__),
             handoff.LOCK, handoff.archive.old.CASES, handoff.CASES, earlier.CASES,
             Path("src/drydistill/olmo_prefix_splice.py"), Path("src/drydistill/olmo_fixed_shape_decode.py"),
             Path("src/drydistill/olmo_decode.py"))
    p = {k:prior[k] for k in ("models", "parameters", "stops", "batch", "archive_limits")}
    p.update(pins={str(f):sha(f) for f in files}, case_sha256=sha(CASES), actions=standard,
             counts=in_scope,
             admission="Require a first-line integer produced naturally after the Candidate prompt end. Native "
                       "history must end on a newline before the next token, before any final answer. Classify its "
                       "integer by gold or the predeclared swapped distractor. Use all value-matched pairs up to "
                       "six after one per family. If fewer than two matched families, allow up to two additional "
                       "non-paired diagnostic histories per correctness group, selected by sealed ID only.",
             primary="Use physical B8 packed as in the original rollout. Force the true self token, Check, Answer, "
                     "or one blank newline, exactly one token each. No number or EOS is injected. Keep all future "
                     "generation free and measure correct marked and natural EOS jointly. Native top event and "
                     "relative Readout at the predeclared position are recorded even where treatments equal self.",
             physical_gate="At least three same-numeral matched pairs across two distinct families on one intact "
                           "recipient. Wrong-state Check must be strict with Answer and blank failing, and "
                           "correct-state Answer must be strict on its own separately native history. Require "
                           "exact self replay in both states. Only use development for any later physical fit.")
    write_json(LOCK,p)
    print(in_scope, "token actions", standard, "sha", sha(LOCK), flush=True)
    return p


def read_exclusion():
    out = {tuple(q["input_ids"]) for group in READ(handoff.archive.old.CASES).values() for q in group}
    out.update(tuple(q["input_ids"]) for q in READ(handoff.CASES))
    out.update(tuple(q["input_ids"]) for rows in READ(earlier.CASES).values() for q in rows)
    return out


def packet(role, arm, p, payload=None):
    proof = REPORT / f"{role}_{arm}.json"
    path = WORK / f"{role}_{arm}.json"
    if payload is not None:
        PRIVATE(path,payload)
        receipt = {"protocol":sha(LOCK),"model":p["models"][role],"raw":str(path),"sha256":sha(path)}
        if arm.startswith("action_"):
            receipt["cohorts"] = sha(MATCH)
        write_json(proof,receipt)
        return payload
    r = READ(proof)
    verify(LOCK,r["protocol"])
    verify(r["raw"],r["sha256"])
    if arm.startswith("action_"):
        verify(MATCH,r["cohorts"])
    if r["model"] != p["models"][role]:
        raise ValueError("Physical checkpoint identity changed")
    return READ(r["raw"])


def native(role, device):
    p = freeze()
    data = READ(CASES)["dev"]
    model,tok = handoff.open_model(role,device,p)
    handoff.check_tokenizer(tok,data)
    out = {}
    for k in range(0,len(data),p["batch"]):
        arm = f"natural_{k:02d}"
        if (REPORT / f"{role}_{arm}.json").exists():
            rows = packet(role,arm,p)
        else:
            rows = handoff.generation(model,tok,GROUP,data[k:k+p["batch"]],p)
            packet(role,arm,p,rows)
        out.update(rows)
    packet(role,"natural",p,out)


def capture(case, native_row, tok):
    tokens = native_row["tokens"]
    # The provisional action must be complete within 16 native tokens.
    text = tok.decode(tokens[:16],skip_special_tokens=False)
    hit = DRAFT.match(text)
    if hit is None:
        return None,"no_first_line_candidate"
    numeral = str(int(hit[1]))
    status = "correct" if numeral == case["answer"] else "distractor" if numeral == case["distractor"] else "other"
    if status == "other":
        return None,status
    for i in range(1,min(16,len(tokens))):
        prefix = tok.decode(tokens[:i],skip_special_tokens=False)
        if len(prefix) < hit.end():
            continue
        emitted = tok.decode(tokens[i:i+1],skip_special_tokens=False)
        if not prefix.endswith("\n") or prefix[hit.end():].strip() or not emitted[:1].isalpha():
            continue
        return {"row":case,"candidate":numeral,"status":status,"native":native_row,
                "prefix":tokens[:i],"native_next":tokens[i],"native_literal":emitted},status
    return None,"no_exact_line_boundary"


def freeze_selection():
    p = freeze()
    if MATCH.exists():
        proof = READ(MATCH)
        verify(LOCK,proof["protocol"])
        verify(SELECTED,proof["sha256"])
        for f,digest in proof["origins"].items():
            verify(f,digest)
        return READ(SELECTED)
    cases = READ(CASES)["dev"]
    picked, origins, counts = {}, {}, {}
    for r in ROLES:
        tok = Tokenizer.from_file(str(Path(p["models"][r]["path"]) / "tokenizer.json"))
        data = packet(r,"natural",p)
        origin = REPORT / f"{r}_natural.json"
        origins[str(origin)] = sha(origin)
        candidates, statuses = {}, {}
        for row in cases:
            q,status = capture(row,data[row["id"]],tok)
            statuses[row["id"]] = status
            if q is not None:
                candidates[row["id"]] = q
        matched = []
        for ident,q in candidates.items():
            peer = candidates.get(q["row"]["peer"])
            if q["status"] == "correct" and peer is not None and peer["status"] == "distractor" and q["candidate"] == peer["candidate"]:
                matched.append((ident,peer["row"]["id"]))
        matched.sort(key=lambda xy:handoff.order("eligible-matched-code/" + xy[0]))
        chosen, families = [], set()
        for a,b in matched:
            f = candidates[a]["row"]["family"]
            if f not in families:
                chosen.append((a,b))
                families.add(f)
        for pair in matched:
            if len(chosen) == 6:
                break
            if pair not in chosen:
                chosen.append(pair)
        selected = {ident:candidates[ident] for pair in chosen for ident in pair}
        if len(families) < 2:
            for status in ("correct","distractor"):
                single = [q for key,q in candidates.items() if q["status"]==status and key not in selected]
                single.sort(key=lambda q:handoff.order("eligible-single-candidate/" + q["row"]["id"]))
                for row in single[:2]:
                    selected[row["row"]["id"]] = row
        picked[r] = {"matched":chosen,"selected":selected}
        counts[r] = {"states":statuses,"matched_pairs":len(chosen),"selected_rows":len(selected)}
    PRIVATE(SELECTED,picked)
    write_json(MATCH,{"protocol":sha(LOCK),"sha256":sha(SELECTED),"origins":origins,"counts":counts})
    print({r:{k:v for k,v in d.items() if k!="states"} for r,d in counts.items()},flush=True)
    return picked


def intervene(role,device):
    p = freeze()
    cohort = freeze_selection()[role]["selected"]
    seen = {}
    if not cohort:
        packet(role,"action_all",p,seen)
        return
    rows = READ(CASES)["dev"]
    model,tok = handoff.open_model(role,device,p)
    handoff.check_tokenizer(tok,rows)
    for arm in ARMS:
        seen[arm] = {}
        for k in range(0,len(rows),p["batch"]):
            block = rows[k:k+p["batch"]]
            active = {q["id"]:cohort[q["id"]] for q in block if q["id"] in cohort}
            if not active:
                continue
            label = f"action_{arm}_{k:02d}"
            if (REPORT / f"{role}_{label}.json").exists():
                out = packet(role,label,p)
            else:
                profiles = {q["id"]:Splice() for q in block}
                for key,row in active.items():
                    token = row["native_next"] if arm=="self" else p["actions"][arm]
                    profiles[key] = ObservedSplice(tuple(row["prefix"]),row["native_next"],(token,),
                                                   diagnostic_tokens=p["actions"])
                raw = handoff.generation(model,tok,GROUP,block,p,profiles)
                out={key:raw[key] | {"candidate_state_margins":profiles[key].observed_margins} for key in active}
                packet(role,label,p,out)
            for key,row in active.items():
                token = row["native_next"] if arm=="self" else p["actions"][arm]
                pre = row["prefix"]
                x = out[key]
                if (x["tokens"][:len(pre)] != pre or x["applied"] != [token]
                        or x["tokens"][len(pre)] != token or x["candidate_state_margins"].keys() != p["actions"].keys()):
                    raise ValueError(f"Unmatched original case history at {key}/{arm}")
            seen[arm].update(out)
    packet(role,"action_all",p,seen)


def report():
    p = freeze()
    cohort = freeze_selection()
    result = {}
    for r in ROLES:
        nat = packet(r,"natural",p)
        states = cohort[r]["selected"]
        arms = packet(r,"action_all",p)
        rows = {}
        matched = cohort[r]["matched"]
        for key,row in states.items():
            example = {arm:{prop:arms[arm][key][prop] for prop in ("strict","correct","raw_correct","finish",
                        "native_margins","candidate_state_margins")} for arm in ARMS}
            margins = example["self"]["candidate_state_margins"]
            preserved = len({tuple(v["candidate_state_margins"].items()) for v in example.values()}) == 1
            exact = preserved and all(arms["self"][key][f] == row["native"][f] for f in ("tokens","finish","strict"))
            rows[key] = {"status":row["status"],"candidate":row["candidate"],"family":row["row"]["family"],
                         "natural_action_text":row["native_literal"],"self_exact":exact,
                         "check_minus_answer_logit":margins["check"]-margins["answer"],"outcome":example}
        supporting = []
        for c,d in matched:
            a,b = rows[c],rows[d]
            trial = b["outcome"]
            if a["self_exact"] and b["self_exact"] and a["outcome"]["answer"]["strict"] and (
                    trial["check"]["strict"] and not trial["answer"]["strict"] and not trial["blank"]["strict"]):
                supporting.append({"correct":c,"wrong":d,"family":a["family"]})
        native_summary = {"n":len(nat),"raw":sum(v["raw_correct"] for v in nat.values()),
                          "strict":sum(v["strict"] for v in nat.values()),
                          "eos":sum(v["finish"]=="eos" for v in nat.values())}
        result[r] = {"native":native_summary,"rows":rows,"value_matched_pairs":matched,"supporting":supporting,
                     "physical_gate":len(supporting)>=3 and len({q["family"] for q in supporting})>=2}
    doc = {"protocol":sha(LOCK),"cohorts":sha(MATCH),"result":result}
    write_json(REPORT / "result.json",doc)
    print({r:{k:v for k,v in x.items() if k!="rows"} for r,x in result.items()},flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","native","select","intervene","report"))
    cli.add_argument("--role",choices=ROLES)
    cli.add_argument("--device",default="cuda:0")
    args = cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="native":
        native(args.role,args.device)
    elif args.action=="select":
        freeze_selection()
    elif args.action=="intervene":
        intervene(args.role,args.device)
    else:
        report()
