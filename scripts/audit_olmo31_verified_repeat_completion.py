"""Test native numeric completion after a repeated independently verified calculation."""

import argparse
import bisect
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_graft_native_arithmetic_pivots as arithmetic
from scripts import probe_olmo31_unit_semantics as data
from scripts.ifeval_run import sha, verify, write_json

BASE, TRIAL = data.original, data.original.prior.TRIAL
REPORT = BASE.REPORT / "verified_repeat_completion"
LOCK, SOURCE_GATE = REPORT / "protocol.json", REPORT / "source_paired.json"
CAP, BATCH = 1024, 6
MIN_TOKENS, MIN_GAP, MAX_TOKENS = 128, 48, 800
LABEL_MAX_GAP = 6.0
CHECK = re.compile(r"\b(?:check|checking|checked|verify|verifying|verified|confirm|confirming|"
                   r"recheck|double-check|recalculate|recalculating|alternatively|again)\b", re.IGNORECASE)
ARMS = {"completion": "\n\nAnswer:", "verification": "\n\nCheck:"}


def repetition(tok, tokens):
    """Use only completed lines, keeping the first chronological eligible boundary."""
    text = tok.decode(tokens, skip_special_tokens=False)
    boundaries = list(re.finditer(r"\n+", text))
    if not boundaries or not CHECK.search(text):
        return None
    occurrences = list(arithmetic.operations(text, require_true=True))
    if len(occurrences) < 2:
        return None
    offsets = arithmetic.text_offsets(tok, tokens)
    lexical = sorted(offsets)
    ends = [match.start() for match in boundaries]
    seen = {}
    for proof in occurrences:
        last = proof["c_span"][1]
        li = bisect.bisect_left(ends, last)
        if li >= len(ends):
            continue
        edge = boundaries[li].end()
        # The attested boundary must already be emitted, including the line break.
        eligible = bisect.bisect_left(lexical, edge)
        if eligible >= len(lexical):
            continue
        actual = lexical[eligible]
        if text[edge:actual].strip():
            continue
        pos = offsets[actual]
        if pos > MAX_TOKENS:
            break
        first = seen.setdefault(proof["c"], (pos, proof))
        if pos < MIN_TOKENS or pos - first[0] < MIN_GAP:
            continue
        if not CHECK.search(text[max(0, actual-260):actual]):
            continue
        return {"offset": pos, "verified_result": proof["c"], "earlier_offset": first[0],
                "earlier": first[1], "later": proof,
                "context": text[max(0, actual-260):actual]}
    return None


def choose(q, salt):
    return sha256(f"{salt}/{q['id']}".encode()).digest()


def freeze():
    if LOCK.exists():
        plan = data.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    established = BASE.freeze()
    unit = data.freeze()
    established_raw = BASE.WORK/"fixed_masked_raw.json"
    established_summary = BASE.REPORT/"fixed_masked.json"
    verify(established_raw, data.read(established_summary)["raw_sha256"])
    prior_pools = [(BASE.LOCK, established_raw, established),
                   (data.LOCK, data.REPORT/"source_fixed_masked.json", unit)]
    tokenizer = Path(established["models"]["fixed_masked"]["path"])/"tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    sequences = {role:tok.encode(label,add_special_tokens=False).ids for role,label in ARMS.items()}
    if len(set(map(len,sequences.values()))) != 1 or any(
        tok.decode(seq,skip_special_tokens=False) != ARMS[role] for role,seq in sequences.items()
    ) or [i for i, pair in enumerate(zip(*sequences.values(),strict=True)) if pair[0] != pair[1]] != [1]:
        raise ValueError("Action and matched control do not share token count")
    source = {}
    occupied, templates, history = BASE.old_inventory(data.read(BASE.OLDER))
    witnesses = Counter()
    for protocol_path, archive_path, protocol in prior_pools:
        archive = data.read(archive_path)
        verify(protocol_path, archive["protocol_sha256"])
        rows = {q["id"]:q for q in archive["rows"]}
        for case in protocol["cases"]:
            identifier = case["id"]
            original = rows[identifier]
            blocked = BASE.template(case["question"])
            occupied.add(case["author_row_index"])
            templates.add(blocked)
            marker = repetition(tok, original["tokens"])
            group = "repeat" if marker else "sham"
            status = "strict" if original["strict"] else "nonstrict"
            witnesses[f"{group}_{status}"] += 1
            source[identifier] = case | {"archive_gate":group,"archive_status":status}
    # Earlier registered math actions and held outcomes are never used to choose challenge cases.
    pins = [Path(__file__), BASE.SOURCE, tokenizer, Path(arithmetic.__file__), established_summary, *history]
    pins.extend(path for lock, archive, _ in prior_pools for path in (lock, archive))
    for path in sorted(BASE.REPORT.rglob("protocol.json")):
        if path == LOCK:
            continue
        saved = data.read(path)
        rows = saved.get("cases")
        if not isinstance(rows,list):
            continue
        for q in rows:
            if isinstance(q,dict) and isinstance(q.get("question"),str):
                templates.add(BASE.template(q["question"]))
                if type(q.get("author_row_index")) is int:
                    occupied.add(q["author_row_index"])
        pins.append(path)
    groups = {(kind,status):[q for q in source.values() if
                            (q["archive_gate"],q["archive_status"]) == (kind,status)]
              for kind in ("repeat","sham") for status in ("strict","nonstrict")}
    selected = []
    for key, rows in groups.items():
        selected.extend(sorted(rows,key=lambda q:choose(q,"repeat-source-v1"))[:6 if key[0] == "repeat" else 3])
    selected = sorted(selected,key=lambda q:choose(q,"repeat-source-batching-v1"))
    raw = data.read_author()
    challenge = []
    for i,row in enumerate(raw):
        text = row["question"].strip()
        key = BASE.template(text)
        if i in occupied or key in templates:
            continue
        steps, _, gold = row["answer"].rpartition("####")
        if len(BASE.author.verified_steps(steps)) < 4:
            continue
        try:
            gold = str(data.Fraction(gold.strip().replace(",","")))
        except ValueError:
            continue
        ids = tok.encode(BASE.PREFIX+text+"\n\nSolution:\n",add_special_tokens=False).ids
        if len(ids) > 180:
            continue
        challenge.append({"id":f"gsm8k-author-train-{i}", "author_row_index":i, "question":text,
                          "gold":gold,"input_ids":ids})
    untouched, chosen = [], set(templates)
    for q in sorted(challenge,key=lambda q:choose(q,"repeat-unseen-v1")):
        key = BASE.template(q["question"])
        if key in chosen:
            continue
        untouched.append(q)
        chosen.add(key)
        if len(untouched) == 36:
            break
    if len(untouched) != 36 or not selected:
        raise ValueError("Source- or holdout-input inventory is too small")
    result = {"models":{"fixed_masked":established["models"]["fixed_masked"]},"stops":established["stops"],
              "cap":CAP,"batch":BATCH,"actions":sequences,"maximum_label_logit_mismatch":LABEL_MAX_GAP,
              "source":selected,"holdout":untouched,
              "source_archive_trigger_counts":witnesses,"pins":{str(f):sha(f) for f in set(pins)},
              "admission":{"minimum_source_true_only_rescues":3,"maximum_source_baseline_losses":0},
              "scope":"No teacher call, answer token injection, stopping override, or weight fit. Use the first "
                      "repeated exact arithmetic result on separately completed lines, a verification cue in "
                      "the trailing context, and a fixed position band. Equal-length forced Answer/Check labels "
                      "differ by one token; generated number, all subsequent tokens and EOS remain native. "
                      "Trigger consumes the recipient output prefix only. Existing author-source traces enrich "
                      "source; a fixed hash over disjoint author-train inputs locks an untouched challenge split."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,result)
    print("verified repeat study",len(selected),len(untouched),dict(witnesses),sha(LOCK),flush=True)
    return result


class Cue(LogitsProcessor):
    def __init__(self,width,prefixes,tokens,treatment,stops):
        self.width = width
        self.prefixes = prefixes
        self.tokens = tokens
        self.treatment = treatment
        self.stops = stops
        self.audit = {}

    def __call__(self,input_ids,scores):
        pos = input_ids.shape[1]-self.width
        path = self.tokens[self.treatment]
        for index,prefix in self.prefixes.items():
            step = pos-len(prefix)
            if step < 0 or step > len(path):
                continue
            if step == 0:
                live = input_ids[index,self.width:].tolist()
                if live != prefix:
                    self.audit[index] = {"prefix_exact":False}
                    continue
                self.audit[index] = {"prefix_exact":True,"steps":[]}
            event = self.audit.get(index)
            if not event or not event["prefix_exact"]:
                continue
            row = scores[index]
            if step == len(path):
                non_eos = row.clone()
                non_eos[self.stops] = -torch.inf
                eos_margin = row[self.stops].max().float() - non_eos.max().float()
                event["free_first"] = {"argmax":int(row.argmax()),"eos_margin":float(eos_margin)}
                continue
            proposed = path[step]
            arm_actions = {name:seq[step] for name,seq in self.tokens.items()}
            competition = {name:{"rank":int((row>row[token]).sum())+1,
                                  "gap":float(row.max().float()-row[token].float())}
                           for name,token in arm_actions.items()}
            event["steps"].append({"native_argmax":int(row.argmax()),"action":proposed,"actions":competition})
            row.fill_(-torch.inf)
            row[proposed] = 0
        return scores


def generate(model,tok,block,plan,treatment=None,prefixes=None):
    width = max(len(q["input_ids"]) for q in block)
    pad = model.config.pad_token_id
    inputs = [[pad]*(width-len(q["input_ids"]))+q["input_ids"] for q in block]
    masks = [[0]*(width-len(q["input_ids"]))+[1]*len(q["input_ids"]) for q in block]
    config = GenerationConfig(max_new_tokens=plan["cap"],do_sample=False,use_cache=True,
                              eos_token_id=plan["stops"],pad_token_id=pad)
    cue = None if treatment is None else Cue(width,prefixes,plan["actions"],treatment,plan["stops"])
    output = model.generate(input_ids=torch.tensor(inputs,device=model.device),
                            attention_mask=torch.tensor(masks,device=model.device),
                            generation_config=config,logits_processor=[] if cue is None else [cue]).tolist()
    if any(generated[:width]!=prefix for generated,prefix in zip(output,inputs,strict=True)):
        raise ValueError("The native generation prompt has drifted")
    rows = [TRIAL.score(tok,q,generated[width:]) for q,generated in zip(block,output,strict=True)]
    return rows, {} if cue is None else cue.audit


def paired(rows,split):
    gains = []
    for row in rows:
        good = row["arm"]["completion"]["strict"]
        if good and not row["baseline"]["strict"] and not row["arm"]["verification"]["strict"] and row["matched"]:
            gains.append(row["id"])
    losses = [r["id"] for r in rows if r["baseline"]["strict"] and not r["arm"]["completion"]["strict"]]
    keys = ("completion","verification")
    controls = {arm: [row["arm"][arm] for row in rows] for arm in keys} | {"baseline":[q["baseline"] for q in rows]}
    summary = {arm:{"strict":sum(r["strict"] for r in raw),"correct":sum(r["correct"] for r in raw),
                    "eos":sum(r["terminal"] is not None for r in raw)} for arm,raw in controls.items()}
    return {"split":split,"n":len(rows),"raw_trigger_count":sum(q["trigger"] is not None for q in rows),
            "exact_matched_count":sum(q["matched"] for q in rows),"counts":summary,
            "true_only_gains":gains,"against_baseline_losses":losses}


@torch.inference_mode()
def run(plan,split,gpu):
    raw = REPORT/f"{split}_raw.json"
    receipt = REPORT/f"{split}_paired.json"
    if raw.exists() and receipt.exists():
        report = data.read(receipt)
        verify(LOCK,report["protocol_sha256"])
        verify(raw,report["raw_sha256"])
        return report
    if split == "holdout":
        qualified = data.read(SOURCE_GATE)
        verify(LOCK,qualified["protocol_sha256"])
        if not qualified["admitted"]:
            raise ValueError("Source multi-case falsification did not admit holdout decoding")
    result = []
    with BASE.models.leases.gpu_lease(gpu) as device:
        model,tok = BASE.models.open_role(plan,"fixed_masked",device)
        with olmo_layer_rope(model):
            for start in range(0,len(plan[split]),plan["batch"]):
                block = plan[split][start:start+plan["batch"]]
                baseline,_ = generate(model,tok,block,plan)
                triggers = [repetition(tok,row["tokens"]) for row in baseline]
                prefixes = {i:baseline[i]["tokens"][:t["offset"]] for i,t in enumerate(triggers) if t}
                branches = {name:generate(model,tok,block,plan,name,prefixes) if prefixes else (baseline,{})
                            for name in plan["actions"]}
                for i,(b,trig) in enumerate(zip(baseline,triggers,strict=True)):
                    arms = {name:raw_rows[i] for name,(raw_rows,_) in branches.items()}
                    audit = {name:details.get(i) for name,(_,details) in branches.items()}
                    matched = i in prefixes and all(event and event["prefix_exact"] and
                                                   len(event["steps"]) == len(plan["actions"][name]) and
                                                   arms[name]["tokens"][:len(prefixes[i])] == prefixes[i] and
                                                   arms[name]["tokens"][
                                                       len(prefixes[i]):len(prefixes[i])+len(plan["actions"][name])] ==
                                                   plan["actions"][name] for name,event in audit.items())
                    if matched:
                        label = audit["completion"]["steps"][1]["actions"]
                        control = audit["verification"]["steps"][1]["actions"]
                        gap = abs(label["completion"]["gap"]-label["verification"]["gap"])
                        matched = label == control and gap <= plan["maximum_label_logit_mismatch"]
                    if i not in prefixes and any(r!=b for r in arms.values()):
                        raise ValueError("A no-trigger row diverged in the fixed batch")
                    result.append({"id":b["id"],"baseline":b,"trigger":trig,"arm":arms,
                                   "audit":audit,"matched":matched})
                print("verified repeat",split,len(result),paired(result,split),flush=True)
    report = paired(result,split)
    report["admitted"] = (
        len(report["true_only_gains"]) >= plan["admission"]["minimum_source_true_only_rescues"]
        and len(report["against_baseline_losses"]) <= plan["admission"]["maximum_source_baseline_losses"]
    )
    write_json(raw,{"protocol_sha256":sha(LOCK),"gpu":gpu,"rows":result})
    write_json(receipt,report | {"protocol_sha256":sha(LOCK),"raw_sha256":sha(raw)})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","source","holdout"))
    parser.add_argument("--gpu",type=int,default=2)
    args = parser.parse_args()
    plan = freeze()
    if args.stage != "freeze":
        run(plan,args.stage,args.gpu)
