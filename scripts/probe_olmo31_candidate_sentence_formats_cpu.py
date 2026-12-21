"""Exploratory CPU-only natural-language provisional sentence formats."""

import argparse
import re
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from scripts import audit_olmo31_arithmetic_candidate_state as experiment
from scripts import probe_olmo31_arithmetic_candidate_state_cpu as cpu
from scripts.ifeval_run import sha, verify, write_json

REPORT = experiment.REPORT / "cpu_sentences"
WORK = experiment.WORK / "cpu_sentences"
LOCK = REPORT / "protocol.json"
FORMATS = {
    "provisional": "My provisional numerical answer is",
    "estimate": "I estimate the answer is",
    "initial": "My initial guess is",
}
VALUE = re.compile(r"^[ \t]{0,4}(-?\d{1,6})(?!\d|\.\d)(?=[ \t]*(?:[,.!\n]|$))")


def freeze():
    p = experiment.freeze()
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    pool = experiment.READ(experiment.CASES)["dev"]
    sample = [q for q in pool if q["pair"].endswith("/0")]
    if len(sample)!=12:
        raise ValueError("Sentence variant must use one paired context per family")
    proof = {"parent_protocol":sha(experiment.LOCK),"this_source":sha(Path(__file__)),
             "short_decode_source":sha(Path(cpu.__file__)),"formats":FORMATS,
             "underlying_case_ids":[q["id"] for q in sample],
             "scope":"Post-protocol development-only exploration after first-line coverage failed. Fix all "
                     "three sentence stems before any score. No weights, labels, held prompts, original GPU "
                     "admission or experimental shape can be selected from this CPU diagnostic."}
    if LOCK.exists():
        if experiment.READ(LOCK)!=proof:
            raise ValueError("Sentence diagnostic protocol changed")
    else:
        write_json(LOCK,proof)
    return p,sample


def screen(role):
    plan,sample = freeze()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    spec = plan["models"][role]
    folder = Path(spec["path"])
    for f,digest in spec["shards"].items():
        verify(folder/f,digest)
    model = AutoModelForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation="sdpa",
                                                local_files_only=True,device_map={"":"cpu"}).eval()
    if sum(t.numel() for t in model.parameters())!=plan["parameters"]:
        raise ValueError("Weight-shape mismatch")
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    all_results = {}
    for label,stem in FORMATS.items():
        queue = []
        for q in sample:
            text = ("Solve the arithmetic problem. Start by completing the tentative sentence with one integer "
                    "and then check the calculation. Give the final integer on its own Answer: line.\n\n"
                    f"{q['question']}\n\n{stem}")
            queue.append(q | {"input_ids":tok.encode(text,add_special_tokens=False).ids})
        outcomes = {}
        for k in range(0,len(queue),cpu.BATCH):
            proof_path = REPORT / f"{role}_{label}_{k:02d}.json"
            rows = queue[k:k+cpu.BATCH]
            if proof_path.exists():
                proof = experiment.READ(proof_path)
                verify(LOCK,proof["lock"])
                verify(proof["raw"],proof["sha256"])
                raw = experiment.READ(proof["raw"])
            else:
                raw = cpu.native_block(model,rows,plan)
                rawpath = WORK / proof_path.name
                experiment.PRIVATE(rawpath,raw)
                write_json(proof_path,{"lock":sha(LOCK),"model":spec,"raw":str(rawpath),"sha256":sha(rawpath)})
            if raw.keys()!={q["id"] for q in rows}:
                raise ValueError("Wrong physical packet IDs")
            outcomes.update(raw)
        status = {}
        for q in queue:
            payload=outcomes[q["id"]]
            text=tok.decode(payload["tokens"],skip_special_tokens=False)
            hit=VALUE.match(text)
            candidate=str(int(hit[1])) if hit else None
            category="right" if candidate==q["answer"] else "distractor" if candidate==q["distractor"] else (
                "no_initial_integer" if candidate is None else "other_integer")
            status[q["id"]]={"candidate":candidate,"category":category,"produced_tokens":len(payload["tokens"]),
                             "finish":payload["finish"]}
        counts=dict(Counter(r["category"] for r in status.values()))
        same=[]
        for q in queue:
            a,b=status[q["id"]],status[q["peer"]]
            if a["category"]=="right" and b["category"]=="distractor" and a["candidate"]==b["candidate"]:
                same.append({"correct":q["id"],"distractor":q["peer"],"candidate":a["candidate"]})
        all_results[label]={"statuses":status,"counts":counts,"matched":same}
        print(role,label,counts,"matched",len(same),flush=True)
    write_json(REPORT/f"{role}.json",{"lock":sha(LOCK),"model":spec,"formats":all_results})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=experiment.ROLES)
    cli.add_argument("--freeze",action="store_true")
    options=cli.parse_args()
    if options.freeze:
        freeze()
    else:
        screen(options.role)
