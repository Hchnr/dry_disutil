"""Repeat the exposed physical-compression math panel with a fixed longer cap."""

import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
from time import monotonic

from tokenizers import Tokenizer
import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from scripts import olmo3_compress_fused_teacher as old
from scripts.ifeval_run import sha, verify, write_json


REPORT = old.panel.REPORT / "physical_compression_transfer_extended_math"
WORK = old.panel.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROLES = ("dense_parent", *old.ROLES)
CAP = 3584
SHORT = 2048
DEVICES = {"dense_parent":3,"transferred_support":5,"rewritten_qk":6}


def freeze():
    old_plan = old.freeze()
    primary = old.panel.read(old.panel.LOCK)
    records = primary["rows"]["math"]
    if len(records) != 16 or len({r["id"] for r in records}) != 16 or primary["caps"]["math"] != SHORT:
        raise ValueError("Need the exact 16 already exposed math records and archived cap")
    max_prompt = max(len(r["input_ids"]) for r in records)
    context = (CAP+max_prompt+127)//128*128
    short_context = (SHORT+max_prompt+127)//128*128
    if max_prompt != 142 or context > 4096:
        raise ValueError("Unexpected prompt size or unsafe effective context length")
    sources = {Path(__file__),old.LOCK,old.panel.LOCK,Path(old.panel.__file__),
               Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py")}
    scores, packages = {}, {}
    for role in ROLES:
        reference = old.REPORT/f"{role}_scores.json"
        frozen = old.panel.read(reference)
        archived = old.WORK/f"{role}_math.json"
        verify(archived,frozen["domains"]["math"]["sha256"])
        short = old.panel.read(archived)
        verify(old.LOCK,short["protocol_sha256"])
        if {r["id"] for r in short["rows"]} != {r["id"] for r in records} or len(short["rows"]) != 16:
            raise ValueError("The archived math trajectories differ from the fixed panel")
        if any(r["finish"]=="length" and len(r["tokens"])!=SHORT for r in short["rows"]):
            raise ValueError("A claimed old length stop did not use the entire archived cap")
        scores[role] = str(archived)
        if role=="dense_parent":
            packages[role] = old_plan["fused"]
        else:
            physical = old.REPORT/f"{role}.json"
            packages[role] = old.panel.read(physical)
            verify(old.LOCK,packages[role]["protocol_sha256"])
            sources.add(physical)
        sources.update((reference,archived))
    plan = {"scope":"Same old exposed 16 math prompts. Change only the greedy length cap and required cache capacity. "
                    "No code, held-out questions, weight choice or calibration.",
            "cap":CAP,"old_cap":SHORT,"context":context,"old_context":short_context,"max_prompt":max_prompt,
            "records":records,"batch":primary["batch"],"stops":primary["stops"],"graph":False,
            "decoder":"native eager Decoder and split local/global RoPE, same greedy/EOS scorer",
            "devices":DEVICES,"short_trajectories":scores,"packages":packages,
            "rescue_rule":"Old full-cap length stop, every archived token exactly equals new prefix, new correct value "
                          "and EOS. Already correct old length stops and formerly wrong answers are counted separately.",
            "source_sha256":{str(path):sha(path) for path in sorted(sources)}}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        if old.panel.read(LOCK) != plan:
            raise ValueError("Frozen length-only evaluation changed")
    else:
        write_json(LOCK,plan)
    return plan


@torch.inference_mode()
def evaluate(plan, role):
    if (REPORT/f"{role}_receipt.json").exists():
        raise ValueError("The arm has a complete immutable score receipt")
    gpu = DEVICES[role]
    device = torch.device(f"cuda:{gpu}")
    with (old.panel.WORK.parent/f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        checkpoint = plan["packages"][role]
        folder = Path(checkpoint["path"])
        if role=="dense_parent":
            from scripts import eval_olmo3_think_panel_students as reference
            model,_ = reference.native.load_model(checkpoint,device)
            count = old.panel.read(old.LOCK)["uncompressed_parameters"]
        else:
            for name,digest in checkpoint["files"].items():
                verify(folder/name,digest)
            model = load_paired_parent_vocab(folder,device)
            count = checkpoint["parameters"]
        if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != count:
            raise ValueError(f"Unexpected physical parameter population for {role}")
        tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
        records = plan["records"]
        for row in records:
            if tok.encode(row["prompt"],add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Tokenizer did not reproduce prompt {row['id']}")
        queue = [(row,row["input_ids"],CAP) for row in records]
        witness = old.panel.common.WitnessTokenizer(tok)
        started = monotonic()
        print(role,"strictly loaded; starting",len(queue),"native math generations",flush=True)
        with decoder_layer_rope():
            decoder = Decoder(model,batch=plan["batch"],context=plan["context"],graph=False)
            preflight = decoder.verify(records[0]["input_ids"])
            results = []
            for q,text,n,finish in decoder.generate(queue,plan["stops"],witness,lambda *_:False):
                history = list(witness.ids)
                if n != len(history) or tok.decode(history,skip_special_tokens=False) != text:
                    raise ValueError(f"Native token witness failed for {q['id']}")
                correct,detail = old.panel.score("math",q,text)
                results.append({"id":q["id"],"tokens":history,"finish":finish,"correct":correct,
                                "score":detail,"strict":correct and finish=="eos"})
                write_json(WORK/f"{role}_partial.json",{"protocol_sha256":sha(LOCK),"rows":results,
                                                       "preflight":preflight})
                print(role,len(results),q["id"],n,finish,correct,round(monotonic()-started,2),flush=True)
        if len(results)!=16 or {q["id"] for q in records}!={row["id"] for row in results}:
            raise ValueError("Incomplete exposure-matched math evaluation")
        trace = {"protocol_sha256":sha(LOCK),"rows":results,"preflight":preflight}
        payload = json.dumps(trace,ensure_ascii=False,indent=2).encode()+b"\n"
        archive = REPORT/f"{role}_trajectories.json.gz"
        compressed = gzip.compress(payload,compresslevel=6,mtime=0)
        archive.write_bytes(compressed)
        assert gzip.decompress(archive.read_bytes())==payload
        write_json(REPORT/f"{role}_receipt.json",{"protocol_sha256":sha(LOCK),"parameters":count,
                   "elapsed_seconds":monotonic()-started,"graph":False,"gpu":gpu,
                   "path":archive.name,"raw_sha256":hashlib.sha256(payload).hexdigest(),"gzip_sha256":sha(archive)})


def prefix(short,long):
    for i,(a,b) in enumerate(zip(short,long)):
        if a!=b:
            return i,a,b
    m=min(len(short),len(long))
    return m,short[m] if m<len(short) else None,long[m] if m<len(long) else None


def flags(rows):
    return {"n":len(rows),"strict":sum(x["strict"] for x in rows),"correct":sum(x["correct"] for x in rows),
            "finish":dict(Counter(x["finish"] for x in rows)),"total_tokens":sum(len(x["tokens"]) for x in rows)}


def compare(plan):
    summary={}
    for role in ROLES:
        old_short=old.panel.read(Path(plan["short_trajectories"][role]))["rows"]
        receipt=old.panel.read(REPORT/f"{role}_receipt.json")
        verify(LOCK,receipt["protocol_sha256"])
        archive=REPORT/receipt["path"]
        verify(archive,receipt["gzip_sha256"])
        payload=gzip.decompress(archive.read_bytes())
        if hashlib.sha256(payload).hexdigest()!=receipt["raw_sha256"]:
            raise ValueError(f"Damaged archived witnesses for {role}")
        old_long=json.loads(payload)["rows"]
        long_by_id={q["id"]:q for q in old_long}
        rows=[]
        for before in old_short:
            after=long_by_id[before["id"]]
            a,b=before["tokens"],after["tokens"]
            shared,prev_token,next_token=prefix(a,b)
            matched=shared==len(a)
            length=before["finish"]=="length" and len(a)==SHORT
            rescue=length and matched and after["strict"]
            rows.append({"id":before["id"],"short_n":len(a),"long_n":len(b),"short_finish":before["finish"],
                         "long_finish":after["finish"],"short_correct":before["correct"],"long_correct":after["correct"],
                         "short_strict":before["strict"],"long_strict":after["strict"],"prefix_match":matched,
                         "common_prefix_length":shared,"first_changed_at_zero_based":None if matched else shared,
                         "short_token_at_change":None if matched else prev_token,
                         "long_token_at_change":None if matched else next_token,
                         "strict_length_rescue":rescue,"recovered_previously_wrong_value":rescue and not before["correct"],
                         "same_eos_trajectory":before["finish"]==after["finish"]=="eos" and a==b})
        summary[role]={"short":flags(old_short),"long":flags(old_long),
                       "original_length":sum(row["short_finish"]=="length" for row in rows),
                       "exact_prefix":sum(row["prefix_match"] for row in rows),
                       "prefix_divergences":[row["id"] for row in rows if not row["prefix_match"]],
                       "length_exact_prefix":sum(row["prefix_match"] and row["short_finish"]=="length" for row in rows),
                       "strict_rescues":[row["id"] for row in rows if row["strict_length_rescue"]],
                       "new_correct_values_with_rescue":[row["id"] for row in rows if row["recovered_previously_wrong_value"]],
                       "same_eos_trajectory":sum(row["same_eos_trajectory"] for row in rows),
                       "rows":rows}
    write_json(REPORT/"paired_length.json",{"protocol_sha256":sha(LOCK),"roles":summary})
    print({role:{k:v for k,v in row.items() if k!="rows"} for role,row in summary.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","evaluate","compare"))
    cli.add_argument("--role",choices=ROLES)
    args=cli.parse_args()
    if args.stage=="evaluate" and args.role is None:
        cli.error("Specify one locked role")
    plan=freeze()
    if args.stage=="evaluate":
        evaluate(plan,args.role)
    elif args.stage=="compare":
        compare(plan)
