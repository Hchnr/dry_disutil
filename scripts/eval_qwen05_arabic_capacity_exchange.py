"""Measure a new zero-data Arabic capacity exchange over the two 8192-Han graphs."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import log
from pathlib import Path
import shutil
import unicodedata

import numpy as np
from safetensors.torch import load_file, save_file
from tokenizers import AddedToken, Tokenizer
import torch

from scripts import eval_qwen05_han_row_depth as depth
from scripts import eval_qwen05_han_bpe_row_exchange as han
from scripts import eval_qwen05_smollm2_tokenizer_mapping as base
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_smollm2_mapping_reload import load_visible_qwen


REPORT = depth.ROOT / "arabic1024"
WORK = depth.WORK / "arabic1024"
LOCK = REPORT / "protocol.json"
COUNT, HAN, ROWS, PARAMETERS, GPU = 1024, 8192, 49152, 401_938_304, 1
DATA = {"opus_ar": Path("data/opus100_context_rebalanced_fresh/ar.jsonl"),
        "wmt_ar": Path("data/wmt24pp_vocab_eval/ar_SA.jsonl"),
        "pg19": Path("data/pg19/wiki_pg19_test.jsonl"), "c4": han.CORPORA["c4"],
        "opus_zh": han.CORPORA["opus_zh"], "wmt_zh": han.CORPORA["wmt_zh"]}
read, seal = base.read, base.seal


def is_arabic_word(surface):
    letters = surface.removeprefix(" ")
    return (sum(unicodedata.category(ch).startswith("L") for ch in letters) >= 2
            and all(depth.arabic(ch) and unicodedata.category(ch)[0] in "LM" for ch in letters))


def mapping(cross, native):
    _, _, qwen, smol, _, smol_controls = base.vocabularies()
    qwen_bytes = {i: base.payload(w) for w,i in qwen.items()}
    smol_bytes = {i: base.payload(w) for w,i in smol.items() if w not in smol_controls}
    qwen_values, smol_values = set(qwen_bytes.values()), set(smol_bytes.values())
    already_cross = {row["physical_id"] for row in cross}
    already_native = set(native)
    eligible, old = [], {r["qwen_id"] for r in cross}
    for idx, raw in sorted(qwen_bytes.items()):
        if idx in already_native or idx in old or raw in smol_values:
            continue
        try:
            surface = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if is_arabic_word(surface):
            eligible.append((idx, surface))
    cross_tail = sorted((i for i,u in smol_bytes.items() if i not in already_cross and u.isascii()
                         and len(u)>1 and u not in qwen_values), reverse=True)
    native_tail = sorted((i for i in native if i in qwen_bytes and qwen_bytes[i].isascii()
                          and len(qwen_bytes[i])>1 and qwen_bytes[i] not in smol_values), reverse=True)
    if min(len(eligible),len(cross_tail),len(native_tail)) < COUNT or len(cross) != HAN or not old <= already_native:
        raise ValueError("Cannot perform exact budget-matched Arabic addition on both frozen 8192-Han graphs")
    native_slot = {idx:i for i,idx in enumerate(native)}
    added = [{"qwen_id":i,"text":w,"physical_id":slot,"promoted_graph_id":ROWS+HAN+j,
              "native_replaced_graph_id": pay,"native_physical_id":native_slot[pay]}
             for j,((i,w),slot,pay) in enumerate(zip(eligible[:COUNT],sorted(cross_tail[:COUNT]),native_tail[:COUNT],strict=True))]
    return {"eligible_arabic_absent_from_both":len(eligible),"cross_eligible_ascii":len(cross_tail),
            "native_eligible_ascii":len(native_tail),"rows":added}


def freeze():
    old = read(depth.ROOT / "artifacts.json")["candidates"]
    cross, native = [Path(old[tag]["path"]) for tag in ("cross8","native8")]
    for tag, path in (("cross8",cross),("native8",native)):
        for fname, digest in old[tag]["persisted_tokenizer_sha256"].items():
            verify(path / fname, digest)
    grid = mapping(read(cross / "row_exchange.json")["replacement_rows"],
                   read(native / "visibility.json")["student_to_graph_ids"])
    old_tasks = ((base.LOCK,("docs",)),(han.audit.LOCK,("docs",)),(han.calibration.LOCK,("fit","holdout")),
                 (han.LOCK,("docs",)),(depth.LOCK,("docs",)))
    earlier = [r for path,fields in old_tasks for f in fields for docs in read(path)[f].values() for r in docs]
    key = lambda t: han.audit.normalize(t.encode("utf-8")[:128].decode("utf-8",errors="ignore"))
    known_ids, known_prefix = {r["id"] for r in earlier}, {key(r["text"]) for r in earlier}
    _,_,_,_,qa,sa = base.vocabularies()
    controls = qa.keys() | sa.keys()
    docs, excluded = {}, {}
    for domain,path in DATA.items():
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        selected, reasons = [], Counter()
        for record in sorted(rows,key=lambda r:sha256(f"qwen05-arabic1024-fixed/{domain}/{r['id']}".encode()).digest()):
            text = record["text"].encode("utf-8")[:base.BYTE_CAP].decode("utf-8",errors="ignore")
            marker = key(text)
            if record["id"] in known_ids or marker in known_prefix:
                reasons["prior_exact_id_or_normalized_prefix"] += 1
                continue
            if (len(text.encode("utf-8"))<128 or unicodedata.normalize("NFC",text)!=text or any(t in text for t in controls)
                    or (domain.endswith("_ar") and sum(depth.arabic(c) and unicodedata.category(c)[0]=="L" for c in text)<20)
                    or (domain.endswith("_zh") and sum(han.calibration.han(c) for c in text)<20)):
                reasons["short_non_nfc_control_or_wrong_script"] += 1
                continue
            if len(selected)<24:
                selected.append({"id":record["id"],"text":text,"bytes":len(text.encode("utf-8"))})
                known_prefix.add(marker)
                known_ids.add(record["id"])
        if len(selected)<12:
            raise ValueError(f"The fixed Arabic capacity scope only has {len(selected)} unique {domain} documents")
        docs[domain], excluded[domain] = selected, dict(reasons)
    source = read(depth.LOCK)["baseline_artifacts"]["teacher"]
    for entry in (*old.values(),source):
        verify(Path(entry["path"])/"model.safetensors",entry["model_sha256"])
    paths = (Path(__file__),Path(depth.__file__),Path(han.__file__),Path(base.__file__),
             Path(load_checkpoint.__code__.co_filename),*(f for f,_ in old_tasks),depth.ROOT/"artifacts.json",
             base.SOURCE/"tokenizer.json",base.TARGET/"tokenizer.json",cross/"row_exchange.json",native/"visibility.json",
             *DATA.values())
    plan = {"source_sha256":{str(p):sha(p) for p in paths},"existing":old|{"teacher":source},
            "docs":docs,"exclusions":excluded,"mapping":grid,"parameters":PARAMETERS,"storage_rows":ROWS,
            "retained_common_han_count":HAN,"new_arabic_count":COUNT,"calibration_tokens":0,
            "document_count_rule":"Take 24 per domain in fixed hash order or all eligible if 12–23. "
                                  "Original plan stopped at PG19 with twelve eligible rows before creating any model or score.",
            "rule":"Same lowest Qwen IDs absent from both prior 8k graphs. Arabic letter/mark-only UTF-8 surface, "
                   "at least two Arabic letters and up to one leading ASCII space. Independently replace each graph's "
                   "highest nonshared multi-byte ASCII source IDs. Direct exact Qwen BF16 rows on both paths, no fit.",
            "gate":"For each graph separately vs its own frozen 8192-Han baseline, both Arabic domains paired "
                   "BPB upper below zero. Both Chinese and both English uppers at most +0.02 BPB. "
                   "Same byte text plus unscored original role boundary. Frozen match and holdout independent of new token hits."}
    REPORT.mkdir(exist_ok=True)
    seal(LOCK,plan)
    return read(LOCK)


def export(plan):
    WORK.mkdir(exist_ok=True)
    teacher = plan["existing"]["teacher"]
    source = load_file(Path(teacher["path"])/"model.safetensors")[base.EMBED]
    proposed = plan["mapping"]["rows"]
    destination = torch.tensor([row["qwen_id"] for row in proposed])
    products = {}
    for old_name,new_name,slot in (("cross8","cross_ar","physical_id"),("native8","native_ar","native_physical_id")):
        asset = plan["existing"][old_name]
        old, new = Path(asset["path"]), WORK / new_name
        new.mkdir(exist_ok=True)
        written = torch.tensor([r[slot] for r in proposed])
        if old_name=="cross8":
            meta = read(old / "row_exchange.json")
            original = meta["replacement_rows"]
            if set(written.tolist()) & {r["physical_id"] for r in original}:
                raise ValueError("Arabic stage would replace an existing Han slot")
            graph = Tokenizer.from_file(str(old/"promoted_graph.json"))
            n = graph.add_tokens([AddedToken(r["text"],single_word=False,normalized=False,lstrip=False,rstrip=False,
                                            special=False) for r in proposed])
            if n!=COUNT or any(graph.token_to_id(r["text"])!=r["promoted_graph_id"] for r in original+proposed):
                raise ValueError("Arabic stage cannot preserve all virtual coordinates")
            seal(new/"row_exchange.json",meta|{"replacement_rows":original+proposed,
                                               "nested_parent_plan_sha256":meta["plan_sha256"],"plan_sha256":sha(LOCK)})
            shutil.copyfile(old/"original_graph.json",new/"original_graph.json")
            graph.save(str(new/"promoted_graph.json"))
            graphs = ("row_exchange.json","original_graph.json","promoted_graph.json")
        else:
            ids = read(old/"visibility.json")["student_to_graph_ids"]
            for row in proposed:
                loc = row[slot]
                if ids[loc]!=row["native_replaced_graph_id"]:
                    raise ValueError("Original Qwen ASCII fee has drifted")
                ids[loc] = row["qwen_id"]
            if len(set(ids))!=ROWS:
                raise ValueError("New original Qwen vocabulary needs physical unique rows")
            seal(new/"visibility.json",{"student_to_graph_ids":ids})
            shutil.copyfile(old/"merge_graph.json",new/"merge_graph.json")
            graphs = ("visibility.json","merge_graph.json")
        for name in ("config.json","generation_config.json"):
            shutil.copyfile(old/name,new/name)
        weights = load_file(old/"model.safetensors")
        expected = weights[base.EMBED].clone()
        expected[written] = source[destination]
        model = new/"model.safetensors"
        if not model.exists():
            save_file(weights|{base.EMBED:expected},model,metadata={"format":"pt"})
        actual = load_file(model)
        keep = torch.ones(ROWS,dtype=torch.bool)
        keep[written] = False
        if (sum(w.numel() for w in actual.values())!=PARAMETERS or "lm_head.weight" in actual
                or not torch.equal(actual[base.EMBED][written].view(torch.int16),source[destination].view(torch.int16))
                or not torch.equal(actual[base.EMBED][keep].view(torch.int16),weights[base.EMBED][keep].view(torch.int16))
                or any(not torch.equal(v.view(torch.int16),weights[n].view(torch.int16)) for n,v in actual.items() if n!=base.EMBED)):
            raise ValueError("Unintended persistent weight or budget change")
        products[new_name] = {"path":str(new),"model_sha256":sha(model),"parameters":PARAMETERS,"boundary_id":asset["boundary_id"],
                              "changed_physical_rows":COUNT,"bitwise_unchanged_rows":ROWS-COUNT,
                              "bitwise_unchanged_body_tensors":len(actual)-1,"graphs_sha256":{n:sha(new/n) for n in graphs}}
        print("physical Arabic exchange",new_name,products[new_name]["model_sha256"][:16],flush=True)
    seal(REPORT/"artifacts.json",{"protocol_sha256":sha(LOCK),"models":products})
    return products


def tokenize(plan, models):
    _,_,qv,_,_,_ = base.vocabularies()
    qbytes = {i:base.payload(w) for w,i in qv.items()}
    teacher = Tokenizer.from_file(str(base.SOURCE/"tokenizer.json"))
    graphs = {"teacher":(lambda text:teacher.encode(text,add_special_tokens=False).ids,qbytes,set())}
    for name, asset in models.items():
        if name=="teacher":
            continue
        path = Path(asset["path"])
        if name.startswith("cross"):
            cross = han.HanExchangeBPE(path)
            graphs[name] = (cross.encode,cross.physical_bytes,{r["physical_id"] for r in plan["mapping"]["rows"]} if name=="cross_ar" else set())
        else:
            original,_ = load_visible_qwen(path)
            graphs[name] = (lambda t, tok=original:tok.encode(t,add_special_tokens=False).ids,
                            {i:qbytes[j] for i,j in enumerate(original.student_to_graph_ids) if j in qbytes},
                            {r["native_physical_id"] for r in plan["mapping"]["rows"]} if name=="native_ar" else set())
    inputs, stats = {},{}
    for domain,rows in plan["docs"].items():
        inputs[domain],stats[domain] = [],{}
        for row in rows:
            text = row["text"]
            char_ends = set(np.cumsum([len(c.encode("utf-8")) for c in text]).tolist())
            record = {"id":row["id"],"bytes":row["bytes"]}
            for name, (encode, byte_values, promoted) in graphs.items():
                token_ids, offsets = base.segment(text,encode,byte_values)
                record[name] = token_ids
                stats[domain].setdefault(name,[]).append({"id":row["id"],"tokens":len(token_ids),
                    "internal_edges":len(offsets)-1,"inside_codepoint":sum(k not in char_ends for k in offsets[:-1]),
                    "new_arabic_token_hits":sum(i in promoted for i in token_ids)})
            inputs[domain].append(record)
    seal(REPORT/"segmentation.json",{"protocol_sha256":sha(LOCK),"per_document":stats})
    return inputs


def summarize(plan, scores):
    rng = np.random.default_rng(20261219)
    panels = {}
    for domain,docs in plan["docs"].items():
        expected = [(r["id"],r["bytes"]) for r in docs]
        if any([(r["id"],r["bytes"]) for r in rows[domain]]!=expected for rows in scores.values()):
            raise ValueError("Same-document original byte pairing failed")
        bytes_ = np.array([r["bytes"] for r in docs])
        nll = {k:np.array([r["nll"] for r in v[domain]]) for k,v in scores.items()}
        draw = rng.integers(len(docs),size=(10000,len(docs)))
        def delta(a,b):
            d = nll[a]-nll[b]
            return {"delta_bpb":float(d.sum()/(log(2)*bytes_.sum())),
                    "ci95":np.quantile(d[draw].sum(1)/(log(2)*bytes_[draw].sum(1)),[.025,.975]).tolist()}
        panels[domain] = {"bpb":{tag:float(v.sum()/(log(2)*bytes_.sum())) for tag,v in nll.items()},
                          "new_vs_own_8k":{tag:delta(tag+"_ar",tag+"8") for tag in ("cross","native")},
                          "new_vs_teacher":{tag:delta(tag+"_ar","teacher") for tag in ("cross","native")},
                          "paired_new_cross_minus_native":delta("cross_ar","native_ar")}
    gate = {tag:all(m["new_vs_own_8k"][tag]["ci95"][1] < 0 if domain.endswith("_ar")
                   else m["new_vs_own_8k"][tag]["ci95"][1] <= .02 for domain,m in panels.items())
            for tag in ("cross","native")}
    seal(REPORT/"summary.json",{"protocol_sha256":sha(LOCK),"artifact_sha256":sha(REPORT/"artifacts.json"),
        "per_document_sha256":sha(REPORT/"per_document.json"),"segmentation_sha256":sha(REPORT/"segmentation.json"),
        "zero_calibration_joint_gate":gate,"panels":panels})
    print("Arabic real-document decision",gate,sha(REPORT/"summary.json"),flush=True)


def run(plan, device):
    new = export(plan)
    models = plan["existing"] | new
    inputs = tokenize(plan,models)
    result = {}
    for name, asset in models.items():
        loaded = load_checkpoint(Path(asset["path"]),device)
        if loaded.dtype != torch.bfloat16 or sum(p.numel() for p in loaded.parameters()) != asset["parameters"]:
            raise ValueError("Native BF16 physical shape differs from manifest")
        result[name] = base.evaluate(loaded,inputs,asset["boundary_id"],name,device)
        print("Arabic exact native role",name,sum(len(v) for v in result[name].values()),flush=True)
        del loaded
    seal(REPORT/"per_document.json",{"protocol_sha256":sha(LOCK),"rows":result})
    summarize(plan,result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = freeze()
    if args.stage=="run":
        with Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(GPU)
            run(plan,f"cuda:{GPU}")
