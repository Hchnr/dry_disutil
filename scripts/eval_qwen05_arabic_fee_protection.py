"""Choose ASCII payment rows from tokenizer-only calibration at the fixed Arabic budget."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import log
from pathlib import Path
import shutil
import unicodedata as ud

import numpy as np
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch

from drydistill.bpe_visibility import VisibleBPE
from scripts import eval_qwen05_arabic_capacity_exchange as prior
from scripts import eval_qwen05_han_bpe_row_exchange as han
from scripts import eval_qwen05_smollm2_tokenizer_mapping as base
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify
from scripts.verify_qwen05_smollm2_mapping_reload import load_visible_qwen


REPORT, WORK = prior.REPORT / "native_fee_protection", prior.WORK / "native_fee_protection"
LOCK = REPORT / "protocol.json"
PROTECT, WINDOWS, WINDOW_POSITIONS = 271, 8, 256
CALIBRATION = Path("data/eval/wiki_train.jsonl")
DATA = {"wiki_en": Path("data/wiki40b_body_exchange_test/en.jsonl"),
        "c4_en": Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"),
        "wiki_ar": Path("data/wiki40b_body_exchange_test/ar.jsonl"),
        "opus_ar": Path("data/opus100_envelope_validation/ar.jsonl"),
        "wiki_zh": Path("data/wiki40b_body_exchange_test/zh.jsonl"),
        "opus_zh": Path("data/opus100_envelope_validation/zh.jsonl")}
read, seal = (base.read,base.seal)


def contents(path):
    return (json.loads(line) for line in path.read_text().splitlines())


def hash_order(path, salt):
    return sorted(contents(path),key=lambda r:sha256((salt+r["id"]).encode()).digest())


def key(text):
    return han.audit.normalize(text.encode("utf-8")[:128].decode("utf-8",errors="ignore"))


def clip(text):
    return text.encode("utf-8")[:base.BYTE_CAP].decode("utf-8",errors="ignore")


def qwen_encode(tok, text):
    return tok.encode(text,add_special_tokens=False).ids


def vocab_bytes():
    _,_,qwen,smol,qa,sa = base.vocabularies()
    return ({i:base.payload(t) for t,i in qwen.items()},
            {base.payload(t) for t in smol if t not in sa},qa.keys()|sa.keys())


def corpus(existing, native, source_bytes, controls):
    earlier = [r for p,fields in existing for f in fields for rows in read(p)[f].values() for r in rows]
    used_ids, used_prefixes = {r["id"] for r in earlier}, {key(r["text"]) for r in earlier}
    visible_bytes = {slot:source_bytes[i] for slot,i in enumerate(native.student_to_graph_ids) if i in source_bytes}
    selected = []
    for row in hash_order(CALIBRATION,"qwen05-native-fee-fit-v1/"):
        text = clip(row["text"])
        if row["id"] in used_ids or key(text) in used_prefixes or ud.normalize("NFC",text)!=text or any(t in text for t in controls):
            continue
        if len(text.encode("utf-8"))<128:
            continue
        ids, ends = base.segment(text,lambda t:qwen_encode(native,t),visible_bytes)
        if len(ids)<WINDOW_POSITIONS:
            continue
        for end in reversed(ends[:WINDOW_POSITIONS]):
            text = text.encode("utf-8")[:end].decode("utf-8",errors="ignore")
            # The encoding of a truncated word may differ from the full-text prefix.
            if len(qwen_encode(native,text))<=WINDOW_POSITIONS:
                break
        ids, _ = base.segment(text,lambda t:qwen_encode(native,t),visible_bytes)
        selected.append({"id":row["id"],"text":text,"bytes":len(text.encode("utf-8")),
                         "actual_native_graph_token_ids":[native.student_to_graph_ids[i] for i in ids]})
        used_ids.add(row["id"])
        used_prefixes.add(key(text))
        if len(selected)==WINDOWS:
            break
    if len(selected)!=WINDOWS or sum(len(r["actual_native_graph_token_ids"]) for r in selected)>WINDOWS*WINDOW_POSITIONS:
        raise ValueError("The tokenizer-only English calibration exceeds its fixed budget")
    docs, excluded = {},{}
    for domain,path in DATA.items():
        records, reason = [],Counter()
        for row in hash_order(path,f"qwen05-native-fee-fresh-v1/{domain}/"):
            text = clip(row["text"])
            if row["id"] in used_ids or key(text) in used_prefixes:
                reason["already_used_id_or_normalized_prefix"]+=1
                continue
            if (len(text.encode("utf-8"))<128 or ud.normalize("NFC",text)!=text or any(t in text for t in controls)
                    or (domain.endswith("_ar") and sum(prior.depth.arabic(c) and ud.category(c)[0]=="L" for c in text)<20)
                    or (domain.endswith("_zh") and sum(han.calibration.han(c) for c in text)<20)):
                reason["short_non_nfc_control_or_wrong_script"]+=1
                continue
            if len(records)<24:
                records.append({"id":row["id"],"text":text,"bytes":len(text.encode("utf-8"))})
                used_ids.add(row["id"])
                used_prefixes.add(key(text))
        if len(records)!=24:
            raise ValueError(f"The frozen fresh domain {domain} has only {len(records)} eligible articles")
        docs[domain],excluded[domain] = records,dict(reason)
    return selected,docs,excluded


def fee_design(graph, native, source_bytes, smol_bytes, calibration, earlier):
    native_ids = native.student_to_graph_ids
    eligible = {i for i in native_ids if i in source_bytes and source_bytes[i].isascii()
                and len(source_bytes[i])>1 and source_bytes[i] not in smol_bytes}
    if len(eligible)!=PROTECT+prior.COUNT:
        raise ValueError("The fee inventory no longer matches its original 1295 candidates")
    removed = VisibleBPE(graph,[i for i in native_ids if i not in eligible])
    counts = Counter(i for r in calibration for i in r["actual_native_graph_token_ids"])
    payloads = [row["text"].encode("utf-8") for row in calibration]
    scores = []
    for idx in sorted(eligible):
        pieces = tuple(removed.student_to_graph_ids[i] for i in removed._expansions[idx])
        original = source_bytes[idx]
        if b"".join(source_bytes[i] for i in pieces)!=original or len(pieces)<2:
            raise ValueError("One eligible original row lost a byte-exact legal derivation")
        scores.append({"graph_id":idx,"real_visible_hits":counts[idx],"all_hidden_shortest_tokens":len(pieces),
                       "calibration_split_risk":counts[idx]*(len(pieces)-1),
                       "raw_nonoverlapping_occurrences":sum(window.count(original) for window in payloads)})
    ranking = sorted(scores,key=lambda v:(-v["calibration_split_risk"],-v["raw_nonoverlapping_occurrences"],v["graph_id"]))
    protect = {p["graph_id"] for p in ranking[:PROTECT]}
    new_pay = eligible-protect
    old_pay = {r["native_replaced_graph_id"] for r in earlier}
    if not old_pay<=eligible or len(old_pay)!=len(new_pay):
        raise ValueError("The blind and calibrated plans need the same original fee budget")
    relocate = dict(zip(sorted(old_pay-new_pay),sorted(new_pay-old_pay),strict=True))
    slots = {i:slot for slot,i in enumerate(native_ids)}
    exchange = [r|{"native_replaced_graph_id":relocate.get(r["native_replaced_graph_id"],r["native_replaced_graph_id"]),
                   "native_physical_id":slots[relocate.get(r["native_replaced_graph_id"],r["native_replaced_graph_id"])]}
                for r in earlier]
    offers = {r["native_replaced_graph_id"] for r in exchange}
    if offers!=new_pay or [r["qwen_id"] for r in exchange]!=[r["qwen_id"] for r in earlier]:
        raise ValueError("New fee changes must retain the identical prior Arabic graph IDs")
    return {"protected":sorted(protect),"risk_rank":ranking,"exchange":exchange,
            "changed_fee_rows":len(relocate),"blind_actual_fee_hits":sum(counts[i] for i in old_pay),
            "protected_actual_fee_hits":sum(counts[i] for i in new_pay),
            "blind_split_risk":sum(r["calibration_split_risk"] for r in scores if r["graph_id"] in old_pay),
            "protected_split_risk":sum(r["calibration_split_risk"] for r in scores if r["graph_id"] in new_pay)}


def freeze():
    previous = read(prior.LOCK)
    assets = read(prior.REPORT/"artifacts.json")["models"]
    baseline = previous["existing"]
    path = Path(baseline["native8"]["path"])
    native, _ = load_visible_qwen(path)
    graph = read(path/"merge_graph.json")
    graph["post_processor"] = None
    graph["model"]["vocab"] |= {r["content"]:r["id"] for r in graph["added_tokens"]}
    sources = ((base.LOCK,("docs",)),(han.audit.LOCK,("docs",)),(han.calibration.LOCK,("fit","holdout")),
               (han.LOCK,("docs",)),(prior.depth.LOCK,("docs",)),(prior.LOCK,("docs",)))
    raw_bytes, smol_bytes, controls = vocab_bytes()
    calibration,docs,rejections = corpus(sources,native,raw_bytes,controls)
    design = fee_design(graph,native,raw_bytes,smol_bytes,calibration,previous["mapping"]["rows"])
    models = {"native8":baseline["native8"],"native_blind":assets["native_ar"],
              "cross_ar":assets["cross_ar"],"teacher":baseline["teacher"]}
    for asset in models.values():
        verify(Path(asset["path"])/"model.safetensors",asset["model_sha256"])
        for filename,digest in asset.get("graphs_sha256",asset.get("persisted_tokenizer_sha256",{})).items():
            verify(Path(asset["path"])/filename,digest)
    source_files = (Path(__file__),Path(prior.__file__),Path(VisibleBPE.__module__.replace(".","/")).with_suffix(".py"),
                    Path(load_visible_qwen.__code__.co_filename),CALIBRATION,*DATA.values(),*(f for f,_ in sources),
                    prior.REPORT/"artifacts.json",base.SOURCE/"tokenizer.json",base.TARGET/"tokenizer.json")
    source_files = [f if f.exists() else Path("src")/f for f in source_files]
    plan = {"source_sha256":{str(p):sha(p) for p in source_files},"models":models,"calibration":calibration,
            "calibration_positions":sum(len(r["actual_native_graph_token_ids"]) for r in calibration),"docs":docs,
            "excluded":rejections,"fee_plan":design,"parameters":prior.PARAMETERS,"storage_rows":prior.ROWS,
            "rule":"Protect 271 of 1295 exact eligible nonshared ASCII rows by tokenizer-only risk. Primary key is "
                   "actual native visible-token count times (all eligible fees hidden shortest legal expansion length minus one). "
                   "Then favor observed nonoverlapping raw byte occurrences, then lowest source ID. Same 1024 exact Arabic "
                   "weights, physically preserve shared blind fee slots, and reassign only displaced same Arabic rows." ,
            "paired_gate":"Protected vs blind native. Both English BPB upper CI must be strictly below zero. The two Arabic "
                          "and two Chinese upper CIs must all be at most +0.02. Also report original gate vs native8: both "
                          "Arabic upper below zero, English and Chinese upper at most +0.02. Same-source six-domain packing and "
                          "unscored boundary are unchanged. No benchmark output or old ASCII hit list used for selection."}
    REPORT.mkdir(exist_ok=True)
    seal(LOCK,plan)
    return read(LOCK)


def export(plan):
    folder = WORK/"native_protected"
    folder.mkdir(parents=True,exist_ok=True)
    old = Path(plan["models"]["native8"]["path"])
    teacher = Path(plan["models"]["teacher"]["path"])
    original = read(old/"visibility.json")["student_to_graph_ids"]
    ids = original.copy()
    requested = plan["fee_plan"]["exchange"]
    for row in requested:
        slot = row["native_physical_id"]
        if ids[slot]!=row["native_replaced_graph_id"]:
            raise ValueError("New fee row does not exist at its original 8k coordinate")
        ids[slot] = row["qwen_id"]
    if len(set(ids))!=prior.ROWS or len(requested)!=prior.COUNT:
        raise ValueError("Protected artifact violates its actual fixed vocabulary dimensions")
    seal(folder/"visibility.json",{"student_to_graph_ids":ids})
    for name in ("merge_graph.json","config.json","generation_config.json"):
        shutil.copyfile(old/name,folder/name)
    weights = load_file(old/"model.safetensors")
    source = load_file(teacher/"model.safetensors")[base.EMBED]
    rows = torch.tensor([r["native_physical_id"] for r in requested])
    qwen_ids = torch.tensor([r["qwen_id"] for r in requested])
    expected = weights[base.EMBED].clone()
    expected[rows] = source[qwen_ids]
    target = folder/"model.safetensors"
    if not target.exists():
        save_file(weights|{base.EMBED:expected},target,metadata={"format":"pt"})
    persisted = load_file(target)
    if (sum(w.numel() for w in persisted.values())!=prior.PARAMETERS or "lm_head.weight" in persisted
            or not torch.equal(persisted[base.EMBED].view(torch.int16),expected.view(torch.int16))
            or any(not torch.equal(v.view(torch.int16),weights[n].view(torch.int16)) for n,v in persisted.items() if n!=base.EMBED)):
        raise ValueError("Written checkpoint does not retain exact physical Arabic rows and unchanged body")
    manifest = {"path":str(folder),"parameters":prior.PARAMETERS,"model_sha256":sha(target),
                "boundary_id":plan["models"]["native8"]["boundary_id"],"changed_vs_8k_rows":len(rows),
                "bitwise_preserved_vs_8k_rows":len(ids)-len(rows),"bitwise_preserved_body_tensors":len(weights)-1,
                "graph_sha256":{n:sha(folder/n) for n in ("visibility.json","merge_graph.json")},
                "exact_same_arabic_qwen_ids":True}
    seal(REPORT/"artifacts.json",{"protocol_sha256":sha(LOCK),"protected":manifest})
    return manifest


def make_inputs(plan, models):
    byte_values, _, _ = vocab_bytes()
    teacher = Tokenizer.from_file(str(base.SOURCE/"tokenizer.json"))
    graphs = {"teacher":(teacher,byte_values,set(),set())}
    old_ar = read(prior.LOCK)["mapping"]["rows"]
    novel_ar = plan["fee_plan"]["exchange"]
    for name, asset in models.items():
        if name=="teacher":
            continue
        path = Path(asset["path"])
        if name=="cross_ar":
            lifted = han.HanExchangeBPE(path)
            graphs[name] = (lifted,lifted.physical_bytes,{r["physical_id"] for r in old_ar},set())
            continue
        native,_ = load_visible_qwen(path)
        own = old_ar if name=="native_blind" else novel_ar if name=="native_protected" else []
        graphs[name] = (native,{i:byte_values[j] for i,j in enumerate(native.student_to_graph_ids) if j in byte_values},
                        {r["native_physical_id"] for r in own},set(native.student_to_graph_ids))
    old_fee = {r["native_replaced_graph_id"] for r in old_ar}
    new_fee = {r["native_replaced_graph_id"] for r in novel_ar}
    eight = graphs["native8"][0].student_to_graph_ids
    raw, stats = {},{}
    for domain,docs in plan["docs"].items():
        raw[domain],stats[domain] = [],[]
        for row in docs:
            text = row["text"]
            char_ends = set(np.cumsum([len(c.encode("utf-8")) for c in text]).tolist())
            inputs, report = {"id":row["id"],"bytes":row["bytes"]}, {"id":row["id"]}
            for name,(tok,bytes_,ar,_) in graphs.items():
                encode = tok.encode if name=="cross_ar" else lambda t:qwen_encode(tok,t)
                ids,edges = base.segment(text,encode,bytes_)
                inputs[name] = ids
                report[name] = {"tokens":len(ids),"inside_codepoint":sum(e not in char_ends for e in edges[:-1]),
                                "arabic_row_hits":sum(i in ar for i in ids)}
            base_ids = [eight[i] for i in inputs["native8"]]
            report |= {"blind_removed_fee_hits":sum(i in old_fee for i in base_ids),
                       "protected_removed_fee_hits":sum(i in new_fee for i in base_ids)}
            raw[domain].append(inputs)
            stats[domain].append(report)
    seal(REPORT/"segmentation.json",{"protocol_sha256":sha(LOCK),"rows":stats})
    return raw


def run(plan):
    models = plan["models"] | {"native_protected":export(plan)}
    prepared = make_inputs(plan,models)
    raw = {}
    for name, manifest in models.items():
        model = load_checkpoint(Path(manifest["path"]),f"cuda:{prior.GPU}")
        if model.dtype!=torch.bfloat16 or sum(p.numel() for p in model.parameters())!=manifest["parameters"]:
            raise ValueError("Native physical model differs from the frozen manifest")
        raw[name] = base.evaluate(model,prepared,manifest["boundary_id"],name,f"cuda:{prior.GPU}")
        print("fee protection scored",name,sum(len(rows) for rows in raw[name].values()),flush=True)
        del model
    seal(REPORT/"per_document.json",{"protocol_sha256":sha(LOCK),"rows":raw})
    rng = np.random.default_rng(20261219)
    summary = {}
    for d, docs in plan["docs"].items():
        w = np.array([r["bytes"] for r in docs])
        expected = [(r["id"],r["bytes"]) for r in docs]
        if any([(r["id"],r["bytes"]) for r in v[d]]!=expected for v in raw.values()):
            raise ValueError("Unpaired ID or original byte count")
        nll = {k:np.array([q["nll"] for q in v[d]]) for k,v in raw.items()}
        draws = rng.integers(len(docs),size=(10000,len(docs)))
        def compare(a,b):
            values = nll[a]-nll[b]
            return {"point":float(values.sum()/(log(2)*w.sum())),
                    "ci95":np.quantile(values[draws].sum(1)/(log(2)*w[draws].sum(1)),[.025,.975]).tolist()}
        summary[d] = {"bpb":{n:float(v.sum()/(log(2)*w.sum())) for n,v in nll.items()},
                      "protected_minus_blind":compare("native_protected","native_blind"),
                      "protected_minus_native8":compare("native_protected","native8"),
                      "protected_minus_cross":compare("native_protected","cross_ar"),
                      "blind_minus_native8":compare("native_blind","native8"),
                      "protected_minus_teacher":compare("native_protected","teacher")}
    benefit = {d:v["protected_minus_blind"]["ci95"][1]<0 if d.endswith("_en")
               else v["protected_minus_blind"]["ci95"][1]<=.02 for d,v in summary.items()}
    original = {d:v["protected_minus_native8"]["ci95"][1]<0 if d.endswith("_ar")
                else v["protected_minus_native8"]["ci95"][1]<=.02 for d,v in summary.items()}
    result = {"protocol_sha256":sha(LOCK),"artifact_sha256":sha(REPORT/"artifacts.json"),
              "per_document_sha256":sha(REPORT/"per_document.json"),"segmentation_sha256":sha(REPORT/"segmentation.json"),
              "protected_vs_blind_pass":all(benefit.values()),"per_domain_protected_vs_blind_pass":benefit,
              "protected_original_gate_pass":all(original.values()),"per_domain_protected_original_gate_pass":original,
              "metrics":summary}
    seal(REPORT/"summary.json",result)
    print("matched fee protection result",all(benefit.values()),all(original.values()),sha(REPORT/"summary.json"),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = freeze()
    print("fee protection frozen",sha(LOCK),protocol["calibration_positions"],protocol["fee_plan"]["changed_fee_rows"],flush=True)
    if args.stage=="run":
        with Path(f"/tmp/dry_disutil_20261218/cuda{prior.GPU}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            torch.cuda.set_device(prior.GPU)
            run(protocol)
