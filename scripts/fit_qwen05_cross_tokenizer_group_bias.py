"""Fit compact output intercepts for a fixed tied Qwen/Smol student."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import log
from pathlib import Path
import unicodedata

import numpy as np
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from scripts import audit_qwen05_cross_tokenizer_readout as prior
from scripts import eval_qwen05_smollm2_tokenizer_mapping as base
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ROOT = base.ROOT / "low_data_group_bias"
WORK = base.WORK / "low_data_group_bias"
LOCK = ROOT / "protocol.json"
READ, SEAL = base.read, base.seal
CAL = {"pg19": Path("data/pg19/wiki_pg19_validation.jsonl"),
       "c4": Path("data/compression_cross_domain/wiki_c4_validation.jsonl"),
       "zh": Path("data/opus100_body_exchange_train/en-zh.json")}
HOLD = {"pg19": base.CORPORA["pg19"], "c4": Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl"),
        "zh": Path("data/wmt24pp_vocab_eval/zh_CN.jsonl")}
SEED, MAX_BIAS, RIDGE = 20261219, 1.0, .01


def han(ch):
    v = ord(ch)
    return (0x3400 <= v <= 0x4DBF or 0x4E00 <= v <= 0x9FFF or 0xF900 <= v <= 0xFAFF
            or 0x20000 <= v <= 0x323AF)


def clip(text, maximum):
    return text.encode("utf-8")[:maximum].decode("utf-8", errors="ignore")


def records(path, training, domain):
    if training and domain == "zh":
        manifest = READ(path.parent / "manifest.json")
        if manifest["split"] != "train":
            raise ValueError("Chinese fit corpus must be the original author training split")
        verify(path, manifest["sources"]["en-zh"]["sha256"])
        rows = READ(path)["rows"]
        return [{"id": f"opus100-en-zh-author-train-{rows[i]['row_idx']}",
                 "text": "\n".join(r["row"]["translation"]["zh"] for r in rows[i:i+8]),
                 "author_row_ids": [r["row_idx"] for r in rows[i:i+8]]}
                for i in range(0, len(rows), 8)]
    with path.open() as file:
        return [json.loads(record) for record in file]


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    artifact = READ(base.ROOT/"artifacts.json")["models"]["smol_mean"]
    old = [q for source in (base.LOCK, prior.LOCK) for rows in READ(source)["docs"].values() for q in rows]
    old_ids = {q["id"] for q in old}
    raw = lambda text: prior.normalize(clip(text, 128))
    old_keys = {raw(q["text"]) for q in old}
    seen = set(old_keys)
    _, _, _, _, qc, sc = base.vocabularies()
    controls = qc.keys() | sc.keys()
    fit, hold, exclusions = {}, {}, {}
    for name, files, scope, take, max_bytes in (("fit", CAL, fit, 4, 384), ("holdout", HOLD, hold, 24, 1536)):
        for domain, path in files.items():
            rows = records(path, name == "fit", domain)
            scope[domain], why = [], Counter()
            for row in sorted(rows, key=lambda q: sha256(f"qwen-smol-group-bias-v1/{name}/{domain}/{q['id']}".encode()).digest()):
                doc = clip(row["text"], max_bytes)
                key = raw(doc)
                if row["id"] in old_ids or key in seen:
                    why["seen_id_or_normalized_text_prefix"] += 1
                    continue
                if (len(doc.encode("utf-8")) < 128 or unicodedata.normalize("NFC", doc) != doc
                        or any(s in doc for s in controls) or (domain == "zh" and sum(han(c) for c in doc) < 20)):
                    why["short_nfc_literal_control_or_nonhan"] += 1
                    continue
                if len(scope[domain]) < take:
                    scope[domain].append({"id": row["id"], "text": doc, "bytes": len(doc.encode("utf-8")),
                                          "author_row_ids": row.get("author_row_ids")})
                    seen.add(key)
            if len(scope[domain]) != take:
                raise ValueError(f"Too few frozen documents for {name}/{domain}: {len(scope[domain])}")
            exclusions[f"{name}:{domain}"] = dict(why)
    meta = READ(prior.ROOT / "readout_metadata.json")
    arity_path = Path(meta["metadata_path"])
    verify(arity_path, meta["arity_sha256"])
    items = (Path(__file__), Path(prior.__file__), Path(base.__file__), base.LOCK, prior.LOCK,
             base.ROOT/"artifacts.json", prior.ROOT/"readout_metadata.json", arity_path,
             base.TARGET/"tokenizer.json", Path("data/opus100_body_exchange_train/manifest.json"),
             Path("data/olmo3_reserved_c4_hosts/manifest.json"), Path("data/wmt24pp_vocab_eval/manifest.json"),
             *CAL.values(), *HOLD.values())
    p = {"sources": {str(f): sha(f) for f in items}, "anchor": artifact, "fit": fit, "holdout": hold,
         "exclusions": exclusions, "seed": SEED, "ridge": RIDGE, "maximum_abs_bias": MAX_BIAS,
         "groups": "The product of source arity (1=exact, 2 through 5=split) and target static byte class: added control, "
                   "ASCII alphanumeric, ASCII punctuation/layout, complete UTF-8 with Han ideograph, other complete "
                   "UTF-8 non-ASCII, partial-leading UTF-8, or other invalid continuation fragment. "
                   "Length-only separately bins by actual arity 1 through 5. No sample outputs define groups.",
         "fit_objective": "Full-vocab BF16 logits and FP32 group logsumexp. Average next-token NLL equally across three "
                          "domains, then add .01 times the mean squared coefficients. L-BFGS-B with +/-1 bounds. "
                          "Set ASCII alphanumeric exact intercept to zero for grouped case and exact length to zero "
                          "for length-only. Inference rounds intercepts once to BF16. No teacher calls or gradients "
                          "through neural parameters.",
         "test": "Frozen native uncalibrated mean and length-only references on identical untouched UTF-8 documents. "
                 "Primary all groups beats frozen uncalibrated mean in every domain by paired 95% upper BPB delta <0. "
                 "Use one fixed end-of-text input context, now never selected from data. No runtime language identification."}
    ROOT.mkdir(parents=True, exist_ok=True)
    SEAL(LOCK,p)
    print("group-intercept fit/held lock",sha(LOCK),{k:len(v)for k,v in fit.items()},{k:len(v)for k,v in hold.items()},flush=True)
    return READ(LOCK)


def byte_class(raw):
    if all(c < 128 for c in raw):
        if any(48 <= c <= 57 or 65 <= c <= 90 or 97 <= c <= 122 for c in raw):
            return "ascii_alphanumeric"
        return "ascii_layout_punctuation"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "partial_utf8_leading" if 0xC2 <= raw[0] <= 0xF4 else "partial_utf8_other"
    return "han" if any(han(c) for c in text) else "other_unicode"


def grouping(p):
    token = READ(base.TARGET/"tokenizer.json")
    vocab = token["model"]["vocab"]
    special = {x["content"] for x in token["added_tokens"]}
    arity = np.frombuffer(Path(READ(prior.ROOT/"readout_metadata.json")["metadata_path"]).read_bytes(), dtype=np.uint8).copy()
    joined = [None]*len(vocab)
    target_byte_table = {}
    for surface,i in vocab.items():
        if surface in special:
            kind = "added"
        else:
            binary = base.payload(surface)
            kind = byte_class(binary)
            target_byte_table[i] = binary
        joined[i] = (kind, int(arity[i]))
    labels = sorted(set(joined))
    groups = np.array([labels.index(k) for k in joined], dtype=np.uint8)
    groups_length = arity-1
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK/"static_group_ids.u8"
    if path.exists() and path.read_bytes()!=groups.tobytes():
        raise ValueError("Static lookup table changed")
    if not path.exists():
        path.write_bytes(groups.tobytes())
    SEAL(ROOT/"groups.json",{"protocol_sha256":sha(LOCK), "labels":[list(r)for r in labels],
         "static_group_lookup_sha256":sha(path),"static_group_lookup_path":str(path),
         "static_group_metadata_bytes":path.stat().st_size, "group_sizes":np.bincount(groups).tolist(),
         "length_group_sizes":np.bincount(groups_length).tolist()})
    return labels, groups, groups_length, target_byte_table


def document_stats(model, ids, grouped, widths, device):
    tok = torch.tensor([[0,*ids[:-1]]],device=device)
    gold = torch.tensor(ids,device=device)
    hidden = model.model(tok,use_cache=False).last_hidden_state[0]
    res = {k: [] for k in ("target_raw","all_group_Z","length_only_Z")}
    for x,y in zip(hidden.split(128),gold.split(128),strict=True):
        logits = model.lm_head(x).float()
        selected = logits.gather(-1,y[:,None]).flatten()
        ga = torch.stack([logits[:,v].logsumexp(-1) for v in grouped],dim=-1)
        gl = torch.stack([ga[:,v].logsumexp(-1)for v in widths],dim=-1)
        direct = F.cross_entropy(logits,y,reduction="none")
        if float((direct - (ga.logsumexp(-1) - selected)).abs().max()) > 6e-6:
            raise ValueError("Grouped statistics do not cover the full real-vocabulary log partition")
        for k,v in (("target_raw",selected),("all_group_Z",ga),("length_only_Z",gl)):
            res[k].append(v.double().cpu().numpy())
    return {k:np.concatenate(v,axis=0)for k,v in res.items()}


def setup_cases(cases, tok, byte_ids, groups, lengths):
    result = {}
    for domain, records in cases.items():
        result[domain] = []
        for row in records:
            tokens,_ = base.segment(row["text"],lambda s:tok.encode(s,add_special_tokens=False).ids,byte_ids)
            result[domain].append(row | {"token_ids":tokens,"all_group_label":groups[tokens].astype(int),
                                          "length_only_label":lengths[tokens].astype(int)})
    return result


def collect(model, queued, blocks, widths, device, stage):
    out = {}
    for domain,rows in queued.items():
        out[domain] = [row | document_stats(model,row["token_ids"],blocks,widths,device)for row in rows]
        print(stage,domain,len(rows),sum(len(r["token_ids"])for r in rows),flush=True)
    return out


def nll(doc, name, bias):
    return logsumexp(doc[f"{name}_Z"]+bias,axis=1)-doc["target_raw"]-bias[doc[f"{name}_label"]]


def fit_bias(cal, domain_groups, names, fixed):
    z = np.concatenate([r[f"{names}_Z"]for rows in cal.values()for r in rows])
    t = np.concatenate([r[f"{names}_label"]for rows in cal.values()for r in rows])
    real = np.concatenate([r["target_raw"]for rows in cal.values()for r in rows])
    weights = np.concatenate([np.full(sum(len(r["target_raw"])for r in rows),
        1/(len(cal)*sum(len(r["target_raw"])for r in rows)))for rows in cal.values()])
    free = np.array([i for i in range(domain_groups)if i!=fixed])
    def evaluate(b0):
        b = np.zeros(domain_groups)
        b[free]=b0
        x = z+b
        log_z = logsumexp(x,axis=1)
        reg = RIDGE*np.mean(b0**2)
        prob = np.exp(x-log_z[:,None])
        grad = (prob*weights[:,None]).sum(0)-np.bincount(t,weights=weights,minlength=domain_groups)
        return float(weights@(log_z-real-b[t])+reg), grad[free]+(2*RIDGE/len(free))*b0
    optimum = minimize(evaluate,np.zeros(len(free)),method="L-BFGS-B",jac=True,
        bounds=[(-MAX_BIAS,MAX_BIAS)]*len(free),options={"ftol":1e-13,"gtol":1e-9,"maxiter":500})
    if not optimum.success:
        raise ValueError(f"Convex bias fit failed for {names}: {optimum.message}")
    b = np.zeros(domain_groups)
    b[free]=optimum.x
    physical=torch.tensor(b,dtype=torch.bfloat16)
    return physical, {"iterations": int(optimum.nit), "float_regularized_objective": float(optimum.fun),
        "initial_regularized_objective": evaluate(np.zeros(len(free)))[0], "float_unrounded_offsets":b.tolist(),
        "stored_trainable_scalars":len(free),"nonzero_stored_scalars":int(torch.count_nonzero(physical)),
        "fixed_gauge_group":int(fixed), "optimization_message":str(optimum.message)}


def write_score(held, biases, groups, counting):
    q = {}
    rng=np.random.default_rng(SEED)
    for domain, rows in held.items():
        q[domain]=[]
        for r in rows:
            vals={name:float(nll(r,stat,bias).sum()) for name,stat,bias in (
                ("uncalibrated","all_group",np.zeros(groups)),("length_only","length_only",biases["length_only"]),
                ("all_group","all_group",biases["all_group"]))}
            q[domain].append({"id":r["id"],"bytes":r["bytes"],"tokens":len(r["token_ids"]),"nll":vals})
    SEAL(ROOT/"per_document.json",{"protocol_sha256":sha(LOCK),"domains":q})
    metrics={}
    for d,rows in q.items():
        size=np.array([r["bytes"]for r in rows])
        ix=rng.integers(0,len(rows),(10000,len(rows)))
        vec={name:np.array([r["nll"][name]for r in rows])for name in rows[0]["nll"]}
        delta=lambda a,b: {"point":float((a-b).sum()/(log(2)*size.sum())),
            "ci95":np.quantile((a-b)[ix].sum(1)/(log(2)*size[ix].sum(1)),[.025,.975]).tolist()}
        metrics[d]={"bpb":{name:float(v.sum()/(log(2)*size.sum()))for name,v in vec.items()},
            "all_group_minus_uncalibrated":delta(vec["all_group"],vec["uncalibrated"]),
            "length_only_minus_uncalibrated":delta(vec["length_only"],vec["uncalibrated"]),
            "all_group_minus_length_only":delta(vec["all_group"],vec["length_only"])}
    SEAL(ROOT/"summary.json",{"protocol_sha256":sha(LOCK),"fit_sha256":sha(ROOT/"fit.json"),
        "raw_sha256":sha(ROOT/"per_document.json"),"counts":counting,"metrics":metrics,
        "passed":all(v["all_group_minus_uncalibrated"]["ci95"][1]<0 for v in metrics.values())})
    print("readout group intercept result",sha(ROOT/"summary.json"),flush=True)


@torch.inference_mode()
def run(index):
    p=freeze()
    labels,g,lengths,byte_ids=grouping(p)
    anchor=Path(p["anchor"]["path"])
    tok=Tokenizer.from_file(str(anchor/"tokenizer.json"))
    queued={k:setup_cases(p[k],tok,byte_ids,g,lengths)for k in ("fit","holdout")}
    device=f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        verify(anchor/"model.safetensors",p["anchor"]["model_sha256"])
        model=load_checkpoint(anchor,device)
        w=model.get_input_embeddings().weight
        if w is not model.get_output_embeddings().weight or w.dtype!=torch.bfloat16 or sum(x.numel()for x in model.parameters())!=p["anchor"]["parameters"]:
            raise ValueError("Existing physical tied BF16 mean model differs")
        blocks=[torch.tensor(np.flatnonzero(g==j),device=device)for j in range(len(labels))]
        widths=[torch.tensor([j for j,label in enumerate(labels)if label[1]==k],device=device)for k in range(1,6)]
        cal=collect(model,queued["fit"],blocks,widths,device,"fit")
        packed={}
        for name in ("all_group","length_only"):
            for d,rows in cal.items():
                for k in (f"{name}_Z",f"{name}_label","target_raw"):
                    packed[f"{d}/{k}"]=np.concatenate([q[k]for q in rows])
        np.savez_compressed(WORK/"fit_grouped_stats.npz",**packed)
        intercepts,fit_info={},{}
        for name,num,fix in (("all_group",len(labels),labels.index(("ascii_alphanumeric",1))),("length_only",5,0)):
            intercepts[name],fit_info[name]=fit_bias(cal,num,name,fix)
        path=WORK/"offsets.safetensors"
        if not path.exists():
            save_file(intercepts,path)
        actual=load_file(path)
        if any(not torch.equal(actual[r].view(torch.int16),intercepts[r].view(torch.int16))for r in intercepts):
            raise ValueError("Serialized BF16 offsets differ from frozen fit")
        desc={k:v.float().numpy()for k,v in actual.items()}
        for k,value in desc.items():
            fit_info[k]["stored_offsets"]=value.tolist()
            fit_info[k]["deployed_bias_bytes"]=2*len(value)
            fit_info[k]["fit_nll_nat_per_token_by_domain"]={d:float(sum(nll(r,k,value).sum()for r in rows)/
                sum(len(r["token_ids"])for r in rows))for d,rows in cal.items()}
        counting={k:{"documents":sum(len(v)for v in queued[k].values()),"bytes":sum(r["bytes"]for v in queued[k].values()for r in v),
                    "native_body_forward_calls":sum(len(v)for v in queued[k].values()),
                    "target_tokens":sum(len(r["token_ids"])for v in queued[k].values()for r in v),
                    "tokens_by_domain":{d:sum(len(r["token_ids"])for r in v)for d,v in queued[k].items()}}
                  for k in queued}
        SEAL(ROOT/"fit.json",{"protocol_sha256":sha(LOCK),"quantized_offsets_path":str(path),"quantized_offsets_sha256":sha(path),
            "fit_group_statistics_path":str(WORK/"fit_grouped_stats.npz"),"fit_group_statistics_sha256":sha(WORK/"fit_grouped_stats.npz"),
            "fit_info":fit_info,"count":counting["fit"],"neural_backward_calls":0,"teacher_forward_calls":0})
        held=collect(model,queued["holdout"],blocks,widths,device,"holdout")
        write_score(held,desc,len(labels),counting)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--gpu",type=int,default=5)
    args=parser.parse_args()
    torch.set_num_threads(4)
    freeze()if args.stage=="freeze"else run(args.gpu)
