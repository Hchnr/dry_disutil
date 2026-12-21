"""Replay observed OLMo queries and keys with archived BF16 gain changes."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers.models.olmo3 import modeling_olmo3 as native

from compression_nll import load_checkpoint
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_reciprocal_donor_transitions as former
from scripts import audit_olmo_rope_radius_bound as radius
from scripts.ifeval_run import sha, verify, write_json

REPORT = Path("reports/delta_geometry/olmo31_rope_attention_replay")
LOCK, OUT = REPORT / "protocol.json", REPORT / "result.json"
PG = Path("data/pg19_long/wiki_pg19_validation.jsonl")
BINS = [(0, 8), (9, 63), (64, 127), (128, 255), (256, 511), (512, 1023), (1024, 2047), (2048, 3071)]
SEED = "olmo31-frozen-attention-replay-v1"
LONG_LENGTH = 3072


def read(path):
    return json.loads(path.read_text())


def stable(key):
    return hashlib.sha256(f"{SEED}/{key}".encode()).digest()


def id_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def evenly(start, end, count):
    return np.linspace(start, end, count, dtype=int).tolist()


def freeze():
    pairs, receipts = radius.specification()
    groups = {role: {
        "parent_config": str(folder / "config.json"), "parent_config_sha256": sha(folder / "config.json"),
        "parent_file": str(parent), "parent_weights_sha256": parent_hash,
        "child_file": str(child), "child_weights_sha256": child_hash,
    } for role, (folder, parent, child, parent_hash, child_hash) in pairs.items()}
    original = Path(groups["original_reciprocal"]["parent_file"]).parent
    tokenizer_file = original / "tokenizer.json"
    verify(tokenizer_file, read(radius.SOURCE / "protocol.json")["sources"][str(tokenizer_file)])
    lock = read(former.donor.LOCK)
    raw = read(former.DONOR_RAW)
    verify(former.donor.LOCK, raw["protocol_sha256"])
    verify(former.donor.donor.RECEIPT, raw["checkpoint_sha256"])
    verify(former.DONOR_RAW, read(former.DONOR_SCORES)["rows_sha256"])
    tok, prompt_sha, prompts = former.donor.original.prompt_batches(lock["settings"], lock["expected_ids"])
    if lock["prompt_sha256"] != prompt_sha:
        raise ValueError("Archived donor rollout has a different prompt digest")
    prompt_ids = {(r["task"], r["id"]): ids for r, ids, _, _ in prompts}
    indexed = {(r["task"], r["id"]): r["generated"] for r in raw["rows"]}
    if set(prompt_ids) != set(indexed):
        raise ValueError("Archived donor rollout differs from the formal prompt set")
    cases = []
    for task in ("gsm8k", "humaneval"):
        selected = sorted((i for k, i in indexed if k == task), key=stable)[:4]
        for key in selected:
            pre, gen = prompt_ids[task, key], indexed[task, key]
            ids = pre + gen[:480]
            if not gen:
                raise ValueError(f"Empty preselected donor rollout: {key}")
            queries = sorted(set(evenly(max(len(pre)-1, len(ids)-192), len(ids)-1, 12)))
            cases.append({"task":task, "id":key, "prompt_length":len(pre), "queries":queries,
                          "ids":ids, "ids_sha256":id_hash(ids)})
    rows = sorted((json.loads(s) for s in PG.read_text().splitlines()), key=lambda row: stable(row["id"]))
    for row in rows:
        ids = tok.encode(row["text"], add_special_tokens=False).ids[:LONG_LENGTH]
        if len(ids) == LONG_LENGTH:
            cases.append({"task":"pg19", "id":row["id"], "queries":evenly(2304, LONG_LENGTH-1, 24),
                          "ids":ids, "ids_sha256":id_hash(ids)})
        if sum(r["task"] == "pg19" for r in cases) == 2:
            break
    if len(cases) != 10:
        raise ValueError("Expected four mathematical, four code and two long document fixtures")
    sources = (Path(__file__), Path(native.__file__), Path("src/drydistill/olmo_rope.py"), Path(radius.__file__),
               tokenizer_file, former.donor.LOCK, former.DONOR_SCORES, former.DONOR_RAW, PG,
               radius.PORT / "reciprocal_transfer/parent_interaction.json")
    plan = {
        "source_sha256": {str(p): sha(p) for p in sources} | receipts, "model_groups":groups,
        "cases":cases, "distance_bins_inclusive":[list(x) for x in BINS],
        "selection":"Only ID hashes select short cases. Replay original parent archive IDs on each arm, "
                    "disregarding correctness and length in selection. PG19 uses the first two hash-ordered "
                    "texts with at least 3072 tokens, with no model generation.",
        "local":"Only switch the saved BF16 gain applied to the same native pre-gain projection, then run the "
                "same native RoPE at the same absolute positions. Use FP32 scaled dots and softmax on the "
                "observed native BF16 rotated tensors; fused SDPA internals are not observed.",
        "propagation":"Replay both actual parent and gain-patched model on the same IDs, across all layers. "
                      "Hooks use the saved gains as immutable constants without writing or adjusting an artifact.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and read(LOCK) != plan:
        raise ValueError("Frozen attention cohort or source changed")
    if not LOCK.exists():
        write_json(LOCK, plan)
    return plan


def normalize(x, weight, eps):
    f = x.float()
    variance = f.square().mean(-1, keepdim=True)
    return (weight * (f * torch.rsqrt(variance + eps))).to(x.dtype)


def heads(x):
    return x.view(1, x.size(1), 32, 128).transpose(1,2)


def probabilities(scores, mask):
    return torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)


def summarize(scores, now, bins, mask):
    baseline, current = probabilities(scores,mask), probabilities(now,mask)
    delta = now-scores
    change = current-baseline
    out = torch.stack([
        torch.stack((b.sum()*scores.shape[0], (delta.square()*b).sum(), (scores.square()*b).sum(),
                     (baseline*b).sum(), (baseline*delta.square()*b).sum(), ((change.abs()*b).sum()/2),
                     (change*b).sum()))
        for b in bins
    ]).cpu().tolist()
    # Top-1 may move even when the probability mass within a distance band is preserved.
    old_top = scores.masked_fill(~mask,-torch.inf).argmax(-1)
    new_top = now.masked_fill(~mask,-torch.inf).argmax(-1)
    return {
        "columns":["pairs","delta_sq","baseline_sq","base_prob","base_prob_delta_sq","tv_sum","signed_mass_sum"],
        "bins":out, "head_queries":old_top.numel(),
        "top1_flips":int((old_top!=new_top).sum()), "max_abs_score_delta":float(delta[mask.expand_as(delta)].abs().max()),
    }, delta


def cosine(first, second, masks):
    fa, fb = first.to(second.device), second
    blocks = torch.stack([torch.stack(((a*fa*fb).sum(),(a*fa.square()).sum(),(a*fb.square()).sum()))
                          for a in masks])
    return blocks.cpu().tolist()


class Observer:
    def __init__(self, model, queries, gain_sets, role, case, comparisons):
        self.model, self.gains, self.role, self.case = model, gain_sets, role, case
        device = model.device
        self.queries = torch.tensor(queries,device=device)
        self.lags = self.queries[:,None] - torch.arange(len(case["ids"]),device=device)
        self.changed = False
        self.base_scores = {}
        self.rows = [{ } for _ in model.model.layers]
        self.comparisons = comparisons
        self.proj = {}
        self.layer = 0
        self.rotary = native.apply_rotary_pos_emb
        self.handles = []

    def get_layer(self, _module, _args, _kwargs):
        self.layer = _module.layer_idx

    def raw_norm(self, side, module, args, _output):
        raw = args[0]
        self.proj[side] = raw
        if self.changed:
            return normalize(raw,self.gains["reciprocal"][self.layer][side],module.variance_epsilon)
        return None

    def add_cross(self, label, actual, masks):
        key = self.case["id"], self.layer, label
        if self.role == "original_reciprocal":
            self.comparisons[key]=actual.cpu()
        else:
            self.rows[self.layer][f"{label}_original_port_dot_squares"]=cosine(
                self.comparisons.pop(key),actual,masks)

    def capture(self, q, k, cos, sin, *args, **kwargs):
        i = self.layer
        layer = self.model.model.layers[i].self_attn
        qr, kr = self.rotary(q,k,cos,sin,*args,**kwargs)
        allowed = self.lags >= 0
        if layer.sliding_window is not None:
            allowed &= self.lags < layer.sliding_window
        allowed = allowed.unsqueeze(0)
        masks = [(allowed & (self.lags>=a) & (self.lags<=b)) for a,b in BINS]

        def scores(q, k):
            return (q[0, :, self.queries].float() @ k[0].float().transpose(-1,-2)) * layer.scaling

        observed = scores(qr,kr)
        row = self.rows[i]
        if self.changed:
            base = self.base_scores.pop(i)
            row["full"], delta = summarize(base,observed,masks,allowed)
            self.add_cross("full",delta,masks)
            return qr,kr
        self.base_scores[i] = observed
        sides = (("q",q,layer.q_norm),("k",k,layer.k_norm))
        for side, expected, module in sides:
            rebuilt = heads(normalize(self.proj[side], module.weight,module.variance_epsilon))
            if not rebuilt.view(torch.int16).equal(expected.view(torch.int16)):
                raise ValueError("Fixed-activation norm replay did not reproduce the native BF16 projection")
        row.update(layer=i+1,attention_type=layer.attention_type,bitwise_norm=True)
        for label, gains in self.gains.items():
            cq,ck = [heads(normalize(self.proj[s],gains[i][s],m.variance_epsilon)) for s,_,m in sides]
            qn,kn = self.rotary(cq,ck,cos,sin,*args,**kwargs)
            row[label], delta = summarize(observed,scores(qn,kn),masks,allowed)
            if label == "reciprocal":
                self.add_cross(label,delta,masks)
        return qr,kr

    def __enter__(self):
        for layer in self.model.model.layers:
            a = layer.self_attn
            self.handles.append(a.register_forward_pre_hook(self.get_layer,with_kwargs=True))
            for side in ("q","k"):
                def hook(module, args, output, side=side):
                    return self.raw_norm(side,module,args,output)
                self.handles.append(getattr(a,f"{side}_norm").register_forward_hook(hook))
        self.context = patch.object(native,"apply_rotary_pos_emb",self.capture)
        self.context.__enter__()
        return self

    def __exit__(self, *exc):
        self.context.__exit__(*exc)
        for handle in self.handles:
            handle.remove()


def device_gains(item, device):
    read_gains, checksum = radius.load_gains(Path(item["child_file"]),32)
    return {i:dict(zip(("q","k"),block.reshape(2,4096).to(device),strict=True))
            for i,block in read_gains.items()}, checksum


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan = freeze()
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    known = read(REPORT.with_name("olmo31_rope_radius_bound")/"audit.json")
    comparisons, result = {}, {}
    for role in ("original_reciprocal","tf_opd_port"):
        paths = plan["model_groups"][role]
        parent = Path(paths["parent_file"])
        verify(parent, paths["parent_weights_sha256"])
        verify(Path(paths["parent_config"]), paths["parent_config_sha256"])
        lifted, digest = device_gains(paths,device)
        if digest != known["groups"][role]["candidate_loaded_gain_bytes_sha256"]:
            raise ValueError("Reciprocal gains differ from the analytically audited BF16 arrays")
        gains = {"reciprocal":lifted}
        if role == "original_reciprocal":
            null, null_digest = device_gains(plan["model_groups"]["commuting_null"],device)
            if null_digest != known["groups"]["commuting_null"]["candidate_loaded_gain_bytes_sha256"]:
                raise ValueError("Commuting null gains changed")
            gains["commuting_null"] = null
        model = load_checkpoint(parent.parent,device)
        if model.dtype != torch.bfloat16 or sum(v.numel() for v in model.parameters()) != 7298011136:
            raise ValueError("Unexpected reloaded OLMo donor")
        result[role] = {"candidate_loaded_gain_sha256":digest, "cases":[]}
        print("loaded", role, flush=True)
        for case in plan["cases"]:
            ids = torch.tensor(case["ids"],device=device)[None]
            with olmo_layer_rope(model), Observer(model,case["queries"],gains,role,case,comparisons) as observer:
                a = model(input_ids=ids,use_cache=False,logits_to_keep=observer.queries).logits[0]
                observer.changed=True
                b = model(input_ids=ids,use_cache=False,logits_to_keep=observer.queries).logits[0]
                if len(observer.rows)!=32 or any("full" not in l for l in observer.rows) or observer.base_scores:
                    raise ValueError("Did not see both native forwards in every attention layer")
                native_ids, changed_ids = a.argmax(-1).tolist(), b.argmax(-1).tolist()
                result[role]["cases"].append({
                    "id":case["id"], "task":case["task"], "length":len(case["ids"]), "queries":case["queries"],
                    "layers":observer.rows, "next_ids_parent":native_ids, "next_ids_reciprocal":changed_ids,
                })
                del observer
            print(role,case["id"],"length",ids.size(1),
                  "next token flips",sum(a!=b for a,b in zip(native_ids,changed_ids)),flush=True)
            write_json(OUT,{"protocol_sha256":sha(LOCK),"device":torch.cuda.get_device_name(device),
                            "attention_replays":result})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if comparisons:
        raise ValueError("Cross-parent score changes did not form identical pairs")


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("action", choices=("freeze","run"))
    parse.add_argument("--device", default="cuda:2")
    args = parse.parse_args()
    if args.action == "freeze":
        freeze()
        print("frozen", sha(LOCK), flush=True)
    else:
        run(torch.device(args.device))
