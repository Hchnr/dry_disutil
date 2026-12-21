"""Store shared input residuals using actual shared-token causal gradients."""

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path
import lzma

import numpy as np
from safetensors.torch import load, load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts import audit_qwen05_visible_support_gap as common
from scripts import eval_qwen05_coupled_code_softmax as prior
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

broad, packed, base, dual, odds, transfer = prior.broad, prior.packed, prior.base, prior.dual, prior.odds, prior.transfer
ROOT, WORK = prior.ROOT / "matched_input_residual", prior.WORK / "matched_input_residual"
LOCK = ROOT / "protocol.json"
NEW = ("causal_input", "geometry_input", "causal_tied", "zero_input")
ROLES = ("teacher", "native49k", prior.OLD, prior.DUAL, *NEW)
XZ, SIDE, MANIFEST = "output_codebook.xz", "input_codebook.safetensors", "input_codebook.json"
SCOPE = 24000
SOURCE_SEED = 821623


def plan():
    if LOCK.exists():
        p = base.read(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    previous = base.read(prior.LOCK)
    old = previous["models"][prior.OLD]
    path = Path(old["path"]) / packed.SIDE
    verify(path, old["files"][packed.SIDE])
    raw = path.read_bytes()
    new = lzma.compress(raw, preset=6)
    assert len(raw) - len(new) >= SCOPE // 2 + 1024
    models = {role: previous["models"][role] for role in (*ROLES, "cross49k") if role not in NEW}
    native = models["native49k"]
    native_path = Path(native["path"])
    for name, digest in native["graphs_sha256"].items():
        verify(native_path / name, digest)
    tok, _ = broad.mix.old.load_visible_qwen(native_path)
    graph_ids = list(tok.student_to_graph_ids)
    assert graph_ids[native["boundary_id"]] == 151643 and len(set(graph_ids)) == 49152
    history = sorted(f for f in base.ROOT.rglob("protocol.json") if ROOT not in f.parents)
    past = [r for f in history for r in broad.mix.old.prior_rows(base.read(f))]
    past += [json.loads(l) for f in transfer.OLD_C4 for l in f.read_text().splitlines()]
    train = {}
    for domain, number in (("c4", 8), ("ewt", 4)):
        train[domain] = []
        for row in previous["training"][domain][:number]:
            encoding = tok.encode(row["text"], add_special_tokens=False).ids[:512]
            if len(encoding) != 512:
                raise ValueError(f"Cannot obtain a complete common-token window from {row['id']}")
            train[domain].append(row | {"physical_ids": encoding})
    docs, hosts = broad.held_docs(past + [t for rows in train.values() for t in rows])
    sources = (Path(__file__), Path(prior.__file__), Path(packed.__file__), Path(common.__file__), prior.LOCK, path,
               *(native_path / name for name in native["graphs_sha256"]),
               *dual.FILES_C4, broad.ZH, dual.anchored.AR, *history, *transfer.OLD_C4, *transfer.PROVENANCE)
    p = {"docs": docs, "models": models, "train": train, "roles": ROLES, "hosts_excluded": hosts,
         "sources": {str(f): sha(f) for f in sources}, "common_graph_ids": graph_ids,
         "method": "8x512 C4 train + 4x512 EWT author train, common 49k physical mapping, actual conditional CE input VJP. "
                   "Use 24000 lowest IDs of prior implicit ASCII tail, zero all IDs outside exact common support. "
                   "Shared 32D dictionary and at most 16 signed centers. Geometry labels minimize teacher row error. "
                   "Causal labels select different codes only for observed rows, under regularized conditional CE influence "
                   "at the original deployed input. Zero shares same byte layout. Tied arm uses same row correction as the "
                   "causal input arm on both sides. No output calibration or normalization is fitted.",
         "source_sidecar_bytes": len(raw), "lossless_xz_bytes": len(new), "input_scope_rows": SCOPE,
         "quality_gate": "C4 paired 95% BPB upper <=0 vs native49k; C4 common-input conditioned paired upper <0 vs zero; "
                         "EWT upper <=+.01 vs previous_ewt_dual; Chinese/Arabic upper <=+.01 vs archived prior."}
    ROOT.mkdir(parents=True, exist_ok=True)
    base.seal(LOCK, p)
    print("Froze matched-input candidate and untouched documents", sha(LOCK), {d:len(x) for d,x in docs.items()}, flush=True)
    return base.read(LOCK)


def input_scope(path, device):
    scope = np.sort(np.concatenate(dual.support(path, dual.GROUPED)))
    assert len(scope) >= SCOPE and len(np.unique(scope)) == len(scope)
    return torch.from_numpy(scope[:SCOPE].copy()).to(device=device, dtype=torch.long)


def expanded(book, values):
    basis = broad.sparse.dictionary(values)[-1]
    positive = book[:7]
    table = torch.cat((torch.zeros_like(book[:1]), positive, -positive, book[7:]))
    return (table.float() @ basis.T).bfloat16()


class InputBook(nn.Module):
    def __init__(self, original, ids, labels, table):
        super().__init__()
        self.original = original
        code = torch.zeros(broad.V, device=ids.device, dtype=torch.uint8)
        code[ids] = labels.to(torch.uint8)
        self.register_buffer("codes", code, persistent=False)
        self.register_buffer("table", table, persistent=False)

    @property
    def weight(self):
        return self.original.weight

    def forward(self, ids):
        return self.original(ids) + self.table[self.codes[ids].long()]


class TiedBook(nn.Module):
    def __init__(self, original, ids, labels, table):
        super().__init__()
        self.original = original
        used = labels != 0
        for name, value in (("ids", ids[used]), ("codes", labels[used]), ("table", table)):
            self.register_buffer(name, value, persistent=False)

    @property
    def weight(self):
        return self.original.weight

    def forward(self, h):
        logits = self.original(h)
        offset = F.linear(h, self.table).index_select(-1, self.codes)
        before = logits.index_select(-1, self.ids)
        return logits.index_copy_(-1, self.ids, before + offset)


def load_native(path, device):
    path = Path(path)
    m = base.read(path / MANIFEST)
    for name, digest in m["files"].items():
        verify(path / name, digest)
    payload = lzma.decompress((path / XZ).read_bytes())
    if sha256(payload).hexdigest() != m["decoded_output_weight_sha256"]:
        raise ValueError("Old output sidecar could not be restored bitwise")
    values = {k:v.to(device) for k,v in load(payload).items()}
    model = broad.mix.lex.load_lexical(path, device)
    model._sparse_source = str(path)
    group = dual.support(path, dual.GROUPED)
    if dual.support_sha(group) != m["support_sha256"]:
        raise ValueError("Unexpected restored vocabulary support")
    vectors = broad.reconstruct_read(model, values | {"centers":packed.expand(values["positive_and_mean"])}, group)
    model.set_output_embeddings(broad.BroadHead(model.lm_head, values, vectors))
    add = load_file(path / SIDE, device=device)
    ids = input_scope(path, device)
    labels = broad.unpack(add["rows"])
    if len(labels) != len(ids) or add["centers"].shape != (8, 2*broad.R):
        raise ValueError("Packed input vocabulary / prototype shape changed")
    patch = expanded(add["centers"], values)
    model.set_input_embeddings(InputBook(model.get_input_embeddings(), ids, labels, patch))
    if m["role"] == "causal_tied":
        model.set_output_embeddings(TiedBook(model.lm_head, ids, labels, patch))
    if model.get_input_embeddings().weight is not model.lm_head.weight or model.config.vocab_size != broad.V:
        raise ValueError("Native tied source embedding or namespace changed")
    if sum(t.numel() for t in model.parameters()) != m["inherited_parameters"]:
        raise ValueError("The native runtime no longer contains the inherited physical tensors")
    return model.eval()


def collect(model, p, lookup, allowed, device):
    grad = torch.zeros((SCOPE, broad.D), device=device)
    hits = torch.zeros(SCOPE, device=device)
    raw = {}
    model.requires_grad_(False)
    for domain, docs in p["train"].items():
        nll, changed_sites = 0., 0
        for row in docs:
            y = torch.tensor(row["physical_ids"], device=device)
            ids = torch.cat((torch.tensor([151643], device=device), allowed[y[:-1]]))
            x = model.get_input_embeddings()(ids[None]).detach().requires_grad_(True)
            h = model.model(inputs_embeds=x, use_cache=False).last_hidden_state[0]
            dh = []
            for hs, ys in zip(h.detach().split(64), y.split(64), strict=True):
                active = hs.requires_grad_(True)
                logits = model.lm_head(active).index_select(-1, allowed)
                loss = F.cross_entropy(logits.float(), ys, reduction="sum")
                dh.append(torch.autograd.grad(loss, active)[0])
                nll += float(loss.detach())
            dx = torch.autograd.grad(h, x, torch.cat(dh))[0][0]
            i = lookup[ids]
            on = i >= 0
            grad.index_add_(0, i[on], dx[on].float())
            hits.index_add_(0, i[on], torch.ones_like(i[on], dtype=hits.dtype))
            changed_sites += int(on.sum())
        raw[domain] = {"conditional_nll":nll,"positions":512*len(docs),"forwards":len(docs),
                       "end_to_end_input_vjps":len(docs),"seen_input_hits":changed_sites}
    return grad, hits, raw


def fit(p, device):
    src = p["models"][prior.OLD]
    path = Path(src["path"])
    vals = load_file(path / packed.SIDE, device=device)
    model = packed.load_compact(path, device)
    ids = input_scope(path, device)
    allowed = torch.tensor(p["common_graph_ids"], device=device)
    in_common = torch.isin(ids, allowed)
    lookup = torch.full((broad.V,), -1, device=device, dtype=torch.long)
    lookup[ids[in_common]] = torch.arange(SCOPE, device=device)[in_common]
    grad, hits, diag = collect(model, p, lookup, allowed, device)
    with torch.no_grad():
        teacher_path = Path(p["models"]["teacher"]["path"]) / "model.safetensors"
        verify(teacher_path, p["models"]["teacher"]["model_sha256"])
        teacher = load_file(teacher_path)[base.EMBED]
        inherited = model.get_input_embeddings()(ids).float()
        residual = teacher[ids.cpu()].to(device).float() - inherited
        basis = broad.sparse.dictionary(vals)[-1]
        metric = basis.T @ basis
        latent = torch.linalg.solve(metric, (residual @ basis).T).T
        code16 = broad.learn_centers(latent[in_common], metric.double().float(), 1+hits[in_common])
        book = torch.cat((code16[1:8], code16[15:16])).contiguous()
        table = expanded(book, vals).float()
        realized = (inherited[:,None,:]+table[None,:,:]).bfloat16().float()-inherited[:,None,:]
        geometry = realized.square().sum(-1) - 2*(residual[:,None,:]*realized).sum(-1)
        influence = (grad[:,None,:]*realized).sum(-1)
        fitted = hits > 0
        gain_scale = geometry[fitted].abs().mean().clamp_min(1e-9)
        grad_scale = (influence[fitted].abs().mean() / hits[fitted].mean()).clamp_min(1e-9)
        weight = gain_scale / grad_scale
        natural = geometry + weight * influence / hits.clamp_min(1)[:,None]
        g = geometry.argmin(-1)
        c = natural.argmin(-1)
        g[~in_common] = 0
        c[~fitted] = g[~fitted]
        z = torch.zeros_like(c)
        selected = {"causal_input":c,"geometry_input":g,"causal_tied":c,"zero_input":z}
        measured = {"fitting":diag,"allowed_scope_ids":int(in_common.sum()),"observed_scope_ids":int(fitted.sum()),
                    "changed_codes_causal_vs_static":int((c!=g).sum()),"influence_relative_scale":float(weight),
                    "physical":{n:{"nonzero_rows":int((labels!=0).sum()),
                               "geometry_error_change":float(geometry.gather(-1,labels[:,None]).sum()),
                               "linearized_CE_change":float(influence.gather(-1,labels[:,None]).sum())}
                               for n,labels in selected.items()}}
    del model
    return book.cpu(), {n:broad.pack(x).cpu() for n,x in selected.items()}, measured


def publish(p, device):
    receipt = ROOT / "construction.json"
    if receipt.exists():
        c = base.read(receipt)
        verify(LOCK, c["protocol_sha256"])
        return c["models"]
    book, rows, diag = fit(p, device)
    src = p["models"][prior.OLD]
    parent = Path(src["path"])
    old = (parent / packed.SIDE).read_bytes()
    payload = lzma.compress(old, preset=6)
    keep = {k:h for k,h in src["files"].items() if k != packed.SIDE}
    models = {}
    for name in NEW:
        folder = WORK / name
        folder.mkdir(parents=True, exist_ok=True)
        for key, digest in keep.items():
            origin = parent / key
            if not (folder / key).exists():
                (folder / key).hardlink_to(origin)
            verify(folder / key, digest)
        (folder / XZ).write_bytes(payload)
        save_file({"centers":book,"rows":rows[name]}, folder / SIDE)
        files = keep | {XZ:sha(folder / XZ), SIDE:sha(folder / SIDE)}
        live_bytes = src["bytes"] - len(old) + len(payload) + (folder / SIDE).stat().st_size
        release_bytes = sum((folder / k).stat().st_size for k in files)
        if live_bytes > src["bytes"]:
            raise ValueError("Candidate exceeds actual allowed weight and index bytes")
        m = {"role":name,"files":files,"bytes":live_bytes,"all_release_files_bytes":release_bytes,"scope_rows":SCOPE,
             "inherited_parameters":src["parameters"],"added_bf16_prototype_values":book.numel(),
             "added_weights_and_nibble_slots":book.numel()+SCOPE,"support_sha256":src["support_sha256"],
             "decoded_output_weight_sha256":src["files"][packed.SIDE]}
        base.seal(folder / MANIFEST, m)
        models[name] = m | {"path":str(folder),"manifest_sha256":sha(folder / MANIFEST)}
    if len({x["bytes"] for x in models.values()}) != 1:
        raise ValueError("Matched models did not receive identical physical capacity")
    base.seal(receipt, {"protocol_sha256":sha(LOCK),"models":models,"diagnostics":diag})
    print("Physically sealed matched-input models", sha(receipt), diag, flush=True)
    return models


def summarize(p, results):
    rng = np.random.default_rng(SOURCE_SEED)
    out = {}
    for domain, docs in p["docs"].items():
        bs = np.array([r["bytes"] for r in docs])*log(2)
        sampled = rng.integers(len(docs), size=(10000, len(docs)))
        den = bs[sampled].sum(axis=1)
        out[domain] = {}
        for route in ("native", "common"):
            data = {}
            for role in ROLES:
                if route not in results[role]:
                    continue
                rows = results[role][route][domain]
                if [r["id"] for r in rows] != [r["id"] for r in docs]:
                    raise ValueError("Actual score lost fixed source article order")
                data[role] = np.array([r["nll"] for r in rows])
            paired = {}
            for role in NEW:
                paired[role]={}
                for ref,value in data.items():
                    if ref == role: continue
                    delta = data[role] - value
                    paired[role][ref]={"delta_bpb":float(delta.sum()/bs.sum()),
                                       "ci95":np.quantile(delta[sampled].sum(axis=1)/den,[.025,.975]).tolist()}
            out[domain][route]={"bpb":{k:float(v.sum()/bs.sum()) for k,v in data.items()},"paired":paired}
    return out


@torch.inference_mode()
def evaluate(p, models, device):
    docs = transfer.rate.encodings({"models":models,"docs":p["docs"]})
    mapping = p["common_graph_ids"]
    allowed = torch.tensor(mapping, device=device)
    labels = np.zeros(broad.V, dtype=np.int8)
    results, probes = {}, {}
    prefix = "He returned to the international airport. 中文也参与。 ثم عاد"
    for role in ROLES:
        row = models[role]
        path = Path(row["path"])
        if role in NEW:
            verify(path / MANIFEST, row["manifest_sha256"])
            m = load_native(path, device)
        elif role == prior.OLD:
            verify(path / packed.MANIFEST, row["manifest_sha256"])
            m = packed.load_compact(path, device)
        elif role == prior.DUAL:
            verify(path / dual.MANIFEST, row["manifest_sha256"])
            m = dual.load_bucket(path, device)
        else:
            verify(path / "model.safetensors", row["model_sha256"])
            m = load_checkpoint(path, device)
        native = "native49k" if role == "native49k" else "teacher"
        results[role] = {"native":transfer.scriptwise.score(m, native, docs, row.get("boundary_id",151643), labels, device)}
        if role not in ("teacher", prior.DUAL):
            if role == "native49k":
                results[role]["common"] = results[role]["native"]
            else:
                output = {}
                for domain, values in docs.items():
                    output[domain] = []
                    for doc in values:
                        index = doc["native49k"]
                        ids = [mapping[i] for i in index]
                        _,nll = common.score(m,ids,device,151643,allowed,torch.tensor(index,device=device))
                        output[domain].append({"id":doc["id"],"bytes":doc["bytes"],"tokens":len(index),"nll":nll})
                results[role]["common"] = output
        if role in NEW:
            tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
            orig = AutoTokenizer.from_pretrained(base.SOURCE,local_files_only=True)
            ids = tok(prefix,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
            if ids[0].tolist() != orig(prefix,add_special_tokens=False).input_ids:
                raise ValueError("Ordinary tokenizer changed original Qwen IDs")
            pre = m(ids,use_cache=True)
            first = pre.logits[:,-1].argmax(-1)[:,None]
            dec = m(first,past_key_values=pre.past_key_values,use_cache=True).logits
            all_logits = m(torch.cat((ids,first),-1),use_cache=False).logits[:,-1:]
            gen = m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=2,do_sample=False)[0,ids.size(1):].tolist()
            assert len(gen)==2 and gen==[int(first),int(dec.argmax())] and dec.shape==(1,1,broad.V)
            probes[role] = {"original_ids":ids[0].tolist(),"cached_logit_shape":list(dec.shape),
                            "cached_uncached_top1_same":bool(dec.argmax()==all_logits.argmax()),
                            "cached_uncached_max_logit_abs":float((dec.float()-all_logits.float()).abs().max()),
                            "greedy_two_tokens":gen}
        del m
        base.seal(ROOT / f"{role}.json", results[role])
        print("Completed independent native paired score",role,flush=True)
    for route in ("native","common"):
        for d in p["docs"]:
            a = results[prior.OLD][route][d]
            b = results["zero_input"][route][d]
            if any(x["nll"]!=y["nll"] for x,y in zip(a,b,strict=True)):
                raise ValueError("Lossless zero-input control did not exactly reproduce source NLL")
    base.seal(ROOT / "per_document.json", {"scores":results,"native_probes":probes})
    base.seal(ROOT / "summary.json", {"protocol_sha256":sha(LOCK),"physical_sha256":sha(ROOT/"construction.json"),
              "raw_scores_sha256":sha(ROOT/"per_document.json"),"domains":summarize(p,results),"native_probes":probes})
    print("Finished frozen input intervention",sha(ROOT/"summary.json"),flush=True)


def run(gpu):
    p = plan()
    device = f"cuda:{gpu}"
    with odds.parent.lease(gpu):
        models = p["models"] | publish(p,device)
        evaluate(p, models, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze","run"))
    cli.add_argument("--gpu",type=int,default=5)
    args = cli.parse_args()
    torch.set_num_threads(6)
    plan() if args.stage=="freeze" else run(args.gpu)
