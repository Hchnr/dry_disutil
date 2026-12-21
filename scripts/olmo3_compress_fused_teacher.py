"""Transport a physical compression structure to a zero-data fused OLMo teacher."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import shutil
from time import monotonic

from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_sliding_rotary_config
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights
from scripts import eval_olmo3_think_closed_code_prompt as closed
from scripts import eval_olmo3_think_complementarity as panel
from scripts.eval_olmo_vocab_tail_late_ffn import sliced_indices
from scripts.ifeval_run import sha, verify, write_json


REPORT = panel.REPORT / "physical_compression_transfer"
WORK = panel.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
SHAPE_RECEIPT = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/construction.json")
FUSED_RECEIPT = panel.REPORT / "weight_only_row_transport/anchor_alias_rows/interpolate_75.json"
FUSED_LOCK = FUSED_RECEIPT.with_name("protocol.json")
BASE = Path("data/models/olmo-base")
EMBED = "model.embed_tokens.weight"
BASIS = "model.embed_tokens.basis"
COEFF = "model.embed_tokens.coefficients"
AUX = ("embedding_parent.safetensors", "embedding_second_parent.safetensors")
DOMAINS = ("math", "code")
ROLES = ("transferred_support", "rewritten_qk")


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    primary = panel.freeze()
    closed.freeze(primary)
    template = panel.read(SHAPE_RECEIPT)["model"]
    fused = panel.read(FUSED_RECEIPT)
    verify(FUSED_LOCK, fused["protocol_sha256"])
    shape, source = Path(template["path"]), Path(fused["model"]["path"])
    exact_base = panel.read(Path("reports/delta_geometry/olmo3_think_complementarity/full_weight_geometry/verified_shards.json"))
    base_parts = {Path(p).name: v["sha256"] for p,v in exact_base["files"].items() if v["role"] == "base"}
    paths = (Path(__file__), SHAPE_RECEIPT, FUSED_RECEIPT, FUSED_LOCK, panel.LOCK, closed.LOCK,
             shape/"config.json", source/"config.json", BASE/"model.safetensors.index.json",
             source/"model.safetensors.index.json", source/"tokenizer.json",
             Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/query_compact.py"),
             Path("src/drydistill/olmo_decode.py"), Path("scripts/eval_olmo_vocab_tail_late_ffn.py"))
    plan = {"pins": {str(p): sha(p) for p in paths}, "fused": fused["model"], "shape": template,
            "base_parts": base_parts, "uncompressed_parameters": fused["parameters"],
            "compressed_parameters": template["parameters"], "seeds": {"vocabulary_fit": 76289, "qk_tail": 61220},
            "rotary_distance": 2048, "method": "Reuse the physical FFN widths, verified FFN support, logical token "
            "layout, and two exact parent IDs per tail row from an accepted single-teacher 7B student. Refit both "
            "input embeddings and dropped Q/K energy to the fused checkpoint. Preserve the dense fused head, V/O, "
            "and residual normalization. Build two distinct equal-parameter artifacts: inherited Q/K row support, "
            "and support reselected jointly per head using the new teacher's row energies and relative rotary phase. "
            "Construction uses zero text, teacher forwards or gradients. Compare on the old exposed 16+16 only. "
            "The previous 48+32 and new guarded-model holdouts are excluded from construction and evaluation."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def readers(stack, folder, shard_digests):
    index = panel.read(folder/"model.safetensors.index.json")["weight_map"]
    if set(index.values()) != set(shard_digests):
        raise ValueError("Checkpoint index does not match the registered shards")
    shards = {}
    for filename, digest in shard_digests.items():
        verify(folder/filename, digest)
        shards[filename] = stack.enter_context(safe_open(folder/filename, framework="pt", device="cpu"))
    return {key: shards[part] for key, part in index.items()}


def parent_coefficients(t, a, b, g0, g1):
    dot = lambda x, y: (x * y).sum(-1)
    cross = dot(a, b)
    a_scale = dot(a, a).clamp_min(1e-9)
    b_scale = dot(b, b).clamp_min(1e-9)
    target_a, target_b = dot(t, a), dot(t, b)
    for _ in range(8):
        g0 = ((target_a - cross * g1) / a_scale).clamp(0, 1)
        g1 = ((target_b - cross * g0) / b_scale).clamp(0, 1)
    return g0.bfloat16(), g1.bfloat16()


def fit_input(embedding, inverse, exact_count, parents, rank, device, seed):
    exact = embedding[inverse[:exact_count]].contiguous()
    tail = embedding[inverse[exact_count:]].to(device).float()
    anchors = [exact[p["parents"].long()].to(device).float() for p in parents]
    initial = [p["gain"].to(device).float() for p in parents]
    first, second = parent_coefficients(tail, *anchors, *initial)
    residual = tail - first.float()[:,None]*anchors[0] - second.float()[:,None]*anchors[1]
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(seed)
        _, _, right = torch.pca_lowrank(residual, q=rank+16, center=False, niter=3)
    orthogonal = right[:, :rank].contiguous()
    perpendicular = [v - (v @ orthogonal) @ orthogonal.T for v in (tail, *anchors)]
    first, second = parent_coefficients(*perpendicular, first.float(), second.float())
    basis = orthogonal.T.contiguous().bfloat16()
    residual = tail - first.float()[:,None]*anchors[0] - second.float()[:,None]*anchors[1]
    vectors = basis.float()
    coefficients = torch.linalg.solve(vectors @ vectors.T, (residual @ vectors.T).T).T.contiguous().bfloat16()
    recovered = F.linear(coefficients, basis.T).float() + first.float()[:,None]*anchors[0] + second.float()[:,None]*anchors[1]
    error = float((tail - recovered.bfloat16().float()).norm()/tail.norm())
    parts = [{"parents": p["parents"], "gain": gain.cpu()} for p,gain in zip(parents,(first,second),strict=True)]
    return {EMBED: exact, BASIS: basis.cpu(), COEFF: coefficients.cpu()}, parts, error


def best_rows(values, counts, anchored):
    # Keep inherited rows ahead of ties when no opposite-side support remains.
    prior = torch.argsort(anchored.to(torch.int8), dim=-1, descending=True, stable=True)
    order = torch.gather(prior, 1, torch.argsort(torch.gather(values, 1, prior), dim=-1, descending=True, stable=True))
    return torch.argsort(order, dim=-1) < counts[:,None]


def choose_qk(q, k, gains, inherited, config, frequency, distance):
    heads = config["num_attention_heads"]
    head_dim = config["hidden_size"] // heads
    half = head_dim // 2
    offsets = torch.arange(distance, device=q.device)
    same = (offsets[:,None]*frequency).cos().square().mean(0)
    # Rows at matching half-coordinates contribute with cos; opposite halves with sin.
    phase = torch.stack((same, 1-same, 1-same, same), dim=-1).reshape(half,2,2)
    q_energy, k_energy = [(v.float().square().sum(1) * g.float().square()).reshape(heads,2,half).transpose(1,2)
                          for v,g in zip((q,k),gains,strict=True)]
    energy = q_energy[:,:,:,None] * k_energy[:,:,None,:] * phase
    mq, mk = [m.view(heads,head_dim) for m in inherited]
    cq, ck = mq.sum(1), mk.sum(1)

    def to_head(x):
        return x.transpose(1,2).reshape(heads,head_dim)
    def to_plane(x):
        return x.reshape(heads,2,half).transpose(1,2)
    def value(a,b):
        return (energy*to_plane(a)[:,:,:,None]*to_plane(b)[:,:,None,:]).sum((1,2,3))
    def update(a,b,k_first):
        for _ in range(8):
            if k_first:
                b = best_rows(to_head((energy*to_plane(a)[:,:,:,None]).sum(2)),ck,mk)
            a = best_rows(to_head((energy*to_plane(b)[:,:,None,:]).sum(3)),cq,mq)
            if not k_first:
                b = best_rows(to_head((energy*to_plane(a)[:,:,:,None]).sum(2)),ck,mk)
        return a,b

    best_a, best_b, baseline = mq, mk, value(mq,mk)
    current = baseline
    for a,b in (update(mq,mk,False), update(mq,mk,True),
                update(best_rows(to_head(energy.sum(3)),cq,mq),best_rows(to_head(energy.sum(2)),ck,mk), False)):
        score = value(a,b)
        improve = score > current
        best_a, best_b = torch.where(improve[:,None],a,best_a), torch.where(improve[:,None],b,best_b)
        current = torch.maximum(current,score)
    total = energy.sum()
    if not (torch.equal(best_a.sum(1),cq) and torch.equal(best_b.sum(1),ck)):
        raise ValueError("Static selection changed a per-head row budget")
    return (best_a.flatten(),best_b.flatten()), {"active_energy_before":float(baseline.sum()/total),
            "active_energy_after":float(current.sum()/total), "query_rows_replaced":int((mq&~best_a).sum()),
            "key_rows_replaced":int((mk&~best_b).sum())}


def record_package(role, physical, parents, config, mapping, source, metadata, plan):
    location = WORK / role
    staging = location.with_suffix(".creating")
    staging.mkdir(parents=True, exist_ok=True)
    files = ["config.json", "mapping.json", "model.safetensors", *AUX]
    for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
                 "special_tokens_map.json", "generation_config.json"):
        if (source/name).exists():
            shutil.copyfile(source/name, staging/name)
            files.append(name)
    base_count = sum(t.numel() for t in physical.values())
    total = base_count + sum(p["gain"].numel() for p in parents)
    if base_count != mapping["parameters"] or total != plan["compressed_parameters"]:
        raise ValueError(f"Unexpected compressed physical budget {base_count}, {total}")
    write_json(staging/"config.json",config)
    write_json(staging/"mapping.json",mapping | {"plan_sha256":sha(LOCK)})
    save_file(physical, staging/"model.safetensors", metadata={"format":"pt"})
    for name, data in zip(AUX,parents,strict=True):
        save_file(data,staging/name)
    with safe_open(staging/"model.safetensors",framework="pt",device="cpu") as saved:
        if set(saved.keys()) != physical.keys() or not all(torch.equal(saved.get_tensor(k),t) for k,t in physical.items()):
            raise ValueError("Physical write did not reproduce the complete intended tensors")
    checks = {f:sha(staging/f) for f in files}
    staging.replace(location)
    write_json(REPORT/f"{role}.json",{"protocol_sha256":sha(LOCK),"path":str(location),"files":checks,
               "parameters":total,"text_tokens":0,"model_forwards":0,"gradient_updates":0,**metadata})
    print("wrote",role,total,flush=True)


@torch.inference_mode()
def build(plan, device):
    start = monotonic()
    source, shape = Path(plan["fused"]["path"]), Path(plan["shape"]["path"])
    for f,d in plan["shape"]["sha256"].items():
        verify(shape/f,d)
    template, config = (panel.read(folder/"config.json") for folder in (shape,source))
    mapping = panel.read(shape/"mapping.json")
    inv = torch.tensor(mapping["logical_rows"]).argsort()
    alias_ids = panel.read(FUSED_LOCK)["rows"]
    parent_maps = [load_file(shape/f) for f in AUX]
    cfg = AutoConfig.from_pretrained(source,local_files_only=True)
    local = olmo_sliding_rotary_config(cfg)
    full_rope = Olmo3RotaryEmbedding(cfg,device=device)
    local_rope = Olmo3RotaryEmbedding(local,device=device) if local is not None else full_rope
    metadata = {}
    with ExitStack() as stack:
        fused = readers(stack,source,plan["fused"]["shards"])
        base = readers(stack,BASE,plan["base_parts"])
        blueprint = stack.enter_context(safe_open(shape/"model.safetensors",framework="pt",device="cpu"))
        def load(reader,key):
            return reader[key].get_tensor(key)
        exact_count, _ = blueprint.get_slice(EMBED).get_shape()
        rank, _ = blueprint.get_slice(BASIS).get_shape()
        if any(mapping["logical_rows"][i] >= exact_count for i in alias_ids):
            raise ValueError("A reserved alias became a compressed row")
        weights = {k:load(fused,k) for k in fused if k != EMBED}
        vocab, parents, reconstruction = fit_input(load(fused,EMBED),inv,exact_count,parent_maps,rank,device,
                                                   plan["seeds"]["vocabulary_fit"])
        weights.update(vocab)
        new = dict(weights)
        measures, masks = {}, {role: {name:[] for name in PROJECTION_CONFIGS.values()} for role in ROLES}
        trimmed = []
        for layer, width in enumerate(template["intermediate_sizes"]):
            prefix = f"model.layers.{layer}"
            if width != config["intermediate_size"]:
                g,u,d = [f"{prefix}.mlp.{module}_proj.weight" for module in ("gate","up","down")]
                keep = sliced_indices(blueprint.get_tensor(g),load(base,g))
                if not torch.equal(blueprint.get_tensor(u),load(base,u)[keep]) or not torch.equal(blueprint.get_tensor(d),load(base,d)[:,keep]):
                    raise ValueError(f"Unverified original FFN support at layer {layer}")
                shared = {g:weights[g][keep].contiguous(),u:weights[u][keep].contiguous(),d:weights[d][:,keep].contiguous()}
                weights.update(shared)
                new.update(shared)
                trimmed.append(layer)
            qp,kp = [f"{prefix}.self_attn.{side}_proj.weight" for side in ("q","k")]
            qn,kn = [f"{prefix}.self_attn.{side}_norm.weight" for side in ("q","k")]
            positions = [template[PROJECTION_CONFIGS[side]][layer] for side in ("q","k")]
            inherited = []
            for p,key in zip(positions,(qp,kp),strict=True):
                m = torch.zeros(weights[key].shape[0],device=device,dtype=torch.bool)
                m[p["keep"]] = True
                inherited.append(m)
            wk = [weights[k].to(device) for k in (qp,kp)]
            gains = [weights[k].to(device) for k in (qn,kn)]
            rope = local_rope if config["layer_types"][layer] == "sliding_attention" else full_rope
            selected, measures[layer] = choose_qk(*wk,gains,inherited,config,rope.inv_freq,plan["rotary_distance"])
            for role, destination, supporters in zip(ROLES,(weights,new),(inherited,selected),strict=True):
                for j,(proj,norm,p,m,w,g) in enumerate(zip((qp,kp),(qn,kn),positions,supporters,wk,gains,strict=True)):
                    thin,x,ids = query_weights(w,g,~m,p["rank"],plan["seeds"]["qk_tail"]+2*layer+j,p["diagonal"])
                    destination[proj],destination[norm] = thin.cpu(),x.cpu()
                    masks[role][PROJECTION_CONFIGS["q" if j == 0 else "k"]].append(p | {"keep":ids.tolist()})
            if layer % 8 == 7:
                print("formed physical fused layer",layer,flush=True)
        for role,data in zip(ROLES,(weights,new),strict=True):
            if data.keys() != set(blueprint.keys()) or any(t.dtype != torch.bfloat16 for t in data.values()):
                raise ValueError("Wrong compact state names or weight dtype")
            if not torch.equal(data["lm_head.weight"],load(fused,"lm_head.weight")):
                raise ValueError("The fused output head was changed")
            role_cfg = config | masks[role] | {"intermediate_sizes":template["intermediate_sizes"]}
            metadata = {"tail_input_relative_l2":reconstruction,"qk_layers":measures,
                        "trimmed_ffn_layers":trimmed,"exact_embedding_rows":exact_count,
                        "fit_seconds":monotonic()-start}
            record_package(role,data,parents,role_cfg,mapping,source,metadata,plan)


@torch.inference_mode()
def evaluate(plan, role, device):
    if role == "dense_parent":
        physical = plan["fused"]
        folder = Path(physical["path"])
        from scripts import eval_olmo3_think_panel_students as reference
        model,_ = reference.native.load_model(physical,device)
        count = plan["uncompressed_parameters"]
    else:
        physical = panel.read(REPORT/f"{role}.json")
        verify(LOCK,physical["protocol_sha256"])
        folder = Path(physical["path"])
        for name, digest in physical["files"].items():
            verify(folder/name,digest)
        model = load_paired_parent_vocab(folder,device)
        count = physical["parameters"]
    if model.dtype != torch.bfloat16 or sum(x.numel() for x in model.parameters()) != count:
        raise ValueError("Non-matching BF16 generation package")
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    primary = panel.freeze()
    program = closed.freeze(primary)
    records = {"math":primary["rows"]["math"], "code":program["rows"]}
    caps = {"math":primary["caps"]["math"], "code":program["cap"]}
    results = {}
    started = monotonic()
    print("reloaded",role,count,flush=True)
    for domain in ("code","math"):
        cases = records[domain]
        for r in cases:
            if tok.encode(r["prompt"],add_special_tokens=False).ids != r["input_ids"]:
                raise ValueError(f"Visible tokenizer change for {r['id']}")
        cap = caps[domain]
        context = (cap+max(len(r["input_ids"]) for r in cases)+127)//128*128
        queue = [(r,r["input_ids"],cap) for r in cases]
        witness = panel.common.WitnessTokenizer(tok)
        with decoder_layer_rope():
            decoder = Decoder(model,batch=primary["batch"],context=context,graph=False)
            preflight = decoder.verify(cases[0]["input_ids"])
            rows = []
            for q,text,n,finish in decoder.generate(queue,primary["stops"],witness,lambda *_:False):
                history = list(witness.ids)
                if len(history) != n or tok.decode(history,skip_special_tokens=False) != text:
                    raise ValueError(f"Token witness changed {q['id']}")
                correct, detail = panel.score(domain,q,text)
                rows.append({"id":q["id"],"tokens":history,"finish":finish,"correct":correct,"score":detail,
                             "strict":correct and finish == "eos"})
        del decoder
        if sorted(r["id"] for r in rows) != sorted(q["id"] for q in cases):
            raise ValueError("Incomplete evaluation")
        raw = WORK/f"{role}_{domain}.json"
        write_json(raw,{"protocol_sha256":sha(LOCK),"rows":rows,"preflight":preflight})
        results[domain] = {"strict":sum(r["strict"] for r in rows),"correct":sum(r["correct"] for r in rows),
                           "eos":sum(r["finish"] == "eos" for r in rows),"n":len(rows),"sha256":sha(raw)}
        print(role,domain,results[domain],monotonic()-started,flush=True)
    write_json(REPORT/f"{role}_scores.json",{"protocol_sha256":sha(LOCK),"parameters":count,"domains":results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("freeze","build","evaluate"))
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--role",choices=(*ROLES,"dense_parent"))
    opts = parser.parse_args()
    trial = freeze()
    print("frozen compression transfer",sha(LOCK),flush=True)
    if opts.operation != "freeze":
        with (panel.WORK.parent/f"cuda{opts.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu = torch.device(f"cuda:{opts.gpu}")
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            if opts.operation == "build":
                build(trial,gpu)
            else:
                evaluate(trial,opts.role,gpu)
