"""Measure exact dense restorations inside one native compact OLMo checkpoint."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch import nn

from drydistill.olmo_vocab_paired_parent import PairedParentResidualInput
from drydistill.query_compact import CompactProjection, PROJECTION_CONFIGS
from scripts import olmo3_compress_fused_teacher as transfer
from scripts.ifeval_run import sha, verify, write_json


panel = transfer.panel
REPORT = panel.REPORT / "physical_compression_transfer_component_audit"
WORK = panel.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROLES = ("restore_qk", "restore_vocab_ffn")


def shape_number(shape):
    return int(np.prod(shape, dtype=np.int64))


def restoration_keys(config):
    qk = []
    dense_ffn = []
    for layer, width in enumerate(config["intermediate_sizes"]):
        qk.extend(f"model.layers.{layer}.self_attn.{side}_{name}.weight"
                  for side in ("q","k") for name in ("proj","norm"))
        if width != config["intermediate_size"]:
            dense_ffn.extend(f"model.layers.{layer}.mlp.{side}_proj.weight" for side in ("gate","up","down"))
    return {ROLES[0]: qk, ROLES[1]: [transfer.EMBED, *dense_ffn]}


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for file, digest in plan["pins"].items():
            verify(Path(file), digest)
        return plan
    origin = transfer.freeze()
    receipt_file = transfer.REPORT / "transferred_support.json"
    compact = panel.read(receipt_file)
    verify(transfer.LOCK, compact["protocol_sha256"])
    parent = Path(origin["fused"]["path"])
    folder = Path(compact["path"])
    config = panel.read(folder / "config.json")
    keys = restoration_keys(config)
    dense_map = panel.read(parent / "model.safetensors.index.json")["weight_map"]
    expected, shapes = {}, {}
    with ExitStack() as stack:
        native = stack.enter_context(safe_open(folder/"model.safetensors",framework="pt",device="cpu"))
        dense = {name: stack.enter_context(safe_open(parent/name,framework="pt",device="cpu"))
                 for name in sorted({dense_map[k] for rows in keys.values() for k in rows})}
        sparse_lexical = sum(shape_number(native.get_slice(k).get_shape()) for k in (transfer.BASIS, transfer.COEFF))
        slim_parents = 0
        for filename in transfer.AUX:
            ids = stack.enter_context(safe_open(folder/filename,framework="pt",device="cpu"))
            slim_parents += shape_number(ids.get_slice("gain").get_shape())
        for role, rows in keys.items():
            shapes[role] = {k: {"before": native.get_slice(k).get_shape(),
                                "dense": dense[dense_map[k]].get_slice(k).get_shape()} for k in rows}
            delta = sum(shape_number(v["dense"])-shape_number(v["before"]) for v in shapes[role].values())
            remove = sparse_lexical + slim_parents if role == ROLES[1] else 0
            expected[role] = compact["parameters"] + delta - remove
    trimmed = [i for i,w in enumerate(config["intermediate_sizes"]) if w != config["intermediate_size"]]
    if (len(keys[ROLES[0]]) != 128 or trimmed != compact["trimmed_ffn_layers"]
            or len(keys[ROLES[1]]) != 1+3*len(trimmed)):
        raise ValueError("Expected 64 attention projections and gains, or all registered trimmed FFNs plus input embeddings")
    if sum(expected.values()) != compact["parameters"] + origin["uncompressed_parameters"]:
        raise ValueError("Complementary restoration accounting does not close")
    filenames = (Path(__file__), Path(transfer.__file__), transfer.LOCK, receipt_file, transfer.FUSED_RECEIPT,
                 transfer.FUSED_LOCK, panel.LOCK, transfer.closed.LOCK, folder/"config.json",
                 folder/"mapping.json", folder/"tokenizer.json", parent/"model.safetensors.index.json",
                 Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/olmo_decode.py"))
    trial = {
        "pins": {str(path):sha(path) for path in filenames}, "roles": list(ROLES),
        "physical_parent": origin["fused"], "strictly_reloaded_compact": compact,
        "original_evaluation_sha256": sha(transfer.LOCK),
        "dense_parameters": origin["uncompressed_parameters"], "compact_parameters": compact["parameters"],
        "transient_parameters": expected, "replacement_coordinates": shapes, "trimmed_ffn_layers": trimmed,
        "design": "Two transient counterfactuals of the same strictly reloaded transferred_support object. "
                  "restore_qk reinstates native complete Q/K projection weights with dense nn.Linear and "
                  "their original RMS gains from exact interpolate_75. It retains paired-parent lexical "
                  "input and every registered trimmed FFN. restore_vocab_ffn reverses only those lexical "
                  "and FFN changes and retains all CompactProjection modules and their compressed gains.",
        "evaluation": "Call the unchanged physical compression evaluator in this process with a local loader "
                      "wrapper only. Same old exposed 16 math + 16 closed-code items, exact original IDs, "
                      "batch, caps and natural EOS, same per-domain Decoder(graph=False).verify, layer-specific "
                      "RoPE and actual free generation. No new tests, leave-out data, model fit, or persisted weights.",
        "baseline_afterwards_only": {role: {d: str(transfer.WORK/f"{role}_{d}.json") for d in transfer.DOMAINS}
                                     for role in ("dense_parent","transferred_support")},
    }
    write_json(LOCK, trial)
    return trial


def dense_linear(payload, device):
    if payload.dtype != torch.bfloat16 or payload.ndim != 2:
        raise ValueError("A restored projection is not the exact native BF16 matrix")
    rows, columns = payload.shape
    dense = nn.Linear(columns, rows, bias=False, dtype=torch.bfloat16, device="meta")
    dense.weight = nn.Parameter(payload.to(device), requires_grad=False)
    return dense.eval()


def dense_parameter(payload, device):
    if payload.dtype != torch.bfloat16:
        raise ValueError("Restore only exact original BF16")
    return nn.Parameter(payload.to(device), requires_grad=False)


def restore(model, plan, role, device):
    before = dict(model.named_parameters())
    if len(model.model.layers) != 32 or not isinstance(model.get_input_embeddings(), PairedParentResidualInput):
        raise ValueError("The loaded object is not the expected physical paired-parent model")
    roots = plan["physical_parent"]
    expected = plan["replacement_coordinates"][role]
    original = Path(roots["path"])
    tracked, preserved, updated = {}, {}, []
    with ExitStack() as stack:
        raw = transfer.readers(stack, original, roots["shards"])
        def get(key):
            value = raw[key].get_tensor(key)
            if value.shape != tuple(expected[key]["dense"]) or value.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected base restoration payload {key}")
            tracked[key] = value
            return value
        if role == ROLES[0]:
            keep_embedding = model.get_input_embeddings()
            keep_ffn = [layer.mlp for layer in model.model.layers]
            for i, layer in enumerate(model.model.layers):
                for side in ("q","k"):
                    prefix = f"model.layers.{i}.self_attn.{side}"
                    if not isinstance(getattr(layer.self_attn,f"{side}_proj"), CompactProjection):
                        raise ValueError("Original physical Q/K module is already dense")
                    setattr(layer.self_attn,f"{side}_proj",dense_linear(get(f"{prefix}_proj.weight"),device))
                    getattr(layer.self_attn,f"{side}_norm").weight = dense_parameter(get(f"{prefix}_norm.weight"),device)
            for key in PROJECTION_CONFIGS.values():
                if hasattr(model.config,key):
                    delattr(model.config,key)
            preserved = {"paired_parent_input_identical": model.get_input_embeddings() is keep_embedding,
                         "unchanged_ffn_objects": sum(layer.mlp is m for layer,m in zip(model.model.layers,keep_ffn,strict=True)),
                         "dense_qk_modules": sum(type(getattr(layer.self_attn,f"{s}_proj")) is nn.Linear
                                                 for layer in model.model.layers for s in ("q","k"))}
            if preserved["dense_qk_modules"] != 64 or preserved["unchanged_ffn_objects"] != 32 or not preserved["paired_parent_input_identical"]:
                raise ValueError("Restored Q/K modules affected an unrelated physical component")
        else:
            keep_qk = [getattr(layer.self_attn, f"{s}_{kind}") for layer in model.model.layers
                       for s in ("q","k") for kind in ("proj","norm")]
            table = get(transfer.EMBED)
            embedding = nn.Embedding(table.shape[0],table.shape[1],padding_idx=model.config.pad_token_id,
                                     device="meta",dtype=torch.bfloat16)
            embedding.weight = dense_parameter(table,device)
            model.set_input_embeddings(embedding.eval())
            for i, layer in enumerate(model.model.layers):
                prefix = f"model.layers.{i}.mlp"
                for side in ("gate","up","down"):
                    key = f"{prefix}.{side}_proj.weight"
                    if key in expected:
                        setattr(layer.mlp,f"{side}_proj",dense_linear(get(key),device))
                        updated.append(i)
            if hasattr(model.config,"intermediate_sizes"):
                delattr(model.config,"intermediate_sizes")
            now_qk = [getattr(layer.self_attn, f"{s}_{kind}") for layer in model.model.layers
                      for s in ("q","k") for kind in ("proj","norm")]
            preserved = {"unchanged_compact_qk_and_norm_objects":sum(a is b for a,b in zip(keep_qk,now_qk,strict=True)),
                         "restored_ffn_layers":sorted(set(updated)), "dense_input_module":type(model.get_input_embeddings()) is nn.Embedding}
            if (preserved["unchanged_compact_qk_and_norm_objects"] != 128
                    or preserved["restored_ffn_layers"] != plan["trimmed_ffn_layers"]):
                raise ValueError("Symmetric restoration affected the inherited Q/K path")
        after = dict(model.named_parameters())
        if set(tracked) != set(expected) or any(not after[key].detach().cpu().equal(value) for key,value in tracked.items()):
            raise ValueError("Exact native source tensor reconstruction failed")
    unaffected = {name for name in before if name not in expected and not
                  (role == ROLES[1] and name.startswith("model.embed_tokens."))}
    if any(before[name] is not after.get(name) for name in unaffected):
        raise ValueError("An excluded parameter object was changed")
    total = sum(p.numel() for p in after.values())
    if total != plan["transient_parameters"][role]:
        raise ValueError("Incorrect exact restored count")
    write_json(REPORT/f"{role}_restoration.json", {"protocol_sha256":sha(LOCK),"role":role,"parameters":total,
               "unchanged_parameter_objects":len(unaffected),"physically_restored_dense_parameter_tensors":len(tracked),
               "component_preservation":preserved,"diagnostic_only":True})
    print("Exact in-memory component restoration",role,total,preserved,flush=True)
    return model


def score(plan, role, gpu):
    from unittest.mock import patch

    write_json(REPORT/f"{role}.json",plan["strictly_reloaded_compact"] |
               {"parameters":plan["transient_parameters"][role],"diagnostic_protocol_sha256":sha(LOCK)})
    old_loader = transfer.load_paired_parent_vocab
    def restored(folder,device):
        return restore(old_loader(folder,device),plan,role,device)

    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(transfer, REPORT=REPORT, WORK=WORK, load_paired_parent_vocab=restored):
        transfer.evaluate(transfer.freeze(),role,device)


def summarise(plan):
    sources = {name:{d:Path(q) for d,q in traces.items()} for name,traces in plan["baseline_afterwards_only"].items()}
    for role in ROLES:
        local = {d:WORK/f"{role}_{d}.json" for d in transfer.DOMAINS}
        if all(p.exists() for p in local.values()):
            sources[role] = local
    if set(sources)=={"dense_parent","transferred_support"} or not all(q.exists() for r in sources.values() for q in r.values()):
        print("Await the original parent/compact and one or more complete diagnostic raw arms.",flush=True)
        return
    result = {}
    rng = np.random.default_rng(panel.SEED)
    for domain in transfer.DOMAINS:
        observed = {role:panel.read(paths[domain]) for role,paths in sources.items()}
        for record in observed.values():
            verify(transfer.LOCK,record["protocol_sha256"])
        indexes = {role:{a["id"]:a for a in value["rows"]} for role,value in observed.items()}
        order = list(indexes["dense_parent"])
        if len(order)!=16 or any(set(rows)!=set(order) for rows in indexes.values()):
            raise ValueError("Misaligned component control prompt IDs")
        rows = {role:[index[i] for i in order] for role,index in indexes.items()}
        draws = rng.integers(0,len(order),(10000,len(order)))
        pairs = {}
        for role in (r for r in ROLES if r in observed):
            pairs[role] = {}
            for base in ("transferred_support","dense_parent"):
                factual = np.array([bool(r["strict"]) for r in rows[role]],float)
                original = np.array([bool(r["strict"]) for r in rows[base]],float)
                delta = factual-original
                pairs[role][base] = {"point_pp":float(100*delta.mean()),
                                     "paired_95_pp":(100*np.quantile(delta[draws].mean(1),[.025,.975])).tolist(),
                                     "gained":[i for i,x in zip(order,delta,strict=True) if x>0],
                                     "lost":[i for i,x in zip(order,delta,strict=True) if x<0]}
        result[domain] = {"per_role":{role:{"n":len(values),"strict":sum(v["strict"] for v in values),
                                          "correct":sum(v["correct"] for v in values),
                                          "eos":sum(v["finish"]=="eos" for v in values)}
                                      for role,values in rows.items()}, "pairs":pairs,
                          "raw_sha256":{str(paths[domain]):sha(paths[domain]) for paths in sources.values()}}
    write_json(REPORT/"comparison.json",{"protocol_sha256":sha(LOCK),"same_exposed_native_panels":result})
    print(result,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("freeze","evaluate","summary"))
    parser.add_argument("--role",choices=ROLES)
    parser.add_argument("--gpu",type=int,choices=(1,2))
    args = parser.parse_args()
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan = freeze()
    print("Frozen native component audit",sha(LOCK),plan["transient_parameters"],flush=True)
    if args.operation == "summary":
        summarise(plan)
    elif args.operation == "evaluate":
        if args.gpu is None or args.role is None:
            parser.error("Specify authorized GPU and exactly one counterfactual")
        with (panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as file:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            score(plan,args.role,args.gpu)


if __name__ == "__main__":
    main()
