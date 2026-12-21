"""Grow the qualified Math-forward BF16 artifact by exact native sided Q/K selection."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
import shutil
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.query_compact import query_weights, read_weights
from scripts import olmo31_math_forward_exact_qk as anchor
from scripts.ifeval_run import sha, verify, write_json
from scripts.prepare_olmo31_math_forward_sided_corpus import REPORT, OUT as CORPUS


old, prior, READ = anchor.old, anchor.prior, anchor.READ
WORK = anchor.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ROLE = "math_forward_native_sided_qk"
OUT = WORK / ROLE
CAPS = (.0004, .0007, .001, .002, .003, .006, .01, .02)
SIDE_NAMES = {"q": "compact_query", "k": "compact_key"}
MIN_ADDED = 1_000_000
B8_WIDTH, B8_CACHE = 192, 384


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for key, digest in p["pins"].items():
            verify(Path(key), digest)
        return p
    parent = anchor.freeze()
    shipped = anchor.REPORT / "portable_checkpoint.json"
    base = READ(shipped)
    public = anchor.REPORT / "public_quality.json"
    if not READ(public)["qualified_public"]:
        raise ValueError("The starting point must have passed the native public gate")
    corpus = READ(CORPUS)
    for f, digest in corpus["pins"].items():
        verify(Path(f), digest)
    for key in ("id", "author", "host", "source_sha256"):
        masks = [{r[key] for r in corpus[p] if r.get(key)} for p in ("guide", "fit", "check")]
        used = {r[key] for p in ("guide", "fit", "check") for r in parent[p] if r.get(key)}
        if any(a & used for a in masks) or any(a & b for i, a in enumerate(masks) for b in masks[i + 1:]):
            raise ValueError(f"Corpus leakage by {key}")
    files = (Path(__file__), anchor.LOCK, shipped, public, CORPUS,
             Path("src/drydistill/olmo_fixed_shape_decode.py"), anchor.REPORT / "physical_audit.json")
    plan = parent | {"pins": parent["pins"] | {str(f): sha(f) for f in files},
                     "anchor": base, "guide": corpus["guide"], "fit": corpus["fit"], "check": corpus["check"],
                     "weight_caps": list(CAPS), "b8_shape": [B8_WIDTH, B8_CACHE],
                     "minimum_added_parameters_removed": MIN_ADDED,
                     "design": "Keep the previously qualified parent's selected rows excluded, then decide Q and K "
                               "independently. Candidate supports are completed RoPE pairs on this side only, in "
                               "the verified source model's removed template, gain below 1e-6, with eight fixed "
                               "row norm caps and sixteen-row GEMM alignment. Evaluate both no RMS and one "
                               "analytic diagonal RMS row. On fresh guide hidden states from the qualified body "
                               "screen native B1 prefill and final token, native physical B8 192 prefill genuine "
                               "token positions, and real next-token B8 Flash decode. Exact tier requires retained raw, "
                               "FP32 variance and normalized BF16 all exact. Normalized tier requires retained "
                               "normalization exact. Take largest local budget in each tier, no tuning on FIT "
                               "or independent checks. Up to two arms use original absolute dense language gates."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def erased(keep, device):
    drop = torch.ones(4096, dtype=torch.bool, device=device)
    drop[keep] = False
    return drop


def anchor_bank(model, cfg):
    result = {}
    for s, name in SIDE_NAMES.items():
        for i, entry in enumerate(cfg[name]):
            if entry is None:
                continue
            layer = model.model.layers[i].self_attn
            w, g = (getattr(layer, f"{s}_{name}").weight for name in ("proj", "norm"))
            if entry["rank"] != 0:
                raise ValueError("Expected the accepted zero-compensation source")
            k = torch.tensor(entry["keep"], device=w.device)
            v, gain, keep = query_weights(w, g, erased(k, w.device), 0, 0)
            result.setdefault(i, {})[s] = (v, gain, keep, 0)
    return result


@torch.inference_mode()
def material(model, rows):
    dense = anchor.activations(model, rows)
    tokens = [r["ids"] for r in rows]
    device = model.device
    ids = torch.tensor([seq + [0] * (B8_WIDTH - len(seq)) for seq in tokens], device=device)
    lengths = torch.tensor([len(seq) for seq in tokens], device=device, dtype=torch.int32)
    good = torch.arange(B8_WIDTH, device=device)[None] < lengths[:, None]
    if len(tokens) != 8 or ids.shape != (8, B8_WIDTH):
        raise ValueError("Expected the frozen eight native guide lanes")
    native = {i: [] for i in dense}
    with decoder_layer_rope():
        dec = FixedShapeDecoder(model, batch=8, context=B8_CACHE, max_prompt=B8_WIDTH)
    with ExitStack() as scope:
        for i, layer in enumerate(model.model.layers):
            hook = layer.self_attn.q_proj.register_forward_pre_hook(lambda _, a, i=i: native[i].append(a[0].cpu()))
            scope.callback(hook.remove)
        scores = dec.forward(ids, dec.slots, torch.zeros_like(dec.slots), lengths.long() - 1)
        nxt = scores.argmax(-1).reshape(8, 1)
        dec.forward(nxt, dec.slots, lengths)
    return {i: [(x.to(device), None, "b1_full") for x in xs] +
               [(x[:, -1:].to(device).contiguous(), None, "b1_last") for x in xs] +
               [(native[i][0].to(device), good, "b8_prefill"), (native[i][1].to(device), None, "b8_decode")]
            for i, xs in dense.items()}


def row_support(w, g, allowed, previous, cap):
    eligible = (g.float().abs().view(32, 2, 64).amax(1) < 1e-6) & allowed
    norm = w.float().norm(dim=-1).view(32, 2, 64).amax(1)
    free = eligible & (norm <= cap) & ~previous
    order = torch.argsort(norm.flatten(), stable=True)
    extra = order[free.flatten()[order]]
    extra = extra[:len(extra) // 8 * 8]
    m = previous.clone()
    m.flatten()[extra] = True
    return m.unsqueeze(1).expand(32, 2, 64).reshape(-1)


def bit_diff(a, b, dtype, genuine):
    a, b = (v[genuine] if genuine is not None else v for v in (a, b))
    return int(torch.count_nonzero(a.view(dtype) != b.view(dtype)))


def evaluate(w, g, keep, rank, samples, materialized, eps):
    proj = anchor.project(w, keep, rank, w.device)
    categories = {}
    for (x, genuine, layout), (av, an, at) in zip(samples, materialized, strict=True):
        bv = proj(x)
        bn, bt = anchor.norm(bv, g, eps)
        record = categories.setdefault(layout, [0, 0, 0])
        record[0] += bit_diff(av.index_select(-1, keep), bv.index_select(-1, keep), torch.int16, genuine)
        record[1] += bit_diff(an.index_select(-1, keep), bn.index_select(-1, keep), torch.int16, genuine)
        record[2] += bit_diff(at, bt, torch.int32, genuine)
    return categories


@torch.inference_mode()
def select(model, plan, base):
    config = READ(plan["shape_reference"])
    with anchor.install(model, base):
        activations = material(model, plan["guide"])
    banks = {tier: {i: dict(v) for i, v in base.items()} for tier in ("exact", "normalized")}
    log = {}
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        records = activations.pop(i)
        for s, template in SIDE_NAMES.items():
            row = config[template][i]
            if row is None:
                continue
            pr, nm = (getattr(attn, f"{s}_{k}") for k in ("proj", "norm"))
            w, g, eps = pr.weight, nm.weight, nm.variance_epsilon
            keep = base.get(i, {}).get(s, (None, None, torch.arange(4096, device=w.device), 0))[2]
            already = erased(keep, w.device).view(32, 2, 64).all(1)
            allow = erased(row["keep"], w.device).view(32, 2, 64).all(1)
            pool = {}
            mats = []
            for cap in CAPS:
                remove = row_support(w, g, allow, already, cap)
                if int(remove.sum()) <= 4096 - len(keep):
                    continue
                code = bytes(remove.cpu().numpy())
                if code in pool:
                    continue
                pool[code] = cap
                if not mats:
                    source = base.get(i, {}).get(s)
                    if source:
                        v0, g0, k0, rank0 = source
                        native = anchor.project(v0, k0, rank0, w.device)
                    else:
                        g0, native = g, pr
                    mats = [(z, *anchor.norm(z, g0, eps)) for x, _, _ in records for z in (native(x),)]
                for rank in (0, 1):
                    v, gain, active = query_weights(w, g, remove, rank, 0, diagonal=bool(rank))
                    stats = evaluate(v, gain, active, rank, records, mats, eps)
                    total = tuple(sum(z[j] for z in stats.values()) for j in range(3))
                    log.setdefault(str(i), {}).setdefault(s, []).append({"cap": cap, "rank": rank,
                        "stored_rows": len(v), "additional_rows_removed": len(keep) - len(v), "bit_diffs": stats,
                        "totals": list(total)})
                    for strategy, eligible in (("exact", not any(total)), ("normalized", total[1] == 0)):
                        existing = banks[strategy].get(i, {}).get(s)
                        if eligible and len(v) < (len(existing[0]) if existing else 4096):
                            banks[strategy].setdefault(i, {})[s] = (v, gain, active, rank)
    return banks, log


def export(plan, bank):
    src = Path(plan["source"]["path"])
    partial = OUT.with_name(OUT.name + ".partial")
    partial.mkdir()
    original = read_weights(src)
    tensors = dict(original)
    cfg = READ(src / "config.json")
    touched = {}
    for side, name in SIDE_NAMES.items():
        shape = [None] * len(cfg["layer_types"])
        for i, recipe in bank.items():
            if side not in recipe:
                continue
            w, gain, keep, rank = recipe[side]
            root = f"model.layers.{i}.self_attn.{side}"
            wk, nk = f"{root}_proj.weight", f"{root}_norm.weight"
            if not torch.equal(w[:len(keep)].view(torch.int16), original[wk][keep].view(torch.int16)):
                raise ValueError("A retained Math3.1 coefficient differs")
            tensors[wk], tensors[nk] = w, gain
            shape[i] = {"keep": keep.tolist(), "rank": rank, "diagonal": bool(rank)}
            touched[wk] = {"old_rows": len(original[wk]), "stored_rows": len(w), "active_rows": len(keep), "rank": rank}
            touched[nk] = {"norm_weight": True}
        cfg[name] = shape
    for f in set(plan["source_metadata"]) - {"config.json", "model.safetensors.index.json"}:
        shutil.copyfile(src / f, partial / f)
    write_json(partial / "config.json", cfg)
    save_file(tensors, partial / "model.safetensors", metadata={"format": "pt"})
    with safe_open(partial / "model.safetensors", framework="pt", device="cpu") as disk:
        for key in tensors:
            if not torch.equal(disk.get_tensor(key).view(torch.int16), tensors[key].view(torch.int16)):
                raise ValueError(f"BF16 readback mismatch in {key}")
    count = sum(t.numel() for t in tensors.values())
    cut = anchor.change_size(bank)
    if count != plan["source"]["parameters"] - cut or "lm_head.weight" in touched:
        raise ValueError("Physical coefficient count or output-head identity differs")
    result = {"checkpoint": str(OUT), "physical_parameters": count, "parameters_removed": cut,
              "anchor_parameters_removed": plan["source"]["parameters"] - plan["anchor"]["offline_cold_reload"]["parameters"],
              "model_sha256": sha(partial / "model.safetensors"), "tokenizer_sha256": sha(partial / "tokenizer.json"),
              "protocol_sha256": sha(LOCK), "tensor_changes": touched, "whole_output_head_bit_exact": True}
    write_json(partial / "mapping.json", result | {"checkpoint": "."})
    partial.rename(OUT)
    write_json(REPORT / "physical_audit.json", result)
    return result


@torch.inference_mode()
def qualify(plan, device):
    src = Path(plan["source"]["path"])
    for f, digest in plan["source"]["shards"].items():
        verify(src / f, digest)
    fixed = Path(plan["anchor"]["path"]) / "config.json"
    verify(fixed, plan["anchor"]["regular_single_link_files"]["config.json"]["sha256"])
    model = prior.compression_nll.load_checkpoint(src, device)
    base = anchor_bank(model, READ(fixed))
    banks, log = select(model, plan, base)
    count = anchor.change_size(base)
    print("Sided exact options", {k: anchor.change_size(v) for k, v in banks.items()}, "anchor", count, flush=True)
    sizes, docs = {}, {}
    with old.olmo_layer_rope(model):
        baseline, _ = old.baseline(model, plan["fit"], False)
        for name, recipes in {"anchor": base, **banks}.items():
            cut = anchor.change_size(recipes)
            sizes[name] = cut
            if name != "anchor" and cut - count < MIN_ADDED:
                continue
            with anchor.install(model, recipes):
                values = old.measure(model, plan["fit"], baseline, {}, {}, {})
            stats = old.summaries({name: values}, plan["qualification_bounds"])[name]
            docs[name] = stats
            print("Sided native FIT", name, cut, stats["passed"], stats["domains"], flush=True)
    accepted = [k for k in banks if k in docs and docs[k]["passed"]]
    winner = max(accepted, key=sizes.__getitem__) if accepted else None
    receipt = {"protocol_sha256": sha(LOCK), "models": docs, "size": sizes, "selected_role": winner,
               "admitted_for_independent": bool(winner), "per_side_native_guide": log}
    write_json(REPORT / "qualification.json", receipt)
    if winner is None:
        return receipt, {}
    result = {i: {s: (v.cpu(), g.cpu(), k.cpu(), rank) for s, (v, g, k, rank) in group.items()}
              for i, group in banks[winner].items()}
    return receipt, result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "build", "math", "code", "report"))
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    elif args.stage == "report":
        with patch.multiple(prior, REPORT=REPORT, WORK=WORK, OUT=OUT, LOCK=LOCK, ROLE=ROLE):
            prior.final(plan)
    else:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        device = torch.device("cuda", args.device)
        torch.cuda.set_device(device)
        with (old.archive.base.ROOT.parent / f"cuda{args.device}.lease").open("a") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(prior, "Tokenizer", Tokenizer, create=True), patch.multiple(
                prior, REPORT=REPORT, WORK=WORK, OUT=OUT, LOCK=LOCK, ROLE=ROLE,
            ):
                if args.stage == "build":
                    candidate, bank = qualify(plan, device)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if bank:
                        proof = export(plan, bank)
                        eligible = prior.independent(plan, candidate, proof, device)
                        write_json(REPORT / "admission.json", {"model_sha256": proof["model_sha256"],
                            "qualification_pass": True, "independent_pass": eligible,
                            "physical_parameters": proof["physical_parameters"], "selected_role": candidate["selected_role"]})
                    else:
                        write_json(REPORT / "admission.json", {"qualification_pass": False, "independent_pass": False})
                else:
                    prior.suite(plan, args.stage, device)
