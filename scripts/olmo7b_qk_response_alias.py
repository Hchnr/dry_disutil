"""Recover omitted RoPE-plane responses from retained normalized axes at equal parameter count."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

import olmo7b_page_response_plane_exchange as exchange

old, alg = exchange.old, exchange.alg
REPORT = exchange.REPORT.with_name("qk_response_alias")
WORK = exchange.WORK.with_name(REPORT.name)
OUT = WORK / "rank384_qk_response_alias"
DEPTHS = (4, 8, 12, 16, 20, 24, 28, 30, 31)
OPTIONS, CAP, PER_LAYER = 5, 24, 4
DOSE, COEFFICIENT_LIMIT, SOURCE_GAIN_FLOOR = .5, 2., .001
SIDES = ("q", "k")
read, save, digest = exchange.read, exchange.save, exchange.digest


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    file = REPORT / "protocol.json"
    if file.exists():
        result = read(file)
        for p, h in result["pins"].items():
            if digest(Path(p)) != h:
                raise ValueError(f"Frozen input changed: {p}")
        return result
    prior = exchange.freeze()
    if (exchange.REPORT / "archive_check.json").exists():
        raise ValueError("The previous independent set was opened")
    files = (Path(__file__), Path(exchange.__file__), exchange.REPORT / "protocol.json",
             exchange.REPORT / "native_fit_stage.json", alg.RECEIPT, alg.LOCK)
    result = {k: prior[k] for k in ("fit", "parent_files", "teacher_files", "fit_bounds",
                                    "min_c4_mean_gain", "parameters", "seed")}
    result |= {"pins": {str(f): digest(f) for f in files}, "depths": list(DEPTHS), "dose": DOSE,
               "coefficient_limit": COEFFICIENT_LIMIT, "candidate_planes_per_head": OPTIONS,
               "maximum_planes": CAP, "plane_cap_per_layer": PER_LAYER,
               "design": "The parent active BF16 projections and RMS denominator remain in place. Each absent "
                         "complete RoPE plane can gain four residual coordinates derived from the native normalized "
                         "values of existing axes in its head. Weight cosine fixes the retained donor for each "
                         "target. A clamped BF16 coefficient is saved in the existing target gain slot. "
                         "No norm energy carrier may be an alias destination. The native norm output restores "
                         "the missing coordinates before the original RoPE. This preserves tensor shapes and "
                         "parameter count. Target/source map adds integer metadata only.",
               "selection": "Use all previously frozen FIT pages, up to 512 tokens and twelve queries per page. "
                            "Each plane ranks by the actual BF16 local conditional change from post-norm aliases. "
                            "Require improvement in both domains. Protected selection further requires the same "
                            "page-fraction and worst-query p90 bounds as the frozen exchange. Match the average-only "
                            "control by budget. Score the actual resulting model on all FIT pages using the old full "
                            "native language limits. This task does not open independent or original quality gates.",
               "local_p90_cap": exchange.TAIL_CHANGE_CAP, "local_harm_share": exchange.PAGE_HARM_LIMIT}
    save(file, result)
    return result


def donors(weight, gain, active):
    w = weight.float().reshape(32, 128, -1)
    g = gain.float().reshape(32, 128)
    lengths = w.norm(dim=-1)
    unit = w / lengths.clamp_min(1e-18)[..., None]
    p = unit @ unit.mT
    allowed = active & (g.abs() >= SOURCE_GAIN_FLOOR)
    choice = p.abs().masked_fill(~allowed[:, None], -1).argmax(-1)
    rho = p.gather(2, choice[..., None]).squeeze(-1)
    source_power = lengths.gather(1, choice)
    source_gain = g.gather(1, choice)
    raw = rho * lengths / source_power.clamp_min(1e-18) * g
    factor = (DOSE * raw / source_gain.where(source_gain.abs() >= SOURCE_GAIN_FLOOR, 1.)).clamp(
        -COEFFICIENT_LIMIT, COEFFICIENT_LIMIT).bfloat16()
    strength = (raw * lengths * rho).abs() * allowed.any(-1)[:, None]
    return choice, factor, strength


def proposals(layer, masks, banks):
    masks = masks.reshape(2, 32, 128)
    possible = ~masks.any(0).reshape(32, 2, 64).any(1)
    donors_by_side = [donors(w, gain, m) for (w, gain), m in zip(banks, masks, strict=True)]
    strengths = [s.reshape(32, 2, 64).sum(1) for _, _, s in donors_by_side]
    priority = strengths[0] * strengths[1]
    for side in SIDES:
        h, axis = divmod(getattr(layer, side + "_proj").energy_slot, 128)
        possible[h, axis % 64] = False
    possible &= priority > 0
    targets = priority.masked_fill(~possible, -torch.inf).argsort(dim=-1, descending=True, stable=True)[:, :OPTIONS]
    destination = torch.stack((targets, targets + 64), dim=-1)
    indexed = destination.reshape(32, -1)
    values = tuple((source.gather(1, indexed).reshape(32, OPTIONS, 2),
                    scale.gather(1, indexed).reshape(32, OPTIONS, 2)) for source, scale, _ in donors_by_side)
    return destination, possible.gather(1, targets), values


def stable_kl(base, teacher, change, allowed):
    b = base.masked_fill(~allowed, -torch.inf)
    p = teacher.masked_fill(~allowed, -torch.inf).softmax(-1)
    small = change.abs().amax(-1) < 5.
    fine = (b.softmax(-1) * change.clamp(-5., 5.).expm1()).sum(-1).log1p()
    large = (b + change).logsumexp(-1) - b.logsumexp(-1)
    return torch.where(small, fine, large) - (p * change).sum(-1)


def attention_measure(module, kw, bank, options, positions):
    hidden = kw["hidden_states"]
    cos, sin = kw["position_embeddings"]
    norms = [exchange.full_pack(hidden, getattr(module, side + "_proj"), getattr(module, side + "_norm"), *w)
             for side, w in zip(SIDES, bank, strict=True)]
    q0,k0 = apply_rotary_pos_emb(norms[0][0], norms[1][0], cos, sin)
    q1,k1 = apply_rotary_pos_emb(norms[0][1], norms[1][1], cos, sin)
    target, valid, sides = options
    def rows(active, side):
        indexes, scale = side
        length = active.shape[2]
        ids = indexes.transpose(0, 1)[:, :, None].expand(-1, -1, length, -1)
        dest = target.transpose(0, 1)[:, :, None].expand_as(ids)
        sampled = active.expand(OPTIONS, -1, -1, -1).gather(-1, ids)
        values = (sampled.float() * scale.transpose(0, 1)[:, :, None].float()).bfloat16()
        return active.new_zeros((OPTIONS, 32, length, 128)).scatter_(-1, dest, values)
    qr, kr = apply_rotary_pos_emb(rows(norms[0][0], sides[0]), rows(norms[1][0], sides[1]), cos, sin)
    rate = module.scaling
    base = (q0[:, :, positions].float() @ k0.float().mT) * rate
    full = (q1[:, :, positions].float() @ k1.float().mT) * rate
    delta = (qr[:, :, positions].float() @ kr.float().mT) * rate
    horizon = torch.arange(hidden.shape[1], device=hidden.device)[None]
    mask = horizon <= positions[:, None]
    width = getattr(module, "sliding_window", None)
    if width is not None:
        mask &= horizon > positions[:, None] - width
    z = stable_kl(base, full, delta, mask)
    stat = torch.stack((z.mean(-1), torch.quantile(z, .9, dim=-1)), dim=-1).transpose(0, 1)
    return stat.masked_fill(~valid[..., None], torch.nan).cpu()


@torch.inference_mode()
def replay(plan, model, device):
    teacher = alg.Weights(exchange.refit.TEACHER)
    masks = alg.white.all_masks(read(old.PARENT / "config.json"))
    banks = {i: alg.inherited.weight_pairs(teacher, i, device) for i in DEPTHS}
    options = {i:proposals(model.model.layers[i].self_attn, masks[i].to(device), banks[i]) for i in DEPTHS}
    state, snapshots = {}, []
    def hook(module, _, kw, depth):
        state[depth] = attention_measure(module, kw, banks[depth], options[depth], state["positions"])
    with ExitStack() as stack, old.olmo_layer_rope(model):
        for i in DEPTHS:
            attention = model.model.layers[i].self_attn
            h = attention.register_forward_pre_hook(lambda m, a, kw, i=i: hook(m, a, kw, i), with_kwargs=True)
            stack.callback(h.remove)
        for row in plan["fit"]:
            ids = torch.tensor(row["ids"][:512], device=device)[None]
            state["positions"] = torch.linspace(ids.shape[1]//2, ids.shape[1]-1, 12, device=device).long()
            model.model(input_ids=ids, use_cache=False)
            snapshots.append(torch.stack([state[i] for i in DEPTHS]))
    score = torch.stack(snapshots)
    save_file({"page_query_delta_kl": score}, WORK/"attention_pages.safetensors")
    return score.numpy(), options


def select(plan, scores, options):
    domains = [[i for i, r in enumerate(plan["fit"]) if r["domain"] == d] for d in old.DOMAINS]
    by_rule = {"mean": [], "protected": []}
    numbers = Counter()
    for di, depth in enumerate(DEPTHS):
        dest, valid, donors_by_side = options[depth]
        for h in range(32):
            rows = []
            for j in valid[h].nonzero().flatten().tolist():
                numbers["valid"] += 1
                mean = [float(scores[ix,di,h,j,0].mean()) for ix in domains]
                if max(mean) >= -1e-7:
                    continue
                tail = [float(scores[ix,di,h,j,1].max()) for ix in domains]
                harmful = [float((scores[ix,di,h,j,0] > 0).mean()) for ix in domains]
                numbers["two_domain_mean"] += 1
                safe_tail, safe_pages = max(tail) <= plan["local_p90_cap"], max(harmful) <= plan["local_harm_share"]
                numbers["mean_and_tail"] += int(safe_tail)
                numbers["mean_and_page_fraction"] += int(safe_pages)
                numbers["protected"] += int(safe_tail and safe_pages)
                aliases = {side: {"source": [128*h+i for i in src[h,j].tolist()],
                                  "destination": [128*h+i for i in dest[h,j].tolist()],
                                  "coefficient": scale[h,j].tolist()}
                           for side,(src,scale) in zip(SIDES,donors_by_side,strict=True)}
                rows.append({"depth": depth, "head": h, "plane": int(dest[h,j,0]), "mean":mean,
                             "worst_page_query_p90":tail, "harmful_page_fraction":harmful,
                             "safe":safe_tail and safe_pages, "aliases":aliases})
            for rule in by_rule:
                viable = [r for r in rows if rule == "mean" or r["safe"]]
                if viable:
                    by_rule[rule].append(min(viable,key=lambda e: (max(e["mean"]), e["plane"])))
    for role, rows in by_rule.items():
        layer_counts = Counter()
        chosen = []
        for r in sorted(rows,key=lambda e:(max(e["mean"]),e["depth"],e["head"],e["plane"])):
            if layer_counts[r["depth"]] < PER_LAYER:
                chosen.append(r)
                layer_counts[r["depth"]] += 1
        by_rule[role] = chosen[:CAP]
    if by_rule["protected"]:
        by_rule["mean"] = by_rule["mean"][:len(by_rule["protected"])]
    return by_rule, dict(numbers)


def alias_rows(rows):
    grouped = {}
    for r in rows:
        group = grouped.setdefault(r["depth"], {side:{"source": [], "destination": [], "coefficient": []} for side in SIDES})
        for side, target in r["aliases"].items():
            for key, values in target.items():
                group[side][key].extend(values)
    return grouped


def restore(norm, source, destination):
    def hook(module, _, result):
        values = (result.index_select(-1, source).float() * module.weight[destination].float()).to(result.dtype)
        return result.index_copy_(-1, destination, values)
    return norm.register_forward_hook(hook)


@contextmanager
def install(model, rows):
    with ExitStack() as stack:
        for i, group in alias_rows(rows).items():
            layer = model.model.layers[i].self_attn
            for side, data in group.items():
                norm = getattr(layer, side+"_norm")
                dtype,device = norm.weight.dtype,norm.weight.device
                source = torch.tensor(data["source"], device=device)
                dest = torch.tensor(data["destination"], device=device)
                if torch.count_nonzero(norm.weight[dest]):
                    raise ValueError("Alias destinations must have zero parent gain")
                coeff = torch.tensor(data["coefficient"], dtype=dtype, device=device)
                gain = norm.weight.detach().clone().index_copy_(-1, dest, coeff)
                stack.enter_context(patch.object(norm, "weight", torch.nn.Parameter(gain, requires_grad=False)))
                h = restore(norm, source, dest)
                stack.callback(h.remove)
        yield


def export(plan, rows):
    source, draft = old.PARENT, OUT.with_name(OUT.name+".partial")
    draft.mkdir()
    st = load_file(source/"model.safetensors")
    keys = {}
    for i, sides in alias_rows(rows).items():
        for side, data in sides.items():
            key = f"model.layers.{i}.self_attn.{side}_norm.weight"
            dest = torch.tensor(data["destination"])
            if torch.count_nonzero(st[key][dest]):
                raise ValueError("Native target no longer has zero gain")
            st[key] = st[key].index_copy(-1,dest,torch.tensor(data["coefficient"], dtype=torch.bfloat16))
            keys[key] = {k:v for k,v in data.items() if k!="coefficient"}
    save_file(st, draft/"model.safetensors", metadata={"format":"pt"})
    save(draft/"qk_response_aliases.json", keys)
    for f in source.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            (draft/f.name).hardlink_to(f)
    with safe_open(draft/"model.safetensors", framework="pt") as check:
        for k, v in st.items():
            if not torch.equal(v.view(torch.int16), check.get_tensor(k).view(torch.int16)):
                raise ValueError(f"Native BF16 readback failed: {k}")
    draft.rename(OUT)
    audit = {"path":str(OUT),"parameters":plan["parameters"],"changed_norms":len(keys),
             "n_alias_coordinates":sum(len(v["source"]) for v in keys.values()),
             "integer_map_bytes":(OUT/"qk_response_aliases.json").stat().st_size,
             "model_sha256":digest(OUT/"model.safetensors")}
    save(REPORT/"physical_audit.json",audit)


def load_response_alias(path, device):
    """Load the physical alias map and recover omitted directions after native Q/K RMSNorm."""
    checkpoint = Path(path)
    model = old.load_paired_parent_vocab(checkpoint, device)
    for key, mapping in read(checkpoint/"qk_response_aliases.json").items():
        norm = model.get_submodule(key.removesuffix(".weight"))
        source = torch.tensor(mapping["source"], device=device)
        destination = torch.tensor(mapping["destination"], device=device)
        restore(norm, source, destination)
    return model


@torch.inference_mode()
def fit(plan, device):
    alg.inherited.must_verify(old.PARENT, plan["parent_files"])
    alg.inherited.must_verify(exchange.refit.TEACHER, plan["teacher_files"])
    model = old.load_paired_parent_vocab(old.PARENT, device)
    score, options = replay(plan, model, device)
    choices, counts = select(plan,score,options)
    results = {}
    with old.olmo_layer_rope(model):
        base,_ = old.baseline(model,plan["fit"],False)
        for name, rows in choices.items():
            if rows:
                with install(model,rows):
                    values = old.measure(model,plan["fit"],base,{},{},{})
                result = exchange.page_source.robust_page_score(exchange.page_source.prior.score_rows(values,plan),plan)
                results[name] = result
                print("Native alias FIT",name,len(rows),result["fit_guard_pass"],result["domains"],flush=True)
    chosen = "protected" if choices["protected"] else "mean"
    passed = results.get("protected",{}).get("fit_guard_pass",False)
    save(REPORT/"fit_selection.json",{"protocol_sha256":digest(REPORT/"protocol.json"), "counts":counts,
         "selection":choices,"native_fit":results,"admitted":passed,"written_role":chosen if choices[chosen] else None,
         "raw_sha256":digest(WORK/"attention_pages.safetensors")})
    return passed, choices[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit"))
    parser.add_argument("--device", type=int, choices=(6,7), default=6)
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    with (old.archive.base.ROOT.parent/f"cuda{args.device}.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        passed, chosen = fit(plan,device)
        gc.collect()
        torch.cuda.empty_cache()
        if chosen:
            export(plan,chosen)
        save(REPORT/"outcome.json",{"native_fit_pass":passed,"physical_export":bool(chosen),
                                    "independent_train":"sealed","original_gates":"sealed"})


if __name__=="__main__":
    main()
