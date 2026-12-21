"""Rank complete Q/K plane exchanges by worst-query responses on fit pages."""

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
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

import olmo7b_grouped_qk_damped_pages as page_source


old, refit = page_source.old, page_source.refit
alg = old.original
REPORT = page_source.REPORT.with_name("page_response_plane_exchange")
WORK = page_source.WORK.with_name(REPORT.name)
OUT = WORK / "rank384_page_response_plane_exchange"
DEPTHS = tuple(range(2, 32, 2)) + (31,)
SIDES = ("q", "k")
ROLES = ("compact_query", "compact_key")
OPTS = 5
MAX_PAIRS = 48
MAX_PER_LAYER = 8
TAIL_CHANGE_CAP = .00010
PAGE_HARM_LIMIT = .25
read, digest, save = old.read, old.digest, old.save


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists():
        plan = read(path)
        if any(digest(Path(p)) != h for p,h in plan["source_sha256"].items()):
            raise ValueError("A frozen plane-response input changed")
        return plan
    prior = page_source.REPORT / "protocol.json"
    plan = read(prior)
    family = (page_source.REPORT, page_source.REPORT.with_name("grouped_qk_side_split"))
    if any((p / "archive_check.json").exists() for p in family):
        raise ValueError("The designated independent pages are no longer sealed")
    pins = (Path(__file__), Path(page_source.__file__), Path(refit.__file__), prior, alg.RECEIPT, alg.LOCK,
            *(p / "outcome.json" for p in family), refit.TEACHER / "model.safetensors.index.json")
    new = plan | {"source_sha256": {str(p): digest(p) for p in pins}, "depths_zero_based": list(DEPTHS),
                  "teacher_files": read(alg.LOCK)["teacher_files"],
                  "plane_option_limit": OPTS, "maximum_exchanges": MAX_PAIRS, "max_per_layer": MAX_PER_LAYER,
                  "worst_page_query_p90_kl_delta": TAIL_CHANGE_CAP, "maximum_page_fraction_harmed": PAGE_HARM_LIMIT,
                  "design": "Inspect up to 512 context tokens and twelve fixed suffix queries per FIT page. Restore one "
                            "fully absent rotary plane and remove one fully present plane in the same Q/K head. "
                            "Proposal candidates use gain-weighted row energy to bound enumeration. Local delta uses "
                            "true native parent compact Q/K as baseline, and dense-original Q/K scaled by the actual "
                            "same parent RMS denominator to restore one plane. Compare per-query KL relative to the "
                            "complete teacher attention at the same hidden input. Preserve both old rank-8 linear "
                            "denominator sketches, transfer the diagonal energy of exchanged rows to the existing "
                            "diagonal row, and measure native expanded logits on the resulting actual weights.",
                  "selection": "Choose at most one option per head under two-domain mean benefit. Protected ranking "
                               "also requires at least 75 percent of FIT pages per domain have nonpositive mean and "
                               "no page's query P90 delta exceeds 0.00010 nat. Compare with the same number of exchanges "
                               "selected by the less conservative mean rule. At most eight exchanges per layer. "
                               "The primary is the protected candidate; it must hit the old native FIT gates and "
                               "an improved C4 mean after excluding the best page. Only that one physical candidate "
                               "may enter the untouched independent and original quality gates."}
    save(path, new)
    return new


def coordinates(index, heads):
    return [(h*128 + r, h*128 + 64 + r) for h,r in zip(heads, index, strict=True)]


def axes_by_weight(parents, original):
    keep = parents.reshape(2, 32, 2, 64)
    live, missing = keep.all(0).all(1), ~keep.any(0).any(1)
    energy = []
    for w, g in original:
        weighted = (w.float().square().sum(-1) * g.float().square()).reshape(32,2,64).sum(1)
        energy.append(weighted)
    product = energy[0] * energy[1]
    drop = product.masked_fill(~live, torch.inf).argsort(dim=-1, stable=True)[:, :OPTS]
    restore = product.masked_fill(~missing, -torch.inf).argsort(dim=-1, descending=True, stable=True)[:, :OPTS]
    options = live.gather(1,drop)[:, :, None] & missing.gather(1,restore)[:, None, :]
    return drop, restore, options


def kl_delta(baseline, full, change, mask):
    baseline = baseline.masked_fill(~mask, -torch.inf)
    target = full.masked_fill(~mask, -torch.inf).softmax(-1)
    return (baseline + change).logsumexp(-1) - baseline.logsumexp(-1) - (target * change).sum(-1)


def preflight(plan):
    fit, check = plan["fit"], plan["check"]
    for key in ("id", "source_sha256", "host"):
        if {r[key] for r in fit if key in r} & {r[key] for r in check if key in r}:
            raise ValueError(f"Overlapping FIT and independent pages: {key}")
    proof = {}
    config = read(old.PARENT / "config.json")
    masks = alg.white.all_masks(config)
    for i in DEPTHS:
        m = masks[i].reshape(2, 32, 2, 64)
        n_live, n_missing = m.all(0).all(1).sum(-1), (~m.any(0).any(1)).sum(-1)
        proof[str(i)] = {"heads_with_a_complete_pair": int(((n_live > 0) & (n_missing > 0)).sum()),
                         "valid_bounded_options": int((n_live.clamp_max(OPTS)*n_missing.clamp_max(OPTS)).sum())}
    rng = torch.Generator().manual_seed(120)
    base, target, update = torch.randn(3, 3, 4, 7, dtype=torch.float64, generator=rng)
    mask = torch.arange(7)[None, :] <= torch.arange(3, 7)[:, None]
    def kl(x):
        x = x.masked_fill(~mask, -torch.inf).log_softmax(-1)
        ref = target.masked_fill(~mask, -torch.inf).log_softmax(-1)
        return (ref.exp() * (ref - x).masked_fill(~mask, 0.)).sum(-1)
    discrepancy = float((kl_delta(base, target, update, mask) - (kl(base + update) - kl(base))).abs().max())
    if discrepancy > 1e-12:
        raise ValueError("Closed-form attention KL difference disagrees with direct KL")
    result = {"protocol_sha256": digest(REPORT / "protocol.json"), "design_structurally_feasible": proof,
              "max_analytic_kl_test_abs_error": discrepancy,
              "fit_counts": dict(Counter(r["domain"] for r in fit)),
              "independent_counts": dict(Counter(r["domain"] for r in check)),
              "independent_host_id_source_overlap": False}
    save(REPORT / "cpu_preflight.json", result)
    print(result, flush=True)


def full_pack(hidden, projection, norm, dense, gains):
    raw = projection(hidden)
    active = norm(raw)
    scale = torch.rsqrt(raw.float().square().mean(-1,keepdim=True)+norm.variance_epsilon)
    dense = F.linear(hidden, dense).float()
    true = (dense * torch.rsqrt(dense.square().mean(-1,keepdim=True)+norm.variance_epsilon) * gains.float()).bfloat16()
    mix = (dense * scale * gains.float()).bfloat16()
    def view(t):
        return t.view(1,hidden.shape[1],32,128).transpose(1,2)
    return view(active), view(true), view(mix)


def local_stats(module, kw, banks, options, positions):
    hidden = kw["hidden_states"]
    normed = [full_pack(hidden, getattr(module, s+"_proj"), getattr(module,s+"_norm"), *w)
              for s,w in zip(SIDES,banks,strict=True)]
    cos,sin = kw["position_embeddings"]
    qk = [apply_rotary_pos_emb(q,k,cos,sin) for q,k in zip(*normed,strict=True)]
    base, full, rest = [(q[0,:,positions].float(), k[0].float()) for q,k in qk]
    factor = 128**-0.5
    logits, target = ((u @ v.mT)*factor for u,v in (base,full))
    drops, adds, valid = options
    def paired(states, indexes):
        q,k = (alg.gathered_halves(p.reshape(32,p.shape[1],2,64),indexes) for p in states)
        return q @ k.transpose(-1,-2)
    delta = (paired(rest,adds)[:,None] - paired(base,drops)[:,:,None])*factor
    horizon = torch.arange(hidden.shape[1],device=hidden.device)[None,:]
    allowed = horizon <= positions[:,None]
    width = getattr(module, "sliding_window", None)
    if width is not None:
        allowed &= horizon > positions[:,None]-width
    allowed = allowed[None,None,None]
    z = kl_delta(logits[:,None,None], target[:,None,None], delta, allowed)
    stats = torch.stack((z.mean(-1),torch.quantile(z,.9,dim=-1)),dim=-1)
    return stats.masked_fill(~valid[...,None],torch.nan).cpu()


@torch.inference_mode()
def replay(plan, model, device):
    config = read(old.PARENT / "config.json")
    teacher = alg.Weights(refit.TEACHER)
    banks, masks = {}, alg.white.all_masks(config)
    opts = {}
    for i in DEPTHS:
        bank = alg.inherited.weight_pairs(teacher,i,device)
        banks[i] = bank
        opts[i] = axes_by_weight(masks[i].to(device),bank)
    del teacher
    docs, handles, active = [], [], {}

    def capture(module, args, kw, i):
        active[i] = local_stats(module,kw,banks[i],opts[i],active["positions"])

    with old.olmo_layer_rope(model):
        try:
            for i in DEPTHS:
                attn = model.model.layers[i].self_attn
                handles.append(attn.register_forward_pre_hook(lambda module,args,kw,d=i: capture(module,args,kw,d),with_kwargs=True))
            for row in plan["fit"]:
                ids = torch.tensor(row["ids"][:512], device=device)[None]
                active = {"positions": torch.linspace(ids.shape[1]//2, ids.shape[1]-1, 12,device=device).long()}
                model.model(input_ids=ids,use_cache=False)
                docs.append(torch.stack([active[i] for i in DEPTHS]))
        finally:
            for handle in handles:
                handle.remove()
    found = torch.stack(docs)
    options = {str(i):[x.cpu().tolist() for x in opts[i]] for i in DEPTHS}
    save_file({"page_query_delta_kl":found}, WORK/"attention_pages.safetensors")
    save(REPORT/"options.json",options)
    return found.numpy(),opts,banks


def select(plan, score, opts):
    ids = [[i for i,r in enumerate(plan["fit"]) if r["domain"]==dom] for dom in old.DOMAINS]
    variants = {"protected":[],"mean":[]}
    for di,i in enumerate(DEPTHS):
        dropped, restored, okay = [x.cpu().numpy() for x in opts[i]]
        for head in range(32):
            entries = []
            for m,n in zip(*np.where(okay[head]),strict=True):
                mean = [float(score[ix,di,head,m,n,0].mean()) for ix in ids]
                tails = [float(score[ix,di,head,m,n,1].max()) for ix in ids]
                fraction = [float((score[ix,di,head,m,n,0] > 0).mean()) for ix in ids]
                if max(mean) < -1e-7:
                    entry = {"depth":i,"head":head,"removed":int(dropped[head,m]),"restored":int(restored[head,n]),
                             "mean_by_domain":mean,"worst_page_query_p90_by_domain":tails,"harmful_page_fraction":fraction}
                    entries.append(entry)
            if entries:
                variants["mean"].append(min(entries,key=lambda r:(max(r["mean_by_domain"]),r["removed"],r["restored"])))
            safe = [r for r in entries if max(r["worst_page_query_p90_by_domain"])<=TAIL_CHANGE_CAP and
                    max(r["harmful_page_fraction"])<=PAGE_HARM_LIMIT]
            if safe:
                variants["protected"].append(min(safe,key=lambda r:(max(r["mean_by_domain"]),
                    max(r["worst_page_query_p90_by_domain"]),r["removed"],r["restored"])))
    counts = {k:len(v) for k,v in variants.items()}
    caps = {}
    for name, values in variants.items():
        counters = Counter()
        picked = []
        for row in sorted(values,key=lambda r:(max(r["mean_by_domain"]),r["depth"],r["head"])):
            if counters[row["depth"]]<MAX_PER_LAYER:
                counters[row["depth"]]+=1
                picked.append(row)
        caps[name] = picked
    count = min(MAX_PAIRS,*(len(x) for x in caps.values())) or min(MAX_PAIRS,len(caps["mean"]))
    return {k:v[:count] for k,v in caps.items()},counts


def physical(model, banks, rows):
    by_group = {}
    for i in sorted({r["depth"] for r in rows}):
        layer = model.model.layers[i].self_attn
        changes = [r for r in rows if r["depth"]==i]
        group = {}
        for side,(dense,gains) in zip(SIDES,banks[i],strict=True):
            proj = getattr(layer,side+"_proj")
            before = proj.keep.to(dense.device)
            if not torch.equal(dense[before].view(torch.int16),proj.weight[:-9].view(torch.int16)):
                raise ValueError("Parent active projections differ from authorized source axes")
            removed,restored = (torch.tensor([y for x in coordinates([r[label] for r in changes],[r["head"] for r in changes])
                                              for y in x],device=dense.device) for label in ("removed","restored"))
            active = torch.cat((before[~torch.isin(before,removed)],restored)).sort().values
            if len(active)!=len(before) or not torch.isin(removed,before).all() or torch.isin(restored,before).any():
                raise ValueError("Expected entirely live/entirely absent same-head plane swaps")
            if not torch.equal(torch.bincount(before//128, minlength=32), torch.bincount(active//128, minlength=32)):
                raise ValueError("A complete plane exchange changed a head budget")
            base_diag = proj.weight[-1].float().square()
            raw_diag = base_diag + dense[removed].float().square().sum(0) - dense[restored].float().square().sum(0)
            err = float(raw_diag.clamp_max(0).abs().sum()/base_diag.sum().clamp_min(1e-18))
            tail = torch.cat((proj.weight[-9:-1],raw_diag.clamp_min(0).sqrt().bfloat16()[None]))
            weight = torch.cat((dense[active],tail))
            gamma = gains.new_zeros(len(gains)).index_copy_(-1,active,gains[active])
            group[side] = {"weight":weight,"gain":gamma,"keep":active,"diagonal_clipped_over_parent":err}
        by_group[i] = group
    return by_group


@contextmanager
def install(model, groups):
    with ExitStack() as stack:
        for i, side_info in groups.items():
            layer = model.model.layers[i].self_attn
            for side,r in side_info.items():
                p,norm = getattr(layer,side+"_proj"),getattr(layer,side+"_norm")
                keep = set(r["keep"].tolist())
                stack.enter_context(patch.multiple(p,weight=torch.nn.Parameter(r["weight"],requires_grad=False),keep=r["keep"],
                                                   energy_slot=next(k for k in range(p.out_features) if k not in keep)))
                stack.enter_context(patch.object(norm,"weight",torch.nn.Parameter(r["gain"],requires_grad=False)))
        yield


@torch.inference_mode()
def fit(plan, device):
    alg.inherited.must_verify(refit.TEACHER, plan["teacher_files"])
    alg.inherited.must_verify(old.PARENT, plan["parent_files"])
    model = old.load_paired_parent_vocab(old.PARENT,device)
    measured, opts, bank = replay(plan,model,device)
    selected,counts = select(plan,measured,opts)
    packages = {k:physical(model,bank,rows) for k,rows in selected.items() if rows}
    results = {}
    with old.olmo_layer_rope(model):
        base,_ = old.baseline(model,plan["fit"],False)
        for role,g in packages.items():
            with install(model,g):
                measured = old.measure(model,plan["fit"],base,{},{},{})
            result = page_source.robust_page_score(page_source.prior.score_rows(measured,plan),plan)
            results[role] = result
            print("Page exchange native FIT",role,len(selected[role]),result["fit_guard_pass"],result["domains"], flush=True)
    winner = results.get("protected",{}).get("fit_guard_pass",False)
    chosen = "protected" if "protected" in packages else "mean"
    record = {"protocol_sha256":digest(REPORT/"protocol.json"),"local_sha256":digest(WORK/"attention_pages.safetensors"),
              "eligible_heads":counts,"selected":selected,"native_fit":results,
              "admissible_protected":winner,"research_arm":chosen if packages else None}
    save(REPORT/"fit_selection.json",record)
    patches = {i:{s:{n:(v.cpu() if isinstance(v,torch.Tensor) else v) for n,v in r.items()} for s,r in d.items()}
               for i,d in packages.get(chosen,{}).items()}
    return winner, patches


def export(plan, changes):
    partial = OUT.with_name(OUT.name+".partial")
    partial.mkdir()
    file = old.PARENT/"model.safetensors"
    if digest(file)!=plan["parent_files"][file.name]:
        raise ValueError("The existing parent BF16 payload changed")
    initial = load_file(file)
    state = dict(initial)
    cfg = read(old.PARENT/"config.json")
    modified = {}
    for i,sides in changes.items():
        for role,side in zip(ROLES,SIDES,strict=True):
            r = sides[side]
            proj,norm = [f"model.layers.{i}.self_attn.{side}_{n}.weight" for n in ("proj","norm")]
            if initial[proj].shape!=r["weight"].shape or not torch.equal(initial[proj][-9:-1].view(torch.int16),r["weight"][-9:-1].view(torch.int16)):
                raise ValueError("Live-row count or original eight denominator rows changed")
            cfg[role][i]["keep"] = r["keep"].tolist()
            state[proj],state[norm] = r["weight"],r["gain"]
            modified[proj] = {"gain":norm,"diagonal_clipped_over_parent":r["diagonal_clipped_over_parent"]}
    save_file(state,partial/file.name,metadata={"format":"pt"})
    save(partial/"config.json",cfg)
    for f in old.PARENT.iterdir():
        if f.is_file() and f.name not in (file.name,"config.json"):
            (partial/f.name).hardlink_to(f)
    with safe_open(partial/file.name,framework="pt",device="cpu") as stored:
        for k,w in state.items():
            actual = stored.get_tensor(k)
            if not torch.equal(actual.view(torch.int16),w.view(torch.int16)):
                raise ValueError(f"Physical native checkpoint readback failed: {k}")
    hashes = {f.name:digest(f) for f in partial.iterdir() if f.is_file()}
    partial.rename(OUT)
    result = {"candidate":str(OUT),"parameters":plan["parameters"],"body_parameters":sum(w.numel() for w in state.values()),
              "changed_projections":modified,"files":hashes,"fit_sha256":digest(REPORT/"fit_selection.json")}
    save(REPORT/"physical_audit.json",result)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","preflight","run"))
    cli.add_argument("--device",type=int,choices=(4,5),default=4)
    args=cli.parse_args()
    plan=freeze()
    if args.stage=="freeze":
        return
    if args.stage=="preflight":
        preflight(plan)
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda",args.device)
    torch.cuda.set_device(device)
    lease=old.archive.base.ROOT.parent/f"cuda{args.device}.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (REPORT/"outcome.json").exists():
            return
        passed, changes=fit(plan,device)
        gc.collect()
        torch.cuda.empty_cache()
        audit=export(plan,changes) if changes else None
        with patch.multiple(refit,REPORT=REPORT,OUT=OUT):
            eligible=passed and refit.check(plan,device,audit)
        save(REPORT/"outcome.json",{"native_fit_pass":passed,"archive_pass":eligible,"physical_export":audit is not None,
                                    "original_gates_open":eligible,"parameters":plan["parameters"]})


if __name__=="__main__":
    main()
