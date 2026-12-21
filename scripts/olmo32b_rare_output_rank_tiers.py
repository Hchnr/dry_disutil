"""Allocate one physical 1024-equivalent rare-output budget across two rank tiers."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import olmo32b_rare_output_conditional_basis as flat
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F


base, shared, first, anchors, witnesses = flat.base, flat.shared, flat.first, flat.anchors, flat.witnesses
REPORT = anchors.REPORT / "posterior_rank_tiers_1024_equivalent"
OUT = anchors.OUT / "posterior_rank_tiers_1024_equivalent"
REFERENCE_REPORT = flat.REPORT / flat.ROLES[0]
REFERENCE = flat.OUT / flat.ROLES[0]
ROLES = ("posterior_gain", "exposure_stratified_random")
LOW, HIGH, SHORT, LONG = 6656, 1536, 960, 1088
TAIL, WIDTH, UNIFORM, SEED, STRATA = 8192, 5120, 1024, 743327, 8
LOW_COEFFICIENTS = LOW * SHORT
FACTOR_PARAMS = WIDTH * LONG + LOW_COEFFICIENTS + HIGH * LONG


class TieredReadout(anchors.AnchoredReadout):
    def __init__(self, tensors, rows, parents):
        super().__init__(tensors, rows, parents)
        if (tuple(self.basis.shape) != (LONG, WIDTH) or
                self.coefficients.shape != (LOW_COEFFICIENTS + HIGH * LONG,) or
                tuple(self.ancestors.shape) != (TAIL, 4)):
            raise ValueError("Packed learned factors do not match the sealed two-tier layout")

    def forward(self, hidden):
        dense = F.linear(hidden, self.weight)
        projected = F.linear(hidden, self.basis)
        short = F.linear(projected[..., -SHORT:], self.coefficients[:LOW_COEFFICIENTS].view(LOW, SHORT))
        long = F.linear(projected, self.coefficients[LOW_COEFFICIENTS:].view(HIGH, LONG))
        atoms = dense.index_select(-1, self.ancestors.flatten()).unflatten(-1, self.ancestors.shape)
        anchor = (atoms.float() * self.anchor_gains.float()).sum(-1)
        tail = (torch.cat((short, long), -1).float() + anchor + self.bias.float()).to(dense.dtype)
        return torch.cat((dense, tail), -1).index_select(-1, self.logical_rows)


def freeze(devices):
    prior = base.read(flat.REPORT / "protocol.json")
    source = base.read(REFERENCE / first.accepted.MANIFEST)
    if FACTOR_PARAMS != UNIFORM * (TAIL + WIDTH) or source["physical_parameters"] != 30_802_534_656:
        raise ValueError("Tiers must use the original physical 1024-direction budget")
    refs = {Path(__file__), Path(flat.__file__), Path(anchors.__file__), Path(first.__file__),
            flat.REPORT / "protocol.json", REFERENCE_REPORT / "admission.json",
            REFERENCE / first.accepted.MANIFEST, first.PARENT / first.accepted.MANIFEST,
            first.PARENT / "tokenizer.json", witnesses.PARENT / first.accepted.MANIFEST,
            shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
            first.accepted.GLOBAL / "teacher" / "fresh_c4.jsonl"}
    refs |= {REFERENCE_REPORT / "development" / f"{task}.jsonl" for task in shared.TASKS}
    refs.add(REFERENCE_REPORT / "fresh_c4.jsonl")
    plan = {"devices": list(map(str, devices)), "fit": prior["fit"], "check": prior["check"], "tail": prior["rare_ids"],
            "physical_parameters": source["physical_parameters"], "roles": ROLES, "ranks": [SHORT,LONG],
            "tier_rows": [LOW,HIGH], "factor_parameters": FACTOR_PARAMS, "seed": SEED, "exposure_strata": STRATA,
            "rank_choice": "Retain principal rank 1088. Short rows use the dominant nested 960 directions. Solve "
                           "each least-squares coefficient problem on the effective BF16 basis.",
            "selection": "On earlier natural FIT only, score each row by the equal-domain mean sqrt(teacher posterior)"
                         " weighted squared BF16 output error improvement from rank 960 to rank 1088. Recenter"
                         " each endpoint with the fixed probability-mass bias. Allocate 1536 large ranks by stable"
                         " ordering of that score. Random control matches counts within each of eight exposure strata,"
                         " excluding weighted rows and keeping all other factors and budgets fixed.",
            "development_only": True, "new_real_tokens": 0, "new_synthetic_tokens": 0,
            "source_sha256": {str(p): shared.sha256(p) for p in sorted(refs)}}
    path = REPORT / "protocol.json"
    if path.exists():
        if base.read(path) != plan:
            raise ValueError("Inputs to this frozen two-tier experiment changed")
    else:
        shared.save(path, plan)
    return plan


def refit(white, factor, basis):
    native = basis.float() @ factor
    normal = torch.linalg.cholesky(native @ native.T)
    coefficient = torch.cholesky_solve((white @ native.T).T, normal).T.bfloat16().contiguous()
    error = (white - coefficient.float() @ native).square().sum(1)
    return coefficient, error


def native_responses(model, old, tail, frames, basis, short, long):
    info = {}
    for domain, hidden in frames.items():
        batch = []
        for x in hidden.split(192):
            truth = model.lm_head(x).float()
            z = truth.logsumexp(-1)
            target = truth.index_select(-1, tail)
            dense = F.linear(x, old.weight)
            atom = dense.index_select(-1, old.ancestors.flatten()).unflatten(-1, old.ancestors.shape)
            anchor = (atom.float() * old.anchor_gains.float()).sum(-1)
            feature = F.linear(x,basis)
            low = (F.linear(feature[..., -SHORT:], short).float()+anchor).bfloat16().float()
            high = (F.linear(feature, long).float()+anchor).bfloat16().float()
            batch.append((target, low, high, z))
        info[domain] = tuple(torch.cat(parts) for parts in zip(*batch,strict=True))
    return info


def selection(responses):
    short_bias = first.correction([(y,a,z) for y,a,_,z in responses.values()])[first.ROLES[1]].float()
    long_bias = first.correction([(y,b,z) for y,_,b,z in responses.values()])[first.ROLES[1]].float()
    risks, exposures = [], []
    for y,a,b,z in responses.values():
        post = (y-z[:,None]).exp()
        weights = post.sqrt()
        short_sq = ((a+short_bias).bfloat16().float()-y).square()
        long_sq = ((b+long_bias).bfloat16().float()-y).square()
        risks.append((weights*(short_sq-long_sq)).sum(0)/weights.sum())
        exposures.append(post.mean(0))
    risk = torch.stack(risks).mean(0)
    exposure = torch.stack(exposures).mean(0)
    high = risk.argsort(descending=True, stable=True)[:HIGH]
    marked = torch.zeros(TAIL,dtype=torch.bool,device=risk.device)
    marked[high] = True
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    selected, buckets = [], []
    for block in exposure.argsort(stable=True).chunk(STRATA):
        total = int(marked[block].sum())
        available = block[~marked[block]]
        if len(available) < total:
            # An exposure stratum can be almost entirely selected. Match allocation
            # counts exactly and retain only the forced overlap in that stratum.
            kept = block[marked[block]]
            selected.append(torch.cat((available, kept[torch.randperm(len(kept),generator=rng)[:total-len(available)].to(risk.device)])))
        else:
            selected.append(available[torch.randperm(len(available),generator=rng)[:total].to(risk.device)])
        buckets.append(total)
    random = torch.cat(selected)
    if len(random) != HIGH or random.unique().numel() != HIGH:
        raise ValueError("Invalid exposure-matched rank control")
    return {ROLES[0]:high, ROLES[1]:random}, risk, exposure, buckets


def rehydrate(folder, device):
    with patch.object(anchors,"AnchoredReadout",TieredReadout):
        return witnesses.stored_head(folder,device)


def construct(plan, model, device):
    start = perf_counter()
    old = witnesses.stored_head(witnesses.PARENT,device)
    tail = torch.tensor(plan["tail"],device=device)
    if not old.logical_rows.argsort()[len(old.weight):].equal(tail):
        raise ValueError("The fixed rare output rows or anchor order changed")
    frames,_ = first.capture(model,plan["fit"])
    truth = model.lm_head.weight[tail]
    factor = torch.linalg.cholesky(anchors.metric(frames))
    anchor_weight = (old.weight[old.ancestors].float()*old.anchor_gains.float()[:,:,None]).sum(1)
    white = (truth.float()-anchor_weight) @ factor
    cov = white.T @ white
    _, directions = torch.linalg.eigh((cov+cov.T)*.5)
    basis = torch.linalg.solve_triangular(factor.T.contiguous(),directions[:,-LONG:],upper=True).T.bfloat16().contiguous()
    short, error_short = refit(white,factor,basis[-SHORT:])
    long, error_long = refit(white,factor,basis)
    measured = native_responses(model,old,tail,frames,basis,short,long)
    picked,risk,exposure,buckets = selection(measured)
    z = {domain: values[-1] for domain,values in measured.items()}
    del measured,directions,cov,anchor_weight,factor,white
    parent = base.read(first.PARENT / first.accepted.MANIFEST)
    receipts = {}
    heads = {"old_uniform": witnesses.stored_head(REFERENCE,device)}
    for name, selected in picked.items():
        mask = torch.ones(TAIL,dtype=torch.bool,device=device)
        mask[selected] = False
        small,large = mask.nonzero().flatten(),selected.sort().values
        order = torch.cat((small,large))
        rows = old.logical_rows.clone()
        rows[tail[order]] = torch.arange(len(old.weight), len(rows),device=device)
        parents = old.ancestors[order]
        values = {"lm_head.weight":old.weight, "lm_head.basis":basis,
                  "lm_head.coefficients":torch.cat((short[small].flatten(),long[large].flatten())),
                  "lm_head.anchor_gains":old.anchor_gains[order], "lm_head.bias":torch.zeros_like(old.bias)}
        provisional = TieredReadout(values,rows,parents)
        values["lm_head.bias"] = first.correction(anchors.moments(frames,z,truth[order],provisional))[first.ROLES[1]]
        physical = parent["physical_parameters"] - model.lm_head.weight.numel() + sum(x.numel() for x in values.values())
        if physical != plan["physical_parameters"] or any(x.dtype != torch.bfloat16 or not x.isfinite().all()
                                                          for x in values.values()):
            raise ValueError("The packed factor model does not match the frozen finite BF16 budget")
        with patch.object(first,"OUT",OUT):
            proof = first.export(name,parent,values,torch.cat((rows,parents.flatten())).int(),physical)
        head = heads[name] = rehydrate(OUT/name,device)
        restored = (head.logical_rows[tail]-len(old.weight)).long()
        if (not old.weight.equal(head.weight) or not old.ancestors.equal(head.ancestors[restored]) or
                not old.anchor_gains.equal(head.anchor_gains[restored]) or not head.basis.equal(basis) or
                not head.coefficients.equal(values["lm_head.coefficients"]) or
                not head.bias.equal(values["lm_head.bias"])):
            raise ValueError("Reload did not preserve the exact head tensors and frozen ancestor mapping")
        receipts[name] = {"artifact":proof,"high_ids":tail[large].tolist(),
                          "fit_selected_risk_sum":float(risk[large].sum()),
                          "fit_selected_exposure_sum":float(exposure[large].sum()),
                          "whitened_sse":float(error_short[small].sum()+error_long[large].sum())}
        print("Reloaded exact-budget", name,receipts[name]["fit_selected_risk_sum"],flush=True)
    check,_ = first.capture(model,plan["check"])
    check_metrics = flat.check_complement(model,heads,tail,check,plan["check"])
    shared.save(REPORT/"construction.json",{"protocol_sha256":shared.sha256(REPORT/"protocol.json"),
                                            "fit_causal_inputs":sum(map(len,frames.values())),
                                            "check_causal_inputs":sum(map(len,check.values())),
                                            "exposure_bucket_counts":buckets,"roles":receipts,"check":check_metrics,
                                            "build_seconds":perf_counter()-start})


def score_development(model, role, plan):
    tok = Tokenizer.from_file(str(first.PARENT/"tokenizer.json"))
    original = base.read(shared.REPORT/"protocol.json")
    fresh_plan = base.read(first.accepted.GLOBAL/"protocol.json")["fresh"]
    case = {"mask":base.read(first.PARENT/first.accepted.MANIFEST)["tail_ids"],"fresh":fresh_plan}
    directory = REPORT/role
    generation = first.work.generation_check(model,case)
    shared.save(directory/"generation.json",generation)
    parity = generation["native"] == generation["repeated_without_cache"] and generation["complete_id_count"] == len(tok.get_vocab())
    with patch.object(shared,"REPORT",REPORT),patch.object(first.work,"REPORT",REPORT):
        dev = shared.evaluate(model,tok,original,role,"development")
        first.work.fresh_results(model,case,role)
    fresh = shared.compare(first.accepted.GLOBAL/"teacher"/"fresh_c4.jsonl",directory/"fresh_c4.jsonl")
    eligible = parity and all(v["passes_2pct"] for v in dev.values()) and fresh["paired_ratio_95ci"][1] <= 1.02
    shared.save(directory/"admission.json",{"parity":parity,"development":dev,"fresh":fresh,
                                           "admitted":eligible,"holdout_opened":False})
    comparisons = {task:shared.compare(REFERENCE_REPORT/"development"/f"{task}.jsonl",
                                       directory/"development"/f"{task}.jsonl") for task in shared.TASKS}
    comparisons["fresh_c4"] = shared.compare(REFERENCE_REPORT/"fresh_c4.jsonl",directory/"fresh_c4.jsonl")
    shared.save(directory/"versus_uniform.json",comparisons)
    print(role, "development only", eligible, flush=True)


@torch.inference_mode()
def run(plan, devices):
    with patch.object(first.multi,"ROLE","static_refit"):
        model = first.multi.load_multi(first.PARENT,devices)
    print("Native compact body and original exact full output resident",flush=True)
    with shared.olmo_layer_rope(model):
        if not (REPORT/"construction.json").exists():
            construct(plan,model,devices[0])
        for role in ROLES:
            (REPORT/role).mkdir(exist_ok=True)
            if (REPORT/role/"admission.json").exists():
                continue
            model.set_output_embeddings(rehydrate(OUT/role,devices[0]))
            if sum(x.numel() for x in model.parameters()) != plan["physical_parameters"]:
                raise ValueError("Strict native parameter inventory changed on installation")
            score_development(model,role,plan)
    a,b = (REPORT/role for role in ROLES)
    direct = {task:shared.compare(b/"development"/f"{task}.jsonl",a/"development"/f"{task}.jsonl") for task in shared.TASKS}
    direct["fresh_c4"] = shared.compare(b/"fresh_c4.jsonl",a/"fresh_c4.jsonl")
    shared.save(REPORT/"weighted_vs_random.json",direct)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices",nargs=2,type=int,default=(5,6))
    args = cli.parse_args()
    if set(args.devices) != {5,6}:
        cli.error("This experiment owns GPUs 5 and 6")
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for d in sorted(args.devices):
            lock = stack.enter_context((base.ROOT.parent/f"cuda{d}.lease").open("r+"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices = list(map(lambda d:torch.device(f"cuda:{d}"),args.devices))
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices),devices)
