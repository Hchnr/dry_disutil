"""Share restored vocabulary rows at rank448 and spend the saved coefficient slots."""

import argparse
import csv
import gc
import math
import shutil
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_asymmetric_vocabulary import (
    ARM as CONTROL, FISHER, OLMO, PCA, REPORT as ASYMMETRIC, fresh_c4, physical,
)
from score_qwen15b_ffn_layer2_factorial import fixed_inputs
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows, formal
from score_qwen15b_rank512_fisher import ARM as STRONG512, check_files, install_link
from score_qwen15b_rank512_target_pca import (
    CAUSAL, EXACT, EXCHANGE, PRIOR, ROWS, SIZE, TEACHER, WINDOW, old_training,
)
from score_qwen15b_vocab_subspace import ASSETS, EMBED, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = PRIOR.parent / "qwen15b_retied_output_tail"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_retied_output_tail")
ARM = "rank448_retied_exact_tail"
RADIUS = PRIOR.parent / "olmo3_vocab_tail_radius"
RANK, WIDTH, OLD_EXACT, RETIED = 448, 1536, 1200, 1694
CONTROL_PARAMETERS = 1505051648
PARAMETERS = 1505051520


def freeze(args):
    asym = read(ASYMMETRIC / "plan.json")
    fisher = read(FISHER / "plan.json")
    pca = read(PCA / "plan.json")
    web, causal = (read(path / "plan.json") for path in (EXCHANGE, CAUSAL))
    out = Path(asym["work"]) / CONTROL
    start = Path(asym["control_path"])
    vocab = Tokenizer.from_file(str(out / "tokenizer.json"))
    training = old_training(web, vocab)
    for label, docs in training.items():
        if token_hash(docs) != asym["training_only"][label]["token_sha256"]:
            raise ValueError("The original train-only asymmetric ranking inputs changed")
    history = fisher["fresh_c4"]["records"] + asym["fresh_c4"]["records"] + read(RADIUS / "plan.json")["fresh"]["records"]
    blind, windows = fresh_c4({**fisher, "fresh_c4": {"records": history}}, pca, web, causal, vocab)
    for record in blind["records"]:
        record["id"] = record["id"].replace("asymmetric", "retied")
    windows = [(name.replace("asymmetric", "retied"), tokens) for name, tokens in windows]
    refs = [Path(__file__), *[path / "plan.json" for path in (PRIOR, PCA, FISHER, ASYMMETRIC, CAUSAL, EXCHANGE, OLMO, RADIUS)],
            ASYMMETRIC / "construction.json", ASYMMETRIC / "selected_output_rows.csv",
            ASYMMETRIC / "fresh_and_languages/per_document.csv", EXACT / "construction.json",
            Path("scripts/score_qwen15b_asymmetric_vocabulary.py"), Path("scripts/score_qwen15b_multilingual_ffn.py"),
            Path("scripts/report_query_frontier.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
            Path("src/drydistill/qwen_vocab_asymmetric.py"), Path("src/drydistill/eval_score.py")]
    return {**{key: asym[key] for key in ("source", "source_sha256", "teacher_parameters", "exact_prototypes",
                "exact_prototypes_files", "weights_for_domain", "training_only", "factorial_inputs", "comparison_cache")},
            "original_rank512_raw_scores": fisher["original_rank512_raw_scores"],
            "device": args.device, "work": str(args.work), "fresh_c4": blind, "scoring": SETTINGS,
            "parameters": {ARM: PARAMETERS, CONTROL: CONTROL_PARAMETERS}, "control_path": str(out),
            "control_files": read(ASYMMETRIC / "construction.json")["files"][CONTROL],
            "ranking_hidden_checkpoint": str(start), "ranking_hidden_files": asym["control_files"],
            "reallocation": {"rank": RANK, "old_output_only_exact_rows": OLD_EXACT, "shared_exact_rows": RETIED,
                "additional_exact_rows": RETIED-OLD_EXACT, "remaining_low_rank_rows": ROWS-RETIED,
                "anchor_budget_delta": PARAMETERS-CONTROL_PARAMETERS,
                "ranking": "Replay the registered asymmetric single-row full-softmax KL/NLL .75/.25 objective, "
                           "same (Fisher state, rank448 reference, document weights and stable ID ordering). "
                           "Prove first 1200 equal prior chosen set before extending to largest 1694.",
                "allocation": "Drop reduced factor rows for every restored token and append its original BF16 vector "
                              "to the existing shared dense dictionary. Keep other basis/rows exactly unchanged.",
                "new_calibration_positions": 0, "replayed_context_positions": 7168, "changed_ffn_parameters": 0},
            "gates": {"fresh_c4_teacher_upper_max_pct": 2, "fresh_c4_paired_old_asymmetric_ci_upper_pct_lt": 0,
                      "each_six_teacher_upper_max_pct": 2, "only_then_original_utility": True},
            "references": {str(p): sha256(p) for p in refs}}, training, windows


@torch.inference_mode()
def select(args, plan, training, previous):
    source = Path(plan["source"])
    exact = Path(plan["exact_prototypes"])
    check_files(source, plan["source_sha256"])
    check_files(exact, plan["exact_prototypes_files"])
    device = args.device
    anchor = Path(plan["ranking_hidden_checkpoint"])
    check_files(anchor, plan["ranking_hidden_files"])
    install_link(args.work / STRONG512, anchor)
    model = model_for(args, STRONG512)
    head = model.lm_head
    info = read(anchor / "mapping.json")
    if (info["subspace_original_physical_ids"] != previous["subspace_original_physical_ids"]
            or info["tail_to_prototype"] != previous["tail_to_prototype"]):
        raise ValueError("Original low-row correspondence changed")
    rows = torch.tensor(info["subspace_original_physical_ids"], device=device)
    proto = torch.tensor(read(exact / "mapping.json")["tail_to_prototype"], device=device)
    first = torch.full((int(proto.max())+1,), SIZE, device=device, dtype=torch.long)
    first.scatter_reduce_(0, proto, torch.arange(SIZE, device=device), reduce="amin")
    first = first[rows]
    with safe_open(source / "model.safetensors", framework="pt") as file:
        teacher = file.get_tensor(EMBED).to(device)
    with safe_open(exact / "model.safetensors", framework="pt") as file:
        prototypes = file.get_slice(EMBED)[:].index_select(0, rows.cpu()).to(device)
    if not teacher[first].view(torch.int16).equal(prototypes.view(torch.int16)):
        raise ValueError("Original aliases or exact prototype values changed")
    dense_count = head.weight.size(0)
    alias = torch.bincount(head.logical_rows, minlength=dense_count+ROWS).float()
    logs = alias.log()
    basis = head.basis[-RANK:].contiguous()
    coefficient = head.coefficients[:, -RANK:].contiguous()
    risk = torch.zeros(ROWS, device=device, dtype=torch.float64)
    mass = torch.zeros_like(risk)
    hits = torch.zeros_like(risk, dtype=torch.long)
    for domain, docs in training.items():
        alpha = plan["weights_for_domain"][domain] / sum(len(doc)-1 for doc in docs)
        for doc in docs:
            ids = torch.tensor(doc, device=device)
            hidden = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, :-1].contiguous()
            teacher_all = linear(hidden, teacher).float()
            orig = teacher_all.index_select(1, first)
            dense = linear(hidden, head.weight).float()
            approx = linear(linear(hidden, basis), coefficient).float()
            logp = orig - teacher_all.logsumexp(1, keepdim=True) + logs[dense_count:]
            lognorm = torch.logaddexp((dense+logs[:dense_count]).logsumexp(1, keepdim=True),
                                      (approx+logs[dense_count:]).logsumexp(1, keepdim=True))
            p = logp.exp().clamp_max(1)
            q = (approx+logs[dense_count:]-lognorm).exp().clamp_max(1)
            delta = orig-approx
            shifted = (q*delta.expm1()).clamp_min(-1+1e-7).log1p()
            logical = head.logical_rows[ids[1:]]-dense_count
            low = logical.ge(0)
            expected = .75*p*delta-shifted
            expected[low, logical[low]] += .25*delta[low, logical[low]]
            risk += alpha*expected.sum(0, dtype=torch.float64)
            mass += alpha*p.sum(0, dtype=torch.float64)
            hits += torch.bincount(logical[low], minlength=ROWS)
        print("Retied exact train-only ranking", domain, flush=True)
    order = risk.argsort(descending=True, stable=True)[:RETIED].cpu()
    if not risk.isfinite().all() or not order[:OLD_EXACT].sort().values.equal(torch.tensor(previous["output_exact_low_rank_indices"])):
        raise ValueError("The historical top 1200 were not independently reproduced")
    values = prototypes[order.sort().values.to(device)].cpu()
    risk, mass, hits, rows, first, alias = (x.cpu() for x in (risk, mass, hits, rows, first, alias[dense_count:]))
    evidence = [{"priority": i+1, "low_rank_row": j, "prototype_id": int(rows[j]), "representative_id": int(first[j]),
                 "logical_aliases": int(alias[j]), "train_hits": int(hits[j]), "train_soft_mass": float(mass[j]),
                 "rank448_single_row_expected_gain": float(risk[j])} for i,j in enumerate(order.tolist())]
    audit = {"old_exact_rows_reproduced": OLD_EXACT, "additional_exact_rows": RETIED-OLD_EXACT,
             "low_rank_target_hits": int(hits.sum()), "old_group_target_hits": int(hits[order[:OLD_EXACT]].sum()),
             "new_group_target_hits": int(hits[order[OLD_EXACT:]].sum()),
             "old_group_low_teacher_mass_fraction": float(mass[order[:OLD_EXACT]].sum()/mass.sum()),
             "new_group_low_teacher_mass_fraction": float(mass[order[OLD_EXACT:]].sum()/mass.sum())}
    save(args.report / "fit_audit.json", audit)
    csv_save(args.report / "protected_rows.csv", evidence)
    del head, model, teacher, teacher_all, prototypes
    gc.collect()
    torch.cuda.empty_cache()
    return order.sort().values, values, basis.cpu(), coefficient.cpu()


@torch.inference_mode()
def build(args, plan, training):
    source = Path(plan["control_path"])
    prior = read(source / "mapping.json")
    kept, precise, basis, coefficient = select(args, plan, training, prior)
    factors = load_file(source / "vocabulary.safetensors")
    if (not factors["basis"].view(torch.int16).equal(basis.view(torch.int16))
            or not factors["coefficients"].view(torch.int16).equal(coefficient.view(torch.int16))):
        raise ValueError("Retained rank448 factors differ from the original asymmetric anchor")
    with safe_open(source / "asymmetric_output.safetensors", framework="pt") as old:
        to_keep = torch.searchsorted(kept, torch.tensor(prior["output_exact_low_rank_indices"]))
        if not precise[to_keep].view(torch.int16).equal(old.get_tensor("exact_output").view(torch.int16)):
            raise ValueError("All previously exact output rows must remain byte-identical")
    selected = torch.zeros(ROWS, dtype=torch.bool)
    selected[kept] = True
    remaining = (~selected).nonzero().flatten()
    old_boundary = prior["physical_size"]
    new_boundary = old_boundary+len(kept)
    logical = torch.tensor(prior["tail_to_prototype"])
    route = torch.arange(old_boundary+ROWS)
    route[old_boundary+kept] = torch.arange(old_boundary,new_boundary)
    route[old_boundary+remaining] = torch.arange(new_boundary,new_boundary+len(remaining))
    new_ids = route[logical]
    if new_ids.shape != (SIZE,) or len(new_ids.unique()) != new_boundary+len(remaining):
        raise ValueError("Logical alias mapping dropped or duplicated an independent row")
    saved = args.work / ARM
    saved.mkdir(exist_ok=True)
    for name in ASSETS:
        shutil.copyfile(source / name, saved / name)
    config = read(source / "config.json")
    save(saved / "config.json", {**config, "vocab_size": new_boundary})
    stock = load_file(source / "model.safetensors")
    stock[EMBED] = torch.cat((stock[EMBED], precise), dim=0)
    path = saved / "model.safetensors"
    pending = saved / "model.partial"
    save_file(stock, pending, metadata={"format": "pt"})
    pending.replace(path)
    compact_c = coefficient.index_select(0, remaining).contiguous()
    aux = saved / "vocabulary.safetensors"
    save_file({"basis": basis, "coefficients": compact_c}, aux, metadata={"format": "pt"})
    lock = sha256(args.report / "plan.json")
    final_info = {k:v for k,v in prior.items() if k != "output_exact_low_rank_indices"}
    final_info.update(plan_sha256=lock, factor_fit=ARM, tail_to_prototype=new_ids.tolist(), physical_size=new_boundary,
                      subspace_rows=len(remaining), parameters=PARAMETERS, model_sha256=hash_weight(path),
                      subspace_original_physical_ids=[prior["subspace_original_physical_ids"][i] for i in remaining.tolist()],
                      restored_input_output_old_low_rank_ids=kept.tolist(), rank_direction_interval=[576,1024])
    save(saved / "mapping.json", final_info)
    with safe_open(path,framework="pt") as child, safe_open(source/"model.safetensors",framework="pt") as old:
        if set(child.keys())!=set(old.keys()) or not child.get_slice(EMBED)[:old_boundary].view(torch.int16).equal(
                old.get_tensor(EMBED).view(torch.int16)) or any(
                not child.get_tensor(name).view(torch.int16).equal(old.get_tensor(name).view(torch.int16))
                for name in old.keys() if name != EMBED):
            raise ValueError("Retied export changed the original exact vocabulary or nonvocabulary weights")
        unchanged = len(child.keys())-1
        count = sum(math.prod(child.get_slice(name).get_shape()) for name in child.keys())+basis.numel()+compact_c.numel()
    del stock
    gc.collect()
    torch.cuda.empty_cache()
    model = model_for(args, ARM)
    sample = torch.tensor(training["web"][0][:25], device=args.device)[None]
    result = model(input_ids=sample, use_cache=True, logits_to_keep=1).logits
    v, h = model.get_input_embeddings(), model.lm_head
    if (count != PARAMETERS or sum(p.numel() for p in model.parameters()) != PARAMETERS
            or result.shape != (1, 1, SIZE) or not result.isfinite().all() or model.dtype != torch.bfloat16
            or any(getattr(v,name) is not getattr(h,name) for name in ("weight","basis","coefficients"))
            or not v.weight.detach()[old_boundary:].cpu().view(torch.int16).equal(precise.view(torch.int16))
            or not v.basis.detach().cpu().view(torch.int16).equal(basis.view(torch.int16))
            or not v.coefficients.detach().cpu().view(torch.int16).equal(compact_c.view(torch.int16))
            or not v.logical_rows.detach().cpu().equal(new_ids)):
        raise ValueError("Native real packed BF16 retied vocabulary differs from physical construction")
    del model, h, v
    gc.collect()
    torch.cuda.empty_cache()
    receipt = {"plan_sha256":lock,"parameters":count,"rank":RANK,"restored_exact_tied_rows":len(kept),
               "logical_vocabulary":SIZE,"unchanged_non_vocab_tensors":unchanged,
               "ranking_audit_sha256":sha256(args.report/"fit_audit.json"), "protected_rows_sha256":sha256(args.report/"protected_rows.csv"),
               "files":{ARM:{name:hash_weight(saved/name) for name in (*FILES,"vocabulary.safetensors")}}}
    save(args.report/"construction.json",receipt)
    print("Retied native physical",count,receipt,flush=True)
    return receipt


def confirm(args, plan, fresh):
    output = args.report / "fresh_and_languages"
    output.mkdir(exist_ok=True)
    previous = defaultdict(list)
    with (ASYMMETRIC / "fresh_and_languages/per_document.csv").open() as file:
        for row in csv.DictReader(file):
            if row["cohort"] != "fresh_c4":
                previous[row["cohort"]].append(row)
    cohorts = fixed_inputs(plan["factorial_inputs"])
    cohorts.pop("blind_c4")
    cohorts["fresh_c4"] = list(batches([s for name, ids in fresh for s in wiki_windows(name,ids,WINDOW)],
                                       SETTINGS["tokens_per_batch"]))
    lock = sha256(args.report / "plan.json")
    scores = {}
    for role in (TEACHER, CONTROL, ARM):
        cache = args.work / f"{role}_confirm.json"
        if cache.exists():
            raw = read(cache)
            if raw["plan_sha256"] != lock:
                raise ValueError("Cached scores belong to a different candidate")
            scores[role] = raw["scores"]
            continue
        if role == TEACHER:
            model = load_checkpoint(Path(plan["source"]), args.device)
        elif role == CONTROL:
            model = physical(SimpleNamespace(device=args.device, work=Path(plan["control_path"]).parent), CONTROL)
        else:
            model = model_for(args, ARM)
        names = list(cohorts) if role == ARM else ["fresh_c4"]
        scores[role] = {}
        for name in names:
            scores[role][name] = score_task(model, cohorts[name], SETTINGS["logits_chunk"], True)
            print("Retied native score", role, name, len(scores[role][name]), flush=True)
        save(cache, {"plan_sha256": lock, "scores": scores[role]})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    detail, summary = [], []
    for name, obs in scores[ARM].items():
        controls = ({role:scores[role][name] for role in (TEACHER,CONTROL)} if name=="fresh_c4" else
                    {role:[{"id":row["id"],"tokens":int(row["tokens"]),"nll":float(
                        row["teacher_nll" if role==TEACHER else "candidate_nll"])} for row in previous[name]]
                     for role in (TEACHER,CONTROL)})
        for role, ref in controls.items():
            check_rows(obs,ref)
            ppl,change,lo,hi=relative(obs,ref)
            summary.append({"cohort":name,"reference":role,"documents":len(obs),"ppl":ppl,
                            "relative_percent":change,"lower":lo,"upper":hi})
        detail.extend({"cohort":name,"id":row["id"],"tokens":row["tokens"],"candidate_nll":row["nll"],
                       **{f"{role}_nll":ref[i]["nll"] for role,ref in controls.items()}} for i,row in enumerate(obs))
    csv_save(output/"summary.csv",summary)
    csv_save(output/"per_document.csv",detail)
    upper={(r["cohort"],r["reference"]):r["upper"] for r in summary}
    gates={"fresh_c4_teacher":upper[("fresh_c4",TEACHER)]<=2,
           "fresh_c4_paired_asymmetric":upper[("fresh_c4",CONTROL)]<0,
           "each_six_teacher":all(upper[(name,TEACHER)]<=2 for name in previous)}
    save(output/"decisions.json",{**gates,"formal_original_open":all(gates.values()),
                                  "summary_sha256":sha256(output/"summary.csv")})
    print("Retied strict gates",gates,flush=True)
    return all(gates.values())


def run(args):
    args.report.mkdir(parents=True,exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    plan,training,fresh=freeze(args)
    lock=args.report/"plan.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("Registered sources or fixed weight allocation changed")
    if not lock.exists():
        save(lock,plan)
    if args.action=="freeze":
        return
    check_files(Path(plan["control_path"]),plan["control_files"])
    mark=args.report/"construction.json"
    result=read(mark) if mark.exists() else build(args,plan,training)
    if result["plan_sha256"]!=sha256(lock):
        raise ValueError("Checkpoint construction does not match the frozen layout")
    check_files(args.work/ARM,result["files"][ARM])
    if confirm(args,plan,fresh):
        formal(args,{**plan,"old_language":plan["original_rank512_raw_scores"]},result,[ARM])


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    parser.add_argument("--report",type=Path,default=REPORT)
    parser.add_argument("--work",type=Path,default=WORK)
    run(parser.parse_args())
