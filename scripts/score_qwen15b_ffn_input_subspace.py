"""Freeze, choose on registered training and verify compact Qwen gate/up input weights."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import score_qwen15b_sparse_down_closed_form as prior
from safetensors.torch import load_file, safe_open, save_file
from tokenizers import Tokenizer
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_ffn_input_subspace import from_weights, load_compact_ffn_input, wy
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value

REPORT = prior.REPORT.with_name("qwen15b_rank128_ffn_input_subspace")
WORK = prior.WORK.with_name(REPORT.name)
DENSE, SOURCE, OLD = prior.sparse, prior.sparse.SOURCE, prior.sparse.OLD
VALUES, READOUT = prior.VALUES, prior.READOUT
ARM = "orthogonal_input_projection"
CONTROL = "coordinate_input_projection"
DEVICE = "cuda:3"
CUT = 48
FITTING_TAIL = 64
LAYERS = (3, 7, 11, 15, 19, 23, 26)
read = prior.read


def freeze():
    _, registered, _, counts = DENSE.DEPTH.prior.calibration.inputs()
    output = REPORT / "plan.json"
    if output.exists():
        plan = read(output)
        for path, digest in plan["source_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Frozen source changed: {path}")
        return plan, registered
    old = read(prior.REPORT / "plan.json")
    base = read(OLD.EXCHANGE.REPORT / "construction.json")
    qualification = OLD.EXCHANGE.REPORT / "qualification_receipt.json"
    if counts["fit"] != 3584 or read(qualification)["qualification"] != "pass" or old["start"] != base:
        raise ValueError("Expected the existing fully qualified starting artifact and registered FIT data")
    path = Path(base["path"])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    with patch.object(prior, "REPORT", REPORT):
        fresh, exclusions, refs = prior.new_cohort(tokenizer, registered)
    config = read(path / "config.json")
    budgets = {str(i+1): CUT * (2 * config["intermediate_sizes"][i] - config["hidden_size"]) for i in LAYERS}
    if min(budgets.values()) < 700000:
        raise ValueError("The planned fixed input-span reduction must materially beat the prior count")
    sources = {Path(__file__), Path("src/drydistill/qwen_ffn_input_subspace.py"), Path(prior.__file__),
               Path(READOUT.__file__), prior.REPORT / "plan.json", qualification, path / "config.json",
               OLD.EXCHANGE.REPORT / "construction.json", *refs}
    plan = {**{k: old[k] for k in ("start","teacher","teacher_parameters")},
            "data": {"fit": old["data"]["fit"], "blind": fresh}, "prior_registry_exclusions": exclusions,
            "fit_input_tokens": counts["fit"], "solver_positions": counts["fit"] - FITTING_TAIL*10,
            "training_readout_tail_positions": FITTING_TAIL*10, "layer_candidates_one_based": [i+1 for i in LAYERS],
            "removed_input_axes": CUT, "physical_parameter_saving_by_layer": budgets, "device": DEVICE,
            "source_sha256": {str(f): sha256(f) for f in sorted(sources)},
            "selection": "Fit the 48 least-energy directions separately at the declared layers from the equal-domain "
                         "equal-document second moment of the first positions. Quantize only thin QR Householder "
                         "vectors to BF16, use their actual orthogonal product. Compare real complete-vocabulary "
                         "next-token KL and NLL on the final 64 predictions of each FIT sequence, preserving its full "
                         "causal context. Minimize the larger of worst-domain KL/0.0005 and positive delta NLL/0.003, "
                         "then equal-domain mean of the same scale, then earlier layer. Freeze one rotation plus "
                         "a direct coordinate control on the same layer, paying identical physical tensors.",
            "admission": "Use a priori same per-domain NLL .005, macro .002 and every-domain full KL .003 "
                         "on both new blind and original PROBE. Continue to official qualification only if admitted.",
            "same_layer_full_width": "On selected layer test the full orthogonal BF16 round-trip on true training suffix "
                                     "against original, then test its physical compact counterpart; full width is "
                                     "an explanatory control with no persisted model.",
            }
    save(output, plan)
    return plan, registered


@torch.inference_mode()
def capture(model, docs):
    store = {i: {} for i in LAYERS}
    contexts = {}
    key = None
    with ExitStack() as hooks:
        def capture_at(i):
            def keep(_, inputs):
                store[i][key] = inputs[0][0].detach().contiguous()
            return keep

        for i in LAYERS:
            hooks.enter_context(model.model.layers[i].mlp.register_forward_pre_hook(capture_at(i)))
        for domain, rows in docs.items():
            for j, ids in enumerate(rows["fit"]):
                key = domain, j
                labels, states = READOUT.stream_hidden(model, ids, DEVICE)
                reference = model.lm_head(states[-FITTING_TAIL-1:-1]).float().log_softmax(dim=-1)
                contexts[key] = ids, labels[-FITTING_TAIL:], reference
    return store, contexts


def geometry(rows, direction):
    size = next(iter(rows.values())).shape[-1]
    Gram = torch.zeros((size,size), dtype=torch.float32, device=DEVICE)
    grouped = defaultdict(list)
    for (domain, _), doc in rows.items():
        grouped[domain].append(doc)
    for clips in grouped.values():
        for clip in clips:
            x = clip[:-FITTING_TAIL].float()
            Gram.addmm_(x.T, x, beta=1, alpha=1/(len(x)*len(clips)*len(grouped)))
    eigenvalues, vectors = torch.linalg.eigh((Gram + Gram.T) * 0.5)
    if direction == "coordinates":
        lanes = Gram.diagonal().argsort(stable=True)[:CUT]
        vectors = torch.zeros((size,CUT), device=DEVICE)
        vectors[lanes, torch.arange(CUT, device=DEVICE)] = 1
    else:
        vectors = vectors[:, :CUT].contiguous()
    h, _ = torch.geqrf(vectors)
    reflectors = (torch.tril(h, diagonal=-1) + torch.eye(size,CUT,device=DEVICE)).to(torch.bfloat16).contiguous()
    y,p = wy(reflectors)
    leakage = {}
    for domain, clips in grouped.items():
        leak = []
        for clip in clips:
            cosine = clip[-FITTING_TAIL:].float()
            reduced = cosine[:,:CUT] - (cosine @ p) @ y[:CUT].T
            leak.append(float(reduced.square().sum()/cosine.square().sum()))
        leakage[domain] = sum(leak)/len(leak)
    meta = {"smallest_eigenvalue": float(eigenvalues[0]),
            "last_removed_cov_eigenvalue": float(eigenvalues[CUT-1]),
            "mean_cov_eigenvalue": float(Gram.diagonal().mean()),
            "objective_energy_fraction_exact_eigenspace": float(eigenvalues[:CUT].sum()/eigenvalues.sum()),
            "each_training_suffix_removed_energy_fraction": leakage}
    return reflectors, meta


@torch.inference_mode()
def probe(model, contexts):
    grouped = defaultdict(list)
    for (domain,j),(ids, targets, reference) in contexts.items():
        _, states = READOUT.stream_hidden(model, ids, DEVICE)
        actual = model.lm_head(states[-FITTING_TAIL-1:-1]).float().log_softmax(dim=-1)
        terms = reference.exp() * (reference - actual)
        dkl = float(terms.sum(dim=-1).mean())
        nll = float((reference - actual).gather(-1,targets[:,None]).mean())
        grouped[domain].append({"document":j + 1,"kl":dkl,"nll":nll})
    summary = {d: {f: sum(x[f] for x in rows)/len(rows) for f in ("kl","nll")} for d,rows in grouped.items()}
    risk = [max(v["kl"]/0.0005, max(0,v["nll"])/.003) for v in summary.values()]
    return {"by_domain":summary,"by_document":dict(grouped),"rank_key":[max(risk),sum(risk)/len(risk)]}


@torch.inference_mode()
def select(model, docs):
    cached, contexts = capture(model, docs)
    tested, bases = {}, {}
    for i in LAYERS:
        basis, meta = geometry(cached[i], "orthogonal")
        layer = model.model.layers[i]
        shaped = from_weights(layer.mlp, basis)
        with patch.object(layer, "mlp", shaped):
            scores = probe(model, contexts)
        tested[str(i+1)] = meta | scores
        bases[i] = basis
        print("Training suffix physical projection", i+1, scores["rank_key"], flush=True)
    best = min(LAYERS, key=lambda i: (*tested[str(i+1)]["rank_key"], i))
    layer = model.model.layers[best]
    matrix = layer.mlp
    rotation, core = bases[best], None
    other, coordinate_stats = geometry(cached[best],"coordinates")
    arms = {ARM:from_weights(matrix, rotation), CONTROL:from_weights(matrix,other)}
    with patch.object(layer, "mlp", from_weights(matrix, rotation, full=True)):
        core = probe(model, contexts)
    with patch.object(layer, "mlp", arms[CONTROL]):
        coordinate = probe(model, contexts)
    save(REPORT/"fit_schedule.json", {
        "plan_sha256":sha256(REPORT/"plan.json"), "arms":tested, "selected_layer":best+1,
        "full_width_transformed_selected_training_suffix":core,
        "coordinate_control_training_suffix":coordinate | coordinate_stats,
    })
    return best, arms


def export(plan, layer, arm, module):
    base = Path(plan["start"]["path"])
    folder = WORK / arm
    folder.mkdir(parents=True, exist_ok=True)
    state = load_file(base/"model.safetensors")
    prefix = f"model.layers.{layer}.mlp."
    changes = {prefix+k:p.cpu().contiguous() for k,p in module.state_dict().items() if k!="down_proj.weight"}
    if set(changes)!={prefix+x for x in ("gate_proj.weight","up_proj.weight","reflectors")}:
        raise ValueError("Native export could store only gate/up and charged BF16 reflectors")
    old_count = sum(x.numel() for x in state.values())
    state.update(changes)
    new_count = sum(x.numel() for x in state.values())
    if old_count-new_count != plan["physical_parameter_saving_by_layer"][str(layer+1)]:
        raise ValueError("Unexpected net physical saving after charging the reflectors")
    params = plan["start"]["parameters"] - (old_count-new_count)
    save_file(state,folder/"model.safetensors",metadata={"format":"pt"})
    for src in base.iterdir():
        if src.is_file() and src.name not in ("model.safetensors","config.json","mapping.json",SOURCE.MANIFEST):
            dst = folder / src.name
            if not dst.exists():
                dst.hardlink_to(src)
    save(folder/"config.json", read(base/"config.json") | {"compact_ffn_input":{"layer":layer,"removed":CUT}})
    save(folder/"mapping.json", read(base/"mapping.json") | {"parameters":params})
    files = {f:sha256(folder/f) for f in (*DENSE.DEPTH.prior.FILES,"vocabulary.safetensors")}
    save(folder/SOURCE.MANIFEST, read(base/SOURCE.MANIFEST) | {"tensor_and_mapping_sha256":files,"parameters":params})
    with (safe_open(base/"model.safetensors",framework="pt",device="cpu") as a,
          safe_open(folder/"model.safetensors",framework="pt",device="cpu") as b):
        for key in a.keys():
            if key not in changes and not a.get_tensor(key).view(torch.int16).equal(b.get_tensor(key).view(torch.int16)):
                raise ValueError(f"Untouched BF16 tensor changed: {key}")
        for key,x in changes.items():
            if not x.view(torch.int16).equal(b.get_tensor(key).view(torch.int16)):
                raise ValueError("Physical input projection did not survive BF16 reload")
    before,after = [sum(f.stat().st_size for f in d.iterdir() if f.is_file()) for d in (base,folder)]
    return {"path":str(folder),"parameters":params,"removed_parameters":old_count-new_count,
            "extra_reflector_parameters":module.reflectors.numel(),"shape":list(module.gate_proj.weight.shape),
            "files":files,"input_manifest_sha256":sha256(folder/SOURCE.MANIFEST),
            "directory_net_saved_bytes":before-after,"untouched_body_tensor_count":len(state)-len(changes),
            "fp32_derived_rotation_bytes":module.runtime_y.nbytes+module.runtime_product.nbytes}


def native(device, arm=ARM):
    r = read(REPORT/"construction.json")["arms"][arm]
    folder = Path(r["path"])
    for f,h in r["files"].items():
        if sha256(folder/f) != h:
            raise ValueError(f"Changed packed body artifact {folder/f}")
    if sha256(folder/SOURCE.MANIFEST) != r["input_manifest_sha256"]:
        raise ValueError("Changed compact model manifest")
    return load_compact_ffn_input(folder, device, SOURCE.STATE)


@torch.inference_mode()
def run(plan, registered):
    original = load_qwen_rank128_compact_value(plan["start"]["path"],DEVICE,SOURCE.STATE)
    start = monotonic()
    i, arms = select(original,registered)
    receipt = {arm:export(plan,i,arm,module) for arm,module in arms.items()}
    if len({o["parameters"] for o in receipt.values()}) != 1:
        raise ValueError("The two physical arms must have the same parameter budget")
    save(REPORT/"construction.json", {"arms":receipt,"selected_layer":i+1,"parameters":receipt[ARM]["parameters"],
                                       "path":receipt[ARM]["path"],"fit_sha256":sha256(REPORT/"fit_schedule.json"),
                                       "full_fit_and_export_seconds":monotonic()-start})
    ids = torch.tensor([registered["web"]["fit"][0][:64]],device=DEVICE)
    proofs = {}
    models = {arm:native(DEVICE,arm) for arm in arms}
    for arm,student in models.items():
        with patch.object(original.model.layers[i],"mlp",arms[arm]):
            a = original(input_ids=ids,use_cache=True)
        b = student(input_ids=ids,use_cache=True)
        exact = a.logits.view(torch.int16).equal(b.logits.view(torch.int16))
        kv = all(x.view(torch.int16).equal(y.view(torch.int16))
                 for m,n in zip(a.past_key_values.layers,b.past_key_values.layers,strict=True)
                 for x,y in ((m.keys,n.keys),(m.values,n.values)))
        p = sum(x.numel() for x in student.parameters())
        if not exact or not kv or b.logits.shape[-1]!=151936 or p!=receipt[arm]["parameters"]:
            raise ValueError("Actual reloaded native model failed whole-vocabulary BF16 or physical audit")
        generated = student.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=8,do_sample=False)
        if generated.shape!=(1,72):
            raise ValueError("No native eight-token greedy replay")
        proofs[arm] = {"ids":generated[0,-8:].tolist(),"kv_bitwise":kv,"complete_logits_bitwise":exact,
                       "installed_parameters":p,"shape":list(b.logits.shape)}
    save(REPORT/"generation_probe.json",proofs)
    score(plan,registered,original,models)


@torch.inference_mode()
def score(plan,registered,anchor=None,models=None):
    if anchor is None:
        anchor = load_qwen_rank128_compact_value(plan["start"]["path"],DEVICE,SOURCE.STATE)
    if models is None:
        models = {arm:native(DEVICE,arm) for arm in (ARM,CONTROL)}
    models = {"qualified_3p1762":anchor, **models}
    ref = OLD.EXCHANGE.QUALIFIED.native(DEVICE)
    panels = {"new_blind":VALUES.sequence_inputs(plan["data"]["blind"]),
              "original_probe":{(d,j+1):ids for d,roles in registered.items() for j,ids in enumerate(roles["probe"])}}
    summary = {}
    for panel,seq in panels.items():
        teacher = READOUT.run_reference(ref,seq,DEVICE)
        measured = {a:READOUT.measure(model,a,DEVICE,seq,teacher) for a,model in models.items()}
        del teacher
        domains = VALUES.by_domain(seq,measured)
        gates = {a:VALUES.verdict({d:{"constrained":v[a]} for d,v in domains.items()}) for a in models}
        csv = REPORT / f"{panel}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(csv,[x for rows in measured.values() for x in rows])
        summary[panel] = {"native_probe_each_domain":domains,"gates":gates,"raw_sha256":sha256(csv)}
        print("Real complete vocabulary",panel,gates,flush=True)
    passed = all(x["gates"][ARM]["passed"] for x in summary.values())
    save(REPORT/"static_rank_transfer.json",{"native_probes":summary,"admitted_for_export":passed,
            "admitted_for_natural_qualification":passed,"same_physical_parameters":read(REPORT/"construction.json")["parameters"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run","score","fresh","utility"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    with (REPORT/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan,registered = freeze()
        if args.action == "run":
            run(plan,registered)
        elif args.action == "score":
            score(plan,registered)
        elif args.action != "freeze":
            with patch.multiple(SOURCE, REPORT=REPORT, WORK=WORK, ARM=ARM, native=native, DEV=DEVICE,
                                OUT=REPORT/"fresh_capacity_screen", STRICT=REPORT/"strict_prior_natural"):
                SOURCE.continue_gate(args.action)


if __name__=="__main__":
    main()
