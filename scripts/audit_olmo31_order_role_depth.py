"""Check whether balanced return roles are represented before the return site."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_order_role_source as native
from scripts import fit_olmo31_order_role_balanced_transport as fit
from scripts import olmo31_order_role_blind_cases as blind
from scripts.ifeval_run import sha, write_json

design, study = fit.design, fit.study
REPORT, WORK = design.REPORT / "depth", design.WORK / "depth"
LOCK = REPORT / "protocol.json"
LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
SITES = ("instruction", "return")
ROLES = design.old.MODELS


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    source, new = design.freeze(), blind.freeze()
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    refs = (Path(__file__), Path(fit.__file__), design.LOCK, blind.LOCK, study.LOCK, Path(source["source"]),
            Path(new["held"]))
    plan = {"pins": {str(p): sha(p) for p in refs}, "layers": LAYERS, "sites": SITES, "batch": 4, "ridge": .02,
            "source": source["source"], "blind": new["held"],
            "scope": "Native SwiGLU at the end of instructions and at the return site. Detector fit and "
                     "selection use source folds only. Select by held-out frame pair order, held-out family "
                     "pair order, then shallower layer. Compare every predeclared layer on independent prompts."}
    write_json(LOCK, plan)
    return plan


def capture_path(role, cohort):
    return REPORT / f"{role}_{cohort}.json"


def end_of_instruction(tok, case):
    char_end = len(case["free_prompt"].rstrip())
    encoding = tok.encode(case["question"], add_special_tokens=False)
    if encoding.ids != case["input_ids"]:
        raise ValueError(f"Token IDs changed in {case['id']}")
    return max(i for i, (start, end) in enumerate(encoding.offsets) if start < end <= char_end)


@torch.inference_mode()
def capture(role, cohort, gpu):
    file = capture_path(role, cohort)
    if file.exists():
        return study.leases.pinned(file)
    spec, plan = freeze(), study.freeze()
    tasks = study.READ(Path(spec[cohort]))
    inputs, actions = {}, []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, role, device)
        locations = [end_of_instruction(tok, q) for q in tasks]
        buffers = {}

        def listen(layer):
            def capture_layer(_, args):
                incoming = args[0]
                indices = torch.arange(len(incoming), device=device)
                buffers[layer] = (incoming[indices, instruction_tokens].detach(), incoming[:, -1].detach())
            return capture_layer

        handles = [model.model.layers[i].mlp.down_proj.register_forward_pre_hook(listen(i)) for i in LAYERS]
        try:
            with olmo_layer_rope(model):
                for i in range(0, len(tasks), spec["batch"]):
                    block = tasks[i:i + spec["batch"]]
                    width = max(len(q["input_ids"]) for q in block)
                    instruction_tokens = [width - len(q["input_ids"]) + locations[i + j] for j, q in enumerate(block)]
                    observed, _ = native.probe(model, block, plan["stops"])
                    actions += [q["native"] for q in observed]
                    for layer, values in buffers.items():
                        for site, value in zip(SITES, values, strict=True):
                            inputs.setdefault(f"{layer}_{site}", []).append(value.cpu())
        finally:
            for handle in handles:
                handle.remove()
    arrays = WORK / f"{role}_{cohort}.npz"
    np.savez(arrays, **{k: torch.cat(v).contiguous().view(torch.int16).numpy() for k, v in inputs.items()})
    receipt = {"pins": {str(p): sha(p) for p in (LOCK, arrays)}, "states": str(arrays), "role": role,
               "cohort": cohort, "input_tokens": sum(len(q["input_ids"]) for q in tasks),
               "ids": [q["id"] for q in tasks], "native": actions, "instruction_token_indices": locations}
    write_json(file, receipt)
    print(role, cohort, receipt["input_tokens"], flush=True)
    return receipt


def indices(rows, device):
    table = {(q["family"], q["style"], q["mode"]): i for i, q in enumerate(rows)}
    keys = sorted((family, style) for family, style, mode in table if mode == "index")
    family_ix = {name: i for i, name in enumerate(sorted({family for family, _ in keys}))}
    pos, neg = (torch.tensor([table[f, s, m] for f, s in keys], device=device) for m in design.MODES)
    frames = torch.tensor([s for _, s in keys], device=device)
    groups = torch.tensor([family_ix[f] for f, _ in keys], device=device)
    return pos, neg, frames, groups


@torch.inference_mode()
def analyze(gpu):
    plan = freeze()
    target = REPORT / "layer_pairs.json"
    if target.exists():
        return study.leases.pinned(target)
    refs = [LOCK, *(capture_path(role, "source") for role in ROLES), capture_path("fixed_masked", "blind")]
    source, new = (study.READ(Path(plan[split])) for split in ("source", "blind"))
    receipts = [study.leases.pinned(p) for p in refs[1:]]
    for receipt, cases in zip(receipts, (source, source, source, new), strict=True):
        if receipt["ids"] != [q["id"] for q in cases]:
            raise ValueError("Capture identities differ from the frozen task list")
    banks = [np.load(v["states"], allow_pickle=False) for v in receipts]
    result, saved = {}, {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        pos, neg, frames, groups = indices(source, device)
        blind_pos, blind_neg, _, _ = indices(new, device)
        for layer in LAYERS:
            for site in SITES:
                key = f"{layer}_{site}"
                student, teacher_a, teacher_b, held = [
                    torch.from_numpy(bank[key]).to(device).view(torch.bfloat16).double() for bank in banks]
                before, after = student[pos], student[neg]
                nuisance = before.new_empty((0, before.shape[1]))
                donor = ((teacher_a[pos] - teacher_a[neg]) + (teacher_b[pos] - teacher_b[neg])) / 2
                cv = fit.validate_detector(before, after, donor, frames, groups, nuisance, plan["ridge"])
                axis, geometry = fit.role_axis(before, after, donor, frames, nuisance, plan["ridge"])
                p, n = held[blind_pos] @ axis, held[blind_neg] @ axis
                scored = {"layer": layer, "site": site, "folds": cv, "geometry": geometry,
                          "frame_transfer": sum(q["pair_ordered"] for q in cv["frame"]),
                          "family_transfer": sum(q["pair_ordered"] for q in cv["family"]),
                          "blind_pair_ordered": int((p > n).sum()),
                          "blind_index_above_half": int((p > .5).sum()), "blind_scan_below_half": int((n <= .5).sum()),
                          "blind_loadings": torch.stack((p, n), 1).cpu().tolist()}
                result[key] = scored
                saved[key] = axis.cpu().numpy()
                print(key, scored["frame_transfer"], scored["family_transfer"], scored["blind_pair_ordered"], flush=True)
    for bank in banks:
        bank.close()
    selected = {site: max((v for v in result.values() if v["site"] == site),
                          key=lambda v: (v["frame_transfer"], v["family_transfer"], -v["layer"]))["layer"]
                for site in SITES}
    array_path = WORK / "teacher_axes.npz"
    np.savez(array_path, **saved)
    scored = {"pins": {str(p): sha(p) for p in [*refs, array_path]}, "rows": result, "selected_from_source": selected,
              "axes": str(array_path)}
    write_json(target, scored)
    return scored


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "analyze", *ROLES))
    cli.add_argument("--cohort", choices=("source", "blind"), default="source")
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "freeze":
        freeze()
    elif options.action == "analyze":
        analyze(options.gpu)
    elif options.cohort == "blind" and options.action != "fixed_masked":
        cli.error("Only the unchanged student is probed on the independent panel")
    else:
        capture(options.action, options.cohort, options.gpu)
