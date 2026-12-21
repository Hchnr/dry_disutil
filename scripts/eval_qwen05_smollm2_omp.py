"""Transplant native SmolLM2 tokenizer rows into Qwen with zero-data OMP."""

import argparse
import fcntl
from math import log
from pathlib import Path
import shutil

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch

from scripts import eval_qwen05_han_bpe_row_exchange as han
from scripts import eval_qwen05_smollm2_tokenizer_mapping as base
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify


REPORT = base.ROOT / "omp_external_baseline"
WORK = base.WORK / "omp_external_baseline"
LOCK = REPORT / "protocol.json"
HAN = han.ROOT
HAN_VISIBLE = HAN / "same_han_visible_control"
PAPER = "https://arxiv.org/html/2506.06607v1#S3.SS2"
WIDTHS = (16, 64)
BATCH = 512
GPU = 1
PARAMETERS = 401_938_304
read, seal = base.read, base.seal


def inventories():
    _, _, qwen, smol, _, added = base.vocabularies()
    qwen_bytes = {base.payload(surface): idx for surface, idx in qwen.items()}
    common, new, controls = [], [], []
    for surface, idx in sorted(smol.items(), key=lambda record: record[1]):
        if surface in added:
            controls.append(idx)
            continue
        raw = base.payload(surface)
        if raw in qwen_bytes:
            common.append([idx, qwen_bytes[raw]])
        else:
            new.append(idx)
    if len(common) != 39_234 or len(common) + len(new) + len(controls) != base.SIZE:
        raise ValueError("Changed the complete common-byte vocabulary inventory")
    return common, new, controls


def freeze():
    common, new, controls = inventories()
    old, exchange = read(HAN / "summary.json"), read(HAN / "per_document.json")
    visible = read(HAN_VISIBLE / "summary.json")
    verify(HAN / "per_document.json", old["raw_sha256"])
    verify(HAN_VISIBLE / "per_document.json", visible["per_document_sha256"])
    verify(han.LOCK, old["protocol_sha256"])
    if exchange["protocol_sha256"] != old["protocol_sha256"]:
        raise ValueError("The archived same-byte rows differ from their original lock")
    models = read(han.LOCK)["models"]
    mean = Path(models["smol_mean"]["path"])
    teacher = base.SOURCE / "model.safetensors"
    donor = base.TARGET / "model.safetensors"
    entry = next(e for e in read(base.TARGET / "source.json")["entries"] if e["path"] == donor.name)
    verify(teacher, models["qwen_teacher"]["model_sha256"])
    verify(mean / donor.name, models["smol_mean"]["model_sha256"])
    verify(donor, entry["lfs"]["oid"])
    paths = (Path(__file__), Path(base.__file__), Path(han.__file__), han.LOCK, HAN / "summary.json",
             HAN / "per_document.json", HAN / "segmentation.json", HAN_VISIBLE / "summary.json",
             HAN_VISIBLE / "per_document.json", base.SOURCE / "source.json", base.TARGET / "source.json",
             base.SOURCE / "tokenizer.json", base.TARGET / "tokenizer.json", mean / "config.json",
             mean / "generation_config.json", Path(load_checkpoint.__code__.co_filename))
    plan = {"source_sha256": {str(p): sha(p) for p in paths}, "paper": PAPER, "models": models,
            "donor": {"path": str(donor), "sha256": entry["lfs"]["oid"], "bytes": entry["size"],
                      "revision": read(base.TARGET / "source.json")["revision"]},
            "donor_only_inputs": "SmolLM2-360M BF16 model.embed_tokens.weight, 49152 by 960",
            "parameters_each": PARAMETERS, "widths": list(WIDTHS), "batch": BATCH, "construction_texts": 0,
            "common_smol_to_qwen_byte_rows": common, "unmatched_smol_normal_rows": new, "smol_control_rows": controls,
            "solver": "Original unnormalized absolute residual inner products. Ascending Smol ID tie-break and no atom reuse. "
                      "FP32 incremental QR with two projection passes each new atom. Triangular least squares at k=16 and k=64 "
                      "from one support sequence. Apply signed coefficients to Qwen anchor rows in FP32 and round once to BF16.",
            "scope": "Both native stock Smol graphs on original Han4k 4x24 raw texts. Preserve all exact common and all added "
                     "control rows from the Smol mean checkpoint. Compare that identical graph directly with paired raw BPB. "
                     "Existing 4096-Han Smol overlay and visible original Qwen 4096-Han graph are matched cross-graph controls.",
            "original_gate_diagnostic": "Same as Han4k versus unchanged Smol mean. Both Chinese upper paired BPB below zero, "
                                        "both English upper paired BPB below +0.02. No deployment or dose selection from this result.",
            "sampling": {"paired_bootstrap": 10000, "seed": 20261219, "native_BF16_cross_entropy_chunk": 128}}
    REPORT.mkdir(exist_ok=True)
    seal(LOCK, plan)
    return read(LOCK)


def omp(dictionary, targets):
    """Batch donor-space QR. A row in dictionary is one unnormalized atom."""
    k = max(WIDTHS)
    batch, dims = targets.shape
    basis = targets.new_empty((batch, k, dims))
    triangular = targets.new_zeros((batch, k, k))
    right = targets.new_empty((batch, k))
    indices = torch.empty((batch, k), dtype=torch.long, device=targets.device)
    residual = targets.clone()
    snapshots = {}
    for step in range(k):
        correlations = (residual @ dictionary.T).abs()
        if step:
            correlations.scatter_(1, indices[:, :step], -torch.inf)
        pick = correlations.argmax(dim=1)
        indices[:, step] = pick
        atom = dictionary[pick]
        if step:
            qt = basis[:, :step]
            projection = torch.bmm(qt, atom.unsqueeze(-1))
            atom = atom - torch.bmm(qt.transpose(1, 2), projection).squeeze(-1)
            correction = torch.bmm(qt, atom.unsqueeze(-1))
            atom = atom - torch.bmm(qt.transpose(1, 2), correction).squeeze(-1)
            triangular[:, :step, step] = (projection + correction).squeeze(-1)
        d = torch.linalg.vector_norm(atom, dim=-1)
        if torch.any(d <= 1e-7):
            raise ValueError("Selected OMP support lost numerical rank")
        direction = atom / d[:, None]
        basis[:, step] = direction
        triangular[:, step, step] = d
        right[:, step] = (targets * direction).sum(1)
        residual = residual - right[:, step:step+1] * direction
        width = step + 1
        if width in WIDTHS:
            selected = indices[:, :width].clone()
            coeff = torch.linalg.solve_triangular(triangular[:, :width, :width], right[:, :width, None], upper=True).squeeze(-1)
            restored = torch.bmm(coeff[:, None], dictionary[selected]).squeeze(1)
            errors = (targets - restored).square().sum(dim=1) / targets.square().sum(dim=1)
            snapshots[width] = (selected, coeff, errors)
    return snapshots


@torch.inference_mode()
def build(plan, device):
    WORK.mkdir(exist_ok=True)
    teacher, donor = Path(plan["models"]["qwen_teacher"]["path"]), Path(plan["donor"]["path"])
    mean = Path(plan["models"]["smol_mean"]["path"])
    stock = load_file(mean / "model.safetensors")
    with safe_open(teacher / "model.safetensors", framework="pt") as qwen:
        raw_qwen = qwen.get_tensor(base.EMBED)
    with safe_open(donor, framework="pt") as smol:
        raw_donor = smol.get_tensor(base.EMBED)
    if tuple(raw_donor.shape) != (base.SIZE, 960) or raw_donor.dtype != torch.bfloat16:
        raise ValueError("Changed authentic Smol donor input weight")
    i, j = torch.tensor(plan["common_smol_to_qwen_byte_rows"]).T
    new = torch.tensor(plan["unmatched_smol_normal_rows"])
    if not torch.equal(stock[base.EMBED][i].view(torch.int16), raw_qwen[j].view(torch.int16)):
        raise ValueError("The old same-graph arm did not preserve exact common Qwen rows")
    dictionary = raw_donor[i].to(device=device, dtype=torch.float32).contiguous()
    qwen_dictionary = raw_qwen[j].to(device=device, dtype=torch.float32).contiguous()
    weights, atoms, coeffs, errors = ({k: [] for k in WIDTHS} for _ in range(4))
    for begin in range(0, len(new), BATCH):
        target = raw_donor[new[begin:begin+BATCH]].to(device=device, dtype=torch.float32)
        for k, (selected, coeff, err) in omp(dictionary, target).items():
            moved = torch.bmm(coeff[:, None], qwen_dictionary[selected]).squeeze(1)
            weights[k].append(moved.bfloat16().cpu())
            atoms[k].append(selected.cpu())
            coeffs[k].append(coeff.cpu())
            errors[k].append(err.cpu())
        print("OMP donor rows", min(begin+BATCH,len(new)), "/", len(new), flush=True)
    physical = {}
    untouched = torch.ones(base.SIZE, dtype=torch.bool)
    untouched[new] = False
    for k in WIDTHS:
        role = f"omp_k{k}"
        folder = WORK / role
        folder.mkdir(exist_ok=True)
        for name in ("tokenizer.json", "config.json", "generation_config.json"):
            shutil.copyfile(mean / name, folder / name)
        selected = stock[base.EMBED].clone()
        selected[new] = torch.cat(weights[k])
        model = folder / "model.safetensors"
        if not model.exists():
            save_file(stock | {base.EMBED: selected}, model, metadata={"format": "pt"})
        reread = load_file(model)
        if (int(sum(x.numel() for x in reread.values())) != PARAMETERS or "lm_head.weight" in reread
                or not torch.equal(reread[base.EMBED].view(torch.int16), selected.view(torch.int16))
                or not torch.equal(selected[untouched].view(torch.int16), stock[base.EMBED][untouched].view(torch.int16))
                or any(not torch.equal(value.view(torch.int16), stock[key].view(torch.int16))
                       for key,value in reread.items() if key != base.EMBED)):
            raise ValueError("Native tied checkpoints did not preserve anchors, controls and body")
        data = {"smol_anchor_ids": i[torch.cat(atoms[k])], "coefficients": torch.cat(coeffs[k]),
                "target_smol_ids": new, "donor_squared_relative_residual": torch.cat(errors[k])}
        weight_fit = WORK / f"{role}_construction.safetensors"
        if not weight_fit.exists():
            save_file(data, weight_fit)
        if any(not torch.equal(v, data[name]) for name,v in load_file(weight_fit).items()):
            raise ValueError("Frozen OMP basis and coefficient artifacts changed")
        err = data["donor_squared_relative_residual"]
        physical[role] = {"path": str(folder), "model_sha256": sha(model), "parameters": PARAMETERS,
                          "tokenizer_sha256": sha(folder / "tokenizer.json"), "scope": "native Smol graph",
                          "replaced_rows": len(new), "preserved_rows": int(untouched.sum()),
                          "preserved_body_tensors": len(stock)-1, "runtime_donor_required": False,
                          "fit_file": str(weight_fit), "fit_sha256": sha(weight_fit),
                          "median_donor_relative_squared_error": float(err.median()),
                          "mean_donor_relative_squared_error": float(err.mean())}
        del reread
    seal(REPORT / "artifacts.json", {"protocol_sha256": sha(LOCK), "models": physical})
    return physical


def scores(plan, models, device):
    original = read(han.LOCK)
    old = read(HAN / "per_document.json")["rows"]
    fixed_han = read(HAN_VISIBLE / "per_document.json")["docs"]
    role0 = "smol_base"
    results = {**{tag: old[tag] for tag in ("teacher", "visible", role0, "direct_enabled", "composed_enabled")},
               "visible_same_4096_han": fixed_han}
    smol = Tokenizer.from_file(str(base.TARGET / "tokenizer.json"))
    _, _, _, tokens, _, added = base.vocabularies()
    token_bytes = {i: base.payload(t) for t,i in tokens.items() if t not in added}
    items = {}
    for domain, docs in original["docs"].items():
        items[domain] = []
        for record, baseline in zip(docs, old[role0][domain], strict=True):
            ids, _ = base.segment(record["text"], lambda s: smol.encode(s, add_special_tokens=False).ids, token_bytes)
            if (baseline["id"], baseline["bytes"], baseline["tokens"]) != (record["id"], record["bytes"], len(ids)):
                raise ValueError("Native original Smol benchmark segmentation drifted")
            items[domain].append({"id": record["id"], "bytes": record["bytes"], **{role: ids for role in models}})
    for role, manifest in models.items():
        folder = Path(manifest["path"])
        verify(folder / "model.safetensors", manifest["model_sha256"])
        verify(folder / "tokenizer.json", sha(base.TARGET / "tokenizer.json"))
        model = load_checkpoint(folder, device)
        if model.dtype != torch.bfloat16 or sum(w.numel() for w in model.parameters()) != PARAMETERS:
            raise ValueError("The loaded models must be stock tied BF16 Qwen2 with the exact common budget")
        results[role] = base.evaluate(model, items, plan["models"]["smol_mean"]["boundary_id"], role, device)
        print(role, "scored", sum(len(v) for v in results[role].values()), flush=True)
        del model
    seal(REPORT / "per_document.json", {"protocol_sha256": sha(LOCK),
         "archived_han_raw_sha256": sha(HAN / "per_document.json"),
         "archived_visible_han_raw_sha256": sha(HAN_VISIBLE / "per_document.json"), "rows": results})
    metrics, rng = {}, np.random.default_rng(20261219)
    for domain, docs in original["docs"].items():
        expected = [(r["id"],r["bytes"]) for r in docs]
        if any([(x["id"],x["bytes"]) for x in arm[domain]] != expected for arm in results.values()):
            raise ValueError("The frozen 96 documents are not perfectly byte-paired")
        bytes_ = np.array([r["bytes"] for r in docs])
        nll = {role: np.array([x["nll"] for x in raw[domain]]) for role,raw in results.items()}
        draws = rng.integers(len(docs), size=(10_000,len(docs)))
        def change(a,b):
            d = nll[a] - nll[b]
            return {"delta_bpb": float(d.sum() / (log(2)*bytes_.sum())),
                    "ci95": np.quantile(d[draws].sum(1)/(log(2)*bytes_[draws].sum(1)), [.025,.975]).tolist()}
        metrics[domain] = {"documents":len(docs), "bytes":int(bytes_.sum()),
                           "bpb": {k: float(v.sum()/(log(2)*bytes_.sum())) for k,v in nll.items()},
                           "tokens": {k: sum(x["tokens"] for x in v[domain]) for k,v in results.items()},
                           "paired": {role: {ref: change(role,ref) for ref in (role0,"direct_enabled","visible_same_4096_han")}
                                      for role in models}, "k64_minus_k16": change("omp_k64","omp_k16")}
    gate = {k: all(m["paired"][k][role0]["ci95"][1] < (0 if domain.endswith("_zh") else .02)
                   for domain,m in metrics.items()) for k in models}
    seals = {"protocol_sha256": sha(LOCK), "per_document_sha256": sha(REPORT / "per_document.json"),
             "artifacts_sha256": sha(REPORT / "artifacts.json"), "metrics": metrics, "same_original_gate_diagnostic": gate,
             "text_tokens_for_construction": 0, "construction_model_forwards": 0,
             "additional_donor_checkpoint_bytes_acquired": plan["donor"]["bytes"],
             "assessment_body_forwards": sum(len(v) for v in items.values())*len(models)}
    seal(REPORT / "summary.json", seals)
    print("Actual OMP paired result", gate, sha(REPORT / "summary.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    opts = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    plan = freeze()
    if opts.stage == "run":
        with Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = f"cuda:{GPU}"
            torch.cuda.set_device(GPU)
            manifest = build(plan, device)
            scores(plan, manifest, device)
