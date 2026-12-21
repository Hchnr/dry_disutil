"""Pay half of a fixed extra 32B budget in V/O and half in actual FFN channels."""

import argparse
import fcntl
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_adjoint_budget as shared
import olmo32b_value_ffn_signed_exchange as exchange
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

base, ranks, release = shared.base, shared.ranks, shared.release
REPORT = base.REPORT / "extra_value_ffn_hybrid_120"
OUT = base.OUT / "extra_value_ffn_hybrid_120"
VALUE_AXES = 1536
BLOCK = 16
CANDIDATES_PER_LAYER = 256
ROLES = {"hybrid": 3072, "all_ffn": 6144}


def freeze(devices):
    previous = ranks.report_path(120)
    source = base.REPORT / "protocol.json"
    books = base.REPORT / "pg19_training_context_fit_120" / "protocol.json"
    history = release.read(previous / "result.json")["roles"]["postnorm_allocated"]["development"]
    scores = {k: str(previous / "postnorm_allocated" / "development" / f"{k}.jsonl") for k in history}
    if any(base.sha256(Path(p)) != history[k]["scores_sha256"] for k, p in scores.items()):
        raise ValueError("The archived same-budget all-value control changed")
    construction = release.read(previous / "construction.json")["roles"]["postnorm_allocated"]
    parent = release.read(source)
    intrinsic = release.read(release.DEFAULT_PACKAGE / "config.json")["hidden_size"]
    parameters = construction["student_parameters"]
    if (parent["parent_parameters"] - 3 * intrinsic * ROLES["all_ffn"] != parameters or
        parent["parent_parameters"] - intrinsic * (3 * ROLES["hybrid"] + 6 * VALUE_AXES) != parameters):
        raise ValueError("The two hybrid payments do not exactly fit the frozen physical budget")
    metapaths = (Path(__file__), Path(exchange.__file__), Path(ranks.__file__), Path(shared.__file__),
                 source, books, previous / "construction.json", previous / "result.json",
                 release.DEFAULT_PACKAGE / "standalone.json")
    plan = {"roles": ROLES, "parameters": parameters, "intermediate_parameters": parameters + 3 * intrinsic * ROLES["hybrid"],
            "devices": list(map(str, devices)), "split": 32, "control_scores": scores, "axes": VALUE_AXES,
            "source_sha256": {str(p): base.sha256(p) for p in metapaths}, "block": BLOCK,
            "per_layer_limit": CANDIDATES_PER_LAYER, "books": release.read(books)["training"]["books"],
            "method": "From the admitted 4.045% physical anchor, remove 1,536 existing V/O axes plus 3,072 "
                      "existing FFN channels, or 6,144 existing FFN channels at the very same size. V/O uses "
                      "the original 2,048 WikiText fitting tokens and variable nested rank. On each arm's own "
                      "native physical V/O collect current FFN activations on those plus the existing two continuous "
                      "2,048-token training books. Rank only currently present FFN channels of local-attention layers "
                      "using squared native RMSNorm tangent response, with half of the worst document added to "
                      "the mean. Pay with complete blocks of 16 and at most 256 channels per layer. No gradient "
                      "or additional trainable weights. The parent preserved all previously cut FFN coordinates; "
                      "the new slices can only remove the still-live ones. Global layers remain identical.",
            "gate": "Pinned teacher-paired two-domain +2% PPL upper bounds, followed by the three original independent holdouts."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    first_attempt = REPORT / "missing_fold_argument_protocol.json"
    if first_attempt.exists():
        original_attempt = release.read(first_attempt)
        changed = {key for key in plan if plan[key] != original_attempt.get(key)}
        if changed != {"source_sha256"} or any(plan["source_sha256"][name] != digest
                for name, digest in original_attempt["source_sha256"].items() if name != str(Path(__file__))):
            raise ValueError("Only the failed value export call changed for this replay")
        plan["initial_load_attempt_sha256"] = base.sha256(first_attempt)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("The two-arm budget-for-capacity test is already frozen")
    if not lock.exists():
        base.save(lock, plan)
    return parent, plan


def allocate_values(model, reference, plan, device):
    moments = ranks.collect_document_cov(model, reference, device)
    bases, costs = {}, []
    for i, samples in moments.items():
        layer, _, o = ranks.original_vo(model, i)
        o = o * layer.post_attention_layernorm.weight.double()[None, None, :, None]
        a, b, risk = ranks.basis_and_risk(torch.stack(samples).to(o.device), (o.mT @ o).sum(1))
        bases[i] = a, b
        costs.append(torch.stack([risk[:, width:].sum(-1) for width in ranks.OPTIONS], dim=1).cpu())
    chosen, proxy = ranks.allocate(torch.cat(costs).numpy(), VALUE_AXES // ranks.STRIDE)
    widths = {i: chosen[j*base.VALUE_HEADS:(j+1)*base.VALUE_HEADS] for j, i in enumerate(bases)}
    with patch.object(shared, "OUT", OUT):
        receipt = shared.export(model, {**plan, "parameters": plan["intermediate_parameters"]},
                                bases, widths, "hybrid_value")
    return receipt, proxy


def collect_ffn(model, windows, layers, device):
    rows = {i: [] for i in layers}

    def capture(i, module, args, output):
        checks = []
        hidden = args[0].float().flatten(0, 1)
        output = output.flatten(0, 1)
        rms = model.model.layers[i].post_feedforward_layernorm
        columns = module.weight.float()
        for begin in range(0, len(hidden), 256):
            stop = min(begin + 256, len(hidden))
            weight = exchange.branch_norm(output[begin:stop], columns, rms)
            checks.append((hidden[begin:stop].square() * weight).sum(0))
        row = (torch.stack(checks).sum(0) / len(hidden)).cpu()
        if not row.isfinite().all():
            raise ValueError("Nonfinite real FFN response")
        rows[i].append(row)

    with ExitStack() as stack:
        for i in rows:
            proj = model.model.layers[i].mlp.down_proj
            stack.callback(proj.register_forward_hook(partial(capture, i)).remove)
        for values in windows:
            model.model(input_ids=torch.tensor([values], device=device), use_cache=False)
            print("Measured native OLMo FFN response", len(values), flush=True)
    return rows


def choose(rows, paid):
    blocks = []
    for i, observations in rows.items():
        data = torch.stack(observations)
        risk = data.mean(0) + 0.5 * data.amax(0)
        order = risk.argsort(stable=True)[:CANDIDATES_PER_LAYER]
        blocks.extend((float(risk[group].sum()), i, group) for group in order.split(BLOCK))
    removal = {}
    for _, i, ids in sorted(blocks, key=lambda row: (row[0], row[1]))[:paid // BLOCK]:
        removal.setdefault(i, []).extend(ids.tolist())
    if sum(map(len, removal.values())) != paid:
        raise ValueError("Failed to pay the exact physical FFN budget")
    return removal


def export_ffn(model, removal, role):
    data, metadata = {}, {}
    for i, ids in removal.items():
        mlp = model.model.layers[i].mlp
        keep = torch.ones(mlp.down_proj.in_features, dtype=torch.bool)
        keep[ids] = False
        metadata[i] = {"removed": sorted(ids), "width": int(keep.sum())}
        indices = keep.nonzero().flatten().to(mlp.down_proj.weight.device)
        for side in exchange.SIDE:
            module = getattr(mlp, side + "_proj")
            data[exchange.name(i, side)] = module.weight.index_select(1 if side == "down" else 0, indices).cpu().contiguous()
    path = OUT / f"{role}.safetensors"
    save_file(data, path, metadata={"format": "pt"})
    with safe_open(path, framework="pt", device="cpu") as disk:
        if any(not disk.get_tensor(name).view(torch.uint16).equal(tensor.view(torch.uint16))
               for name, tensor in data.items()):
            raise ValueError("The native BF16 packed FFN did not round-trip")
    return {"path": str(path), "sha256": base.sha256(path), "placement": metadata}


@contextmanager
def installed_ffn(model, receipt, count):
    if base.sha256(Path(receipt["path"])) != receipt["sha256"]:
        raise ValueError("The experiment's FFN factors changed")
    with safe_open(receipt["path"], framework="pt", device="cpu") as weights, ExitStack() as stack:
        for i, row in receipt["placement"].items():
            mlp = model.model.layers[i].mlp
            for side in exchange.SIDE:
                layer = getattr(mlp, side + "_proj")
                weight = weights.get_tensor(exchange.name(i, side)).to(layer.weight.device)
                stack.enter_context(patch.object(layer, "weight", torch.nn.Parameter(weight, requires_grad=False)))
                stack.enter_context(patch.object(layer, "in_features", weight.shape[1]))
                stack.enter_context(patch.object(layer, "out_features", weight.shape[0]))
            stack.enter_context(patch.object(mlp, "intermediate_size", row["width"]))
        if sum(p.numel() for p in model.parameters()) != count:
            raise ValueError("The installed hybrid has the wrong physical parameter count")
        yield


@torch.inference_mode()
def run(devices):
    reference, plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    windows = reference["calibration"]["frozen_input_tokens"] + [book["ids"] for book in plan["books"]]
    layers = reference["local_zero_based_layers"]
    results, construction = {}, {}
    with shared.olmo_layer_rope(model):
        value, proxy = allocate_values(model, reference, plan, devices[0])
        for role, channels in ROLES.items():
            started = monotonic()
            with ranks.installed(model, value) if role == "hybrid" else nullcontext():
                actual = collect_ffn(model, windows, layers, devices[0])
                ffn = export_ffn(model, choose(actual, channels), role)
                construction[role] = {"ffn": ffn, "value": value if role == "hybrid" else None,
                                      "value_proxy": proxy if role == "hybrid" else None,
                                      "ffn_capture_construct_seconds": monotonic() - started}
                base.save(REPORT / "construction.json", construction)
                with installed_ffn(model, ffn, plan["parameters"]), patch.object(base, "REPORT", REPORT):
                    dev = base.evaluate(model, tokenizer, reference, role, "development")
                    admitted = all(row["passes_2pct"] for row in dev.values())
                    hold = base.evaluate(model, tokenizer, reference, role, "holdout") if admitted else None
            comparisons = {k: shared.compare(Path(plan["control_scores"][k]), REPORT / role / "development" /
                                             f"{k}.jsonl") for k in dev}
            results[role] = {"development": dev, "holdout": hold, "against_all_value": comparisons,
                             "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())}
            base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"), "roles": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for i in sorted(args.devices):
            lease = leases.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
