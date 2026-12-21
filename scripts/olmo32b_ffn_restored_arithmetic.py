"""Separate 32B FFN channel deletion from the BF16 GEMM shape change."""

import argparse
import fcntl
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import olmo32b_value_ffn_hybrid as parent
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

base, release = parent.base, parent.release
REPORT = parent.REPORT / "parent_shape_arithmetic"
ROLE = "all_ffn_parent_shape"


class RestoredFFNArithmetic:
    """Keep packed tensors as parameters and temporarily expand only the GEMM operands."""

    def __init__(self, model, intermediate_sizes, placement):
        self.entries = []
        capacity = {}
        for i, row in placement.items():
            mlp = model.model.layers[i].mlp
            device = mlp.down_proj.weight.device
            width = intermediate_sizes[i]
            keep = torch.ones(width, dtype=torch.bool)
            keep[row["removed"]] = False
            indices = keep.nonzero().flatten().to(device)
            if len(indices) != row["width"] or mlp.down_proj.in_features != len(indices):
                raise ValueError("The physical channel mask does not match the retained FFN")
            self.entries.append((mlp, width, indices))
            capacity[device] = max(capacity.get(device, 0), width*mlp.down_proj.out_features)
        self.scratch = {d: torch.empty(n, device=d, dtype=torch.bfloat16) for d, n in capacity.items()}

    def gate_or_up(self, module, width, indices, hidden):
        matrix = self.scratch[hidden.device][:width*module.weight.shape[1]].view(width, -1)
        matrix.zero_().index_copy_(0, indices, module.weight)
        return F.linear(hidden, matrix).index_select(-1, indices)

    def down(self, module, width, indices, hidden):
        matrix = self.scratch[hidden.device][:width*module.weight.shape[0]].view(-1, width)
        matrix.zero_().index_copy_(1, indices, module.weight)
        incoming = hidden.new_zeros((*hidden.shape[:-1], width)).index_copy_(-1, indices, hidden)
        return F.linear(incoming, matrix)

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            for mlp, width, ids in self.entries:
                for module in (mlp.gate_proj, mlp.up_proj):
                    stack.enter_context(patch.object(module, "forward", partial(self.gate_or_up, module, width, ids)))
                module = mlp.down_proj
                stack.enter_context(patch.object(module, "forward", partial(self.down, module, width, ids)))
            yield


def freeze(devices):
    source = base.REPORT / "protocol.json"
    build, outcome, old = (parent.REPORT / name for name in ("construction.json", "result.json", "protocol.json"))
    weights = release.read(build)["all_ffn"]["ffn"]
    native = release.read(outcome)["roles"]["all_ffn"]["development"]
    parent_shape = release.DEFAULT_PACKAGE / "overlay.json"
    placement = release.read(parent_shape)["ffn_widths"]
    native_paths = {k: parent.REPORT / "all_ffn" / "development" / f"{k}.jsonl" for k in native}
    if any(base.sha256(p) != native[k]["scores_sha256"] for k, p in native_paths.items()):
        raise ValueError("The earlier normal BF16 reference changed")
    files = (Path(__file__), Path(parent.__file__), build, outcome, old, source, parent_shape,
             release.DEFAULT_PACKAGE / "standalone.json")
    plan = {"devices": list(map(str, devices)), "split": 32, "source_sha256": {str(f): base.sha256(f) for f in files},
            "native_scores": {k: str(p) for k, p in native_paths.items()}, "physical_parameters": release.read(old)["parameters"],
            "native_parent_widths": placement, "compact_ffn": weights,
            "scope": "No train data, weights, mask or persisted size change. Recover only the directly preceding "
                     "4.045% anchor's pre-deletion GEMM dimensions and the positions of live FFN coordinates. "
                     "All newly deleted coordinates are exact zeros, with temporary weights, then use original "
                     "BF16 CUDA linear. Gate/up restore output row positions; down restores the reduced input width. "
                     "Keep all other paths identical. Compare matched native packed development scores and run the "
                     "original three held-outs only if both teacher PPL upper confidence limits are <=2%. "
                     "This separates finite-precision shape from mathematical deletion, without deployment speed claims."}
    REPORT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("The restored arithmetic experiment changed")
    if not lock.exists():
        base.save(lock, plan)
    return plan, release.read(source)


@torch.inference_mode()
def run(devices):
    plan, reference = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    receipt = plan["compact_ffn"]
    receipt["placement"] = {int(k): v for k, v in receipt["placement"].items()}
    with parent.shared.olmo_layer_rope(model), parent.installed_ffn(model, receipt, plan["physical_parameters"]):
        updated = RestoredFFNArithmetic(model, plan["native_parent_widths"], receipt["placement"])
        excerpts = [r[:128] for r in reference["calibration"]["frozen_input_tokens"][:2]]
        audit = []
        for example in excerpts:
            ids = torch.tensor([example], device=devices[0])
            native = model(ids, use_cache=False).logits
            with updated.active():
                restored = model(ids, use_cache=False).logits
            delta = restored.float() - native.float()
            audit.append({"content_tokens": len(example), "logical_elements": delta.numel(),
                          "different_bf16_elements": int((native.view(torch.int16) != restored.view(torch.int16)).sum()),
                          "same_argmax": int((native.argmax(-1) == restored.argmax(-1)).sum()),
                          "relative_l2": float(delta.norm()/native.float().norm()), "max_abs": float(delta.abs().max())})
        base.save(REPORT / "native_arithmetic_audit.json", {"early_forward_check": audit,
            "devices_scratch_bytes": {str(d): t.numel()*t.element_size() for d, t in updated.scratch.items()}})
        with updated.active(), patch.object(base, "REPORT", REPORT):
            dev = base.evaluate(model, tokenizer, reference, ROLE, "development")
            permitted = all(x["passes_2pct"] for x in dev.values())
            hold = base.evaluate(model, tokenizer, reference, ROLE, "holdout") if permitted else None
    paired = {k: base.compare(Path(plan["native_scores"][k]), REPORT / ROLE / "development" / f"{k}.jsonl")
              for k in dev}
    base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"), "development": dev,
              "holdout": hold, "vs_native_compact": paired, "passes_original_holdouts": hold is not None and
              all(row["passes_2pct"] for row in hold.values())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Choose two distinct GPUs")
    torch.set_num_threads(6)
    with ExitStack() as locks:
        for i in sorted(args.devices):
            lock = locks.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
