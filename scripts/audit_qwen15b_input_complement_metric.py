"""Ablate the QKV metric and projection under matched input-row displacement."""

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path

import numpy as np
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace import SubspaceInput
from scripts import replay_qwen15b_ffn_input_complement as replay
from scripts import score_qwen15b_ffn_input_complement as method

REPORT = method.REPORT / "metric_ablation"
METHODS = ("qkv", "euclidean_dose", "direct_dose", "original")


class MatchedComplement(method.InputComplement):
    def __init__(self, previous, head, projection, reference):
        super().__init__(previous, head, projection)
        object.__setattr__(self, "_reference", reference)

    def supplement(self, native_rows, physical_tail):
        qkv = self._reference.supplement(native_rows, physical_tail).float() - native_rows.float()
        proposed = super().supplement(native_rows, physical_tail)
        move = proposed.float() - native_rows.float()
        base_norm = move.norm(dim=1)
        wanted = qkv.norm(dim=1)
        scaled = move * (wanted / base_norm.clamp_min(1e-20))[:, None]
        return (native_rows.float() + scaled).bfloat16()


def freeze():
    protocol, cases, mapping = replay.frozen()
    base = method.REPORT / "construction.json"
    accepted = method.REPORT / "general_quality/quality_gate_decisions.json"
    plan = {"method_protocol_sha256": sha256(method.REPORT / "plan.json"),
            "already_qualified_physical_sha256": protocol["start"]["files"]["model.safetensors"],
            "construction_sha256": sha256(base), "qualification_sha256": sha256(accepted),
            "source_sha256": sha256(Path(__file__)), "cases": {k: len(v) for k, v in cases.items()},
            "methods": list(METHODS), "scope": "Use the existing frozen Chinese exposure documents and the same "
            "learned tensors. No data or outcomes are used to fit any arm. Compare the approved QKV metric to "
            "Euclidean residual projection or direct residual addition. Match the norm of the actual rounded "
            "approved input update for each row, then round both alternatives to BF16. Record actual remaining "
            "dose difference instead of asserting perfect equality after rounding. Avoided prefixes must retain "
            "the exact same NLL. This is a mechanism study on known evaluation documents, not a model-selection gate."}
    location = REPORT / "protocol.json"
    if location.exists() and method.read(location) != plan:
        raise ValueError("A frozen comparison input changed")
    if not location.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        save(location, plan)
    return plan, protocol, cases, mapping


@contextmanager
def input_mode(model, source):
    saved = model.get_input_embeddings()
    model.set_input_embeddings(source)
    try:
        yield model
    finally:
        model.set_input_embeddings(saved)


def compare(raw, pairs, mapping):
    approximate = np.asarray(mapping["tail_to_prototype"]) >= mapping["physical_size"]
    scopes = {}
    kept = 0
    for group, cases in pairs.items():
        for name, ids in cases:
            n = np.asarray(ids)
            prefix = np.maximum.accumulate(approximate[n[:-1]])
            target = approximate[n[1:]]
            loss = {role: result[group][name] for role, result in raw.items()}
            for reference in METHODS[:-1]:
                if not np.array_equal(loss[reference][~prefix], loss["original"][~prefix]):
                    raise ValueError(f"An unchanged-prefix position differs: {reference}/{name}")
            kept += int((~prefix).sum())
            fields = {"whole": np.ones(len(target), dtype=bool), "downstream_exact": prefix & ~target,
                      "approximate_target": target}
            for kind, mask in fields.items():
                if mask.any():
                    bucket = scopes.setdefault((group, kind), [])
                    bucket.append({"id": name, "tokens": int(mask.sum()), **{
                        role: float(values[mask].sum(dtype=np.float64)) for role, values in loss.items()}})
    out = []
    for (group, kind), rows in scopes.items():
        for ref in METHODS[1:]:
            arrays = lambda key: [{"id": r["id"], "tokens": r["tokens"], "nll": r[key]} for r in rows]
            _, p, lo, hi = method.relative(arrays("qkv"), arrays(ref))
            out.append({"cohort": group, "scope": kind, "reference": ref, "documents": len(rows),
                        "targets": sum(r["tokens"] for r in rows), "pct": p, "low": lo, "high": hi})
    return scopes, out, kept


@torch.inference_mode()
def run(device):
    plan, protocol, cases, mapping = freeze()
    if (REPORT / "results.json").exists():
        return
    checkpoint = protocol["start"]
    method.check_files(Path(checkpoint["path"]), checkpoint["files"])
    model = method.base.native(device)
    preserved = {name: t.data_ptr() for name, t in model.named_parameters()}
    original = model.get_input_embeddings()
    head = model.get_output_embeddings()
    method.install(model)
    reference = model.get_input_embeddings()
    baseline = original.basis.double()
    plain_right = torch.linalg.solve(baseline @ baseline.T, baseline).T.float().contiguous()
    euclidean = MatchedComplement(original, head, plain_right, reference)
    direct = MatchedComplement(original, head, torch.zeros_like(plain_right), reference)
    modes = dict(zip(METHODS, (reference, euclidean, direct, original), strict=True))
    groups = method.factorial.packed_history.inputs(cases)
    raw, doses = {}, {}
    physical = len(reference.weight)
    logical = torch.arange(len(reference.logical_rows), device=reference.logical_rows.device)
    mask = reference.logical_rows >= physical
    values = reference.logical_rows[mask] - physical
    order = values.argsort(stable=True)
    sorted_values = values[order]
    keep = torch.cat((torch.ones(1, dtype=torch.bool, device=values.device), sorted_values[1:] != sorted_values[:-1]))
    near = logical[mask][order[keep]]
    if len(near) != len(reference.coefficients):
        raise ValueError("Incomplete representative near-token physical row sweep")
    for role, source in modes.items():
        difference = []
        with input_mode(model, source):
            if (preserved != {name: t.data_ptr() for name, t in model.named_parameters()}
                    or model.get_output_embeddings() is not head):
                raise ValueError("Learned tensors or output head changed")
            raw[role] = method.factorial.score_all(model, groups)
            for batch in near.split(256):
                prev = SubspaceInput.forward(reference, batch).float()
                desired = (reference(batch).float() - prev).norm(dim=1)
                observed = (source(batch).float() - prev).norm(dim=1)
                difference.append((observed - desired).abs() / desired.clamp_min(1e-12))
        row_error = torch.cat(difference)
        quantiles = torch.tensor([.50, .95, .99, 1.], device=row_error.device)
        doses[role] = {"per_row_relative_norm_error_p50_p95_p99_max": torch.quantile(row_error, quantiles).tolist()}
        print(role, doses[role], flush=True)
    scopes, contrasts, positions = compare(raw, cases, mapping)
    method.save_csv(REPORT / "paired.csv", contrasts)
    method.save_csv(REPORT / "per_document.csv", [dict(cohort=group, scope=scope, **row)
                                                  for (group, scope), rows in scopes.items() for row in rows])
    save(REPORT / "results.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "arm_dose_errors": doses,
                                   "exact_no_compressed_input_positions": positions, "contrast": contrasts})
    print([r for r in contrasts if r["cohort"] == "zh_exposed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=6)
    args = parser.parse_args()
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease")
    with lease.open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(8)
        torch.cuda.set_device(args.device)
        torch.set_float32_matmul_precision("highest")
        run(f"cuda:{args.device}")
