"""Put path-selective residuals into existing SwiGLU channels of the dense receiver."""

import argparse
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder
from scripts import olmo31_action_margin_writeback as margins
from scripts import olmo31_full_outcome_transfer as originals
from scripts import olmo31_full_path_null_merge as recording
from scripts import olmo31_native_branch_fold as dense
from scripts import olmo31_reachable_fork_merge as reach
from scripts import olmo31_whole_teacher_null_merge as authors

io, trial, native = dense.io, dense.trial, dense.native
REPORT, WORK = dense.REPORT, dense.WORK
LOCK = REPORT / "fold_protocol.json"
GATE_LEVEL = 6.0
NATIVE_MARGIN = 0.0625
STEM = "model.layers.31.mlp."
MATRICES = tuple(STEM + k + ".weight" for k in ("gate_proj", "up_proj", "down_proj"))


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    plan = dense.freeze()
    prior = margins.freeze()
    source_file = REPORT / "dense_causes.json"
    if not source_file.exists():
        raise ValueError("Dense single-action causal verification has not finished")
    discovery = trial.read(source_file)
    io.verify(dense.LOCK, discovery["protocol_sha256"])
    io.verify(WORK / "dense_raw.json", discovery["raw_sha256"])
    cases = [entry for entry in discovery["events"].values() if entry["verified"]]
    if {q["domain"] for q in cases} != {"math", "code"}:
        raise ValueError("Dense causal evidence did not cover both math and program execution")
    forbidden = {q["id"] for queue in (*plan["discovery"].values(), *plan["guard"].values()) for q in queue}
    author_check = {d: [q for q in values if q["id"] not in forbidden] for d, values in prior["author_check"].items()}
    if min(map(len, author_check.values())) < 6:
        raise ValueError("Insufficient disjoint held-author math or code examples")
    files = (Path(__file__), Path(recording.__file__), Path(margins.__file__), dense.LOCK, margins.LOCK,
             source_file, WORK / "dense_raw.json", Path(prior["originals"]["guard"]))
    protocol = plan | {"pins": {str(p): io.sha(p) for p in files}, "positives": cases, "author_check": author_check,
                       "original_guard": prior["originals"]["guard"], "matrices": MATRICES,
                       "native_target_margin": NATIVE_MARGIN, "gate_level": GATE_LEVEL,
                       "construction": "Retire one original last-block SwiGLU channel per verified action, ranked by "
                                       "RMS of actual guard activations times original down-column L2 norm. Solve one "
                                       "homogeneous minimum-norm separator per verified input, at least +6 pre-SiLU "
                                       "at the positive state, at most -6 at every original guard and other positive. "
                                       "Set its linear up row to unit response at its positive. Solve the down columns "
                                       "jointly using BF16 source activations and restoring the retired response. "
                                       "Each target residual comes from the exact existing last-block output-to-logit map.",
                       "controls": "Retired uses the same selected columns with zero down response. Permuted keeps "
                                   "candidate gate and up rows, cyclically exchanges the final down-column directions "
                                   "and matches every column's BF16 norm. None changes parameter count or architecture.",
                       "admission": "Both domains must exhibit a positive native source margin and source recovery, "
                                    "all original successful guards must remain successful, and disjoint held authors "
                                    "must have at least a new native-EOS or executed success per domain without losing "
                                    "any prior success. Before independent evaluation, the corresponding complete "
                                    "teacher must reproduce each claimed new held capability."}
    io.write_json(LOCK, protocol)
    return protocol


class FoldRecorder(recording.LayerRecorder):
    def __init__(self, model, device, context, keep_history):
        super().__init__(model, device, context, False)
        if keep_history:
            mlp = model.model.layers[-1].mlp
            width = mlp.gate_proj.in_features + mlp.down_proj.in_features
            self.history = torch.empty((native.BATCH, context, width), device=device, dtype=model.dtype)

    def prefill(self, seq, slots):
        logits = Decoder.prefill(self, seq, slots)
        for j, (slot, ids) in enumerate(zip(slots, seq, strict=True)):
            if self.history is not None:
                self.history[slot, :len(ids)] = torch.cat([self.payload[k][j, :len(ids)]
                                                         for k in ("residual", "activation")], dim=-1)
            if self.source_at.get(slot) == len(ids) - 1:
                self.save(slot, logits[j], *(self.payload[k][j, len(ids) - 1]
                                             for k in ("activation", "residual", "down")))
        return logits

    def step(self, ids, lengths):
        if self.history is None:
            return super().step(ids, lengths)
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(ids, dtype=torch.long))
        self.graph.replay()
        actions, _, inputs, residuals, _ = self.output
        pos = torch.where(self.position > 0, self.position, self.context - 1).long()
        self.history[self.slots.long(), pos] = torch.cat((residuals[:, 0], inputs[:, 0]), dim=-1)
        return actions.tolist()


def collect(model, tok, plan):
    raw = trial.read(WORK / "dense_raw.json")["rows"]
    guard = reach.read_pinned(Path(plan["original_guard"]), originals.LOCK)
    states, frames = [], {}
    with patch.object(recording, "LayerRecorder", FoldRecorder):
        for domain in plan["guard"]:
            choices = {p["id"]: p for p in plan["positives"] if p["domain"] == domain}
            found, _, source_len = recording.record(model, tok, plan, plan["discovery"][domain], domain,
                                                     raw[domain]["original"], source=choices)
            _, original, guard_len = recording.record(model, tok, plan, plan["guard"][domain], domain,
                                                       guard[domain], history=True)
            frames.update(found)
            states.extend(original)
            print("dense last-layer inputs", domain, len(found), sum(source_len.values()), sum(guard_len.values()), flush=True)
    if len(frames) != len(plan["positives"]):
        raise ValueError("A causally verified input is missing")
    return guard, torch.cat(states), frames


def latent_gates(positive, negatives):
    output, operations = [], []
    indices = torch.arange(len(positive), device=positive.device)
    for i, row in enumerate(positive):
        directions = torch.cat((row[None], -positive[indices != i], -negatives))
        thresholds = torch.full((len(directions),), GATE_LEVEL, device=positive.device)
        gate, audit = margins.solve_cone(directions, thresholds)
        output.append(gate.bfloat16())
        operations.append(audit)
    gate = torch.stack(output)
    strengths = (positive @ gate.float().T).diag()
    negative_max = (negatives @ gate.float().T).amax(0)
    return gate, operations, strengths, negative_max


@torch.no_grad()
def construct(model, data, frames, plan):
    weights = [model.get_parameter(key).detach() for key in MATRICES]
    old_gate, old_up, old_down = weights
    split = old_gate.shape[1]
    protected, active = data[:, :split].float(), data[:, split:].float()
    sources = [frames[row["id"]] for row in plan["positives"]]
    inputs = torch.stack([row["residual"] for row in sources]).float()
    count = len(inputs)
    rank = active.square().mean(0).sqrt() * old_down.float().norm(dim=0)
    columns = rank.argsort(stable=True)[:count]
    directions, local = [], []
    with torch.enable_grad(), patch.object(recording, "MARGIN", NATIVE_MARGIN):
        for row, src in zip(plan["positives"], sources, strict=True):
            change, audit = recording.target_residual(model, src, row | {"chosen": row["alternative"], "rival": row["winner"]})
            if change is None:
                raise ValueError(f"The last-block source could not reach a positive outcome margin: {audit}")
            directions.append(change)
            local.append(audit)
    gate, search, strengths, guard_max = latent_gates(inputs, protected)
    if not (strengths > 0).all() or not (guard_max < 0).all():
        raise ValueError("BF16 gate lost positive/negative separation")
    up = (inputs / inputs.square().sum(1, keepdim=True)).bfloat16()
    # Reuse the original BF16 per-channel activation arithmetic before solving the output vectors jointly.
    gate_values = F.linear(inputs.bfloat16(), gate)
    up_values = F.linear(inputs.bfloat16(), up)
    activations = (F.silu(gate_values) * up_values).double()
    original_activations = torch.stack([row["activation"] for row in sources]).index_select(1, columns).float()
    retired = original_activations @ old_down.index_select(1, columns).float().T
    target = torch.stack(directions) + retired
    coefficients = torch.linalg.solve(activations, target.double()).T.bfloat16().contiguous()
    alternative = coefficients.roll(1, dims=1).float()
    alternative = (alternative * (coefficients.float().norm(dim=0) / alternative.norm(dim=0))).bfloat16()
    projection = (activations.float() @ coefficients.float().T - target).norm(dim=1)
    diagnostics = {"chosen_channels": columns.tolist(), "guard_positions": len(protected), "source_count": count,
                   "old_guard_channel_weighted_rms": rank[columns].tolist(), "local_margin_targets": local,
                   "gate_search": search, "gate_at_positive": strengths.tolist(), "gate_maximum_on_guard": guard_max.tolist(),
                   "removed_direction_norm_on_source": retired.norm(dim=1).tolist(),
                   "source_residual_error_after_bf16": projection.tolist(),
                   "candidate_column_norm": coefficients.float().norm(dim=0).tolist(),
                   "permuted_column_norm": alternative.float().norm(dim=0).tolist()}
    return columns, gate, up, coefficients, alternative, diagnostics


def changes(original, tested):
    gains, losses = {}, {}
    for domain, rows in tested.items():
        gains[domain] = [k for k, row in rows.items() if row["pass"] and row["finish"] == "eos" and not original[domain][k]["pass"]]
        losses[domain] = [k for k, row in rows.items() if original[domain][k]["pass"] and not row["pass"]]
    return gains, losses


def run(plan, device):
    torch.set_float32_matmul_precision("highest")
    model, tok = native.load_model(plan["anchor"], device)
    model.requires_grad_(False)
    guard, data, frames = collect(model, tok, plan)
    columns, gate, up, down, permuted, note = construct(model, data, frames, plan)
    io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **note})
    print("folded candidate states", note, flush=True)
    del data, frames
    gc.collect()
    torch.cuda.empty_cache()
    before = authors.free_run(model, tok, plan, "author_check")
    io.write_json(WORK / "fold_anchor_author_raw.json", {"protocol_sha256": io.sha(LOCK), "rows": before})
    # Keep the graph and all tensor shapes identical across the three interventions.
    models = {name: model.get_parameter(name) for name in MATRICES}
    original_gate = models[MATRICES[0]].index_select(0, columns)
    original_up = models[MATRICES[1]].index_select(0, columns)
    original_down = models[MATRICES[2]].index_select(1, columns)
    variants = {"candidate": (gate, up, down), "retired": (original_gate, original_up, torch.zeros_like(original_down)),
                "permuted": (gate, up, permuted)}
    targets = {row["id"]: row for row in plan["positives"]}
    witnessed = [row | {"chosen": row["alternative"], "rival": row["winner"]} for row in plan["positives"]]
    variants_out = {}
    for name, (gg, uu, dd) in variants.items():
        with torch.no_grad():
            models[MATRICES[0]].index_copy_(0, columns, gg)
            models[MATRICES[1]].index_copy_(0, columns, uu)
            models[MATRICES[2]].index_copy_(1, columns, dd)
        native_actions = {}
        for domain, rows in plan["discovery"].items():
            native_actions.update(recording.native_actions(model, plan, domain, rows, witnessed))
        fitted = authors.free_run(model, tok, plan, "discovery")
        protected = authors.free_run(model, tok, plan, "guard")
        held = authors.free_run(model, tok, plan, "author_check")
        improvements, losses = changes(before, held)
        guard_losses = {d: [k for k, row in out.items() if guard[d][k]["pass"] and not row["pass"]]
                        for d, out in protected.items()}
        recoveries = {d: [k for k, row in run.items() if k in targets and row["pass"] and row["finish"] == "eos"]
                      for d, run in fitted.items()}
        actual = {d: [k for k in recoveries[d] if native_actions[k]["same_expected_action"] and native_actions[k]["margin"] > 0]
                  for d in recoveries}
        exact = {d: sum(reach.equal_path(guard[d][k], row) for k, row in out.items()) for d, out in protected.items()}
        dose = {MATRICES[0]: float((gg.float() - original_gate.float()).square().sum()),
                MATRICES[1]: float((uu.float() - original_up.float()).square().sum()),
                MATRICES[2]: float((dd.float() - original_down.float()).square().sum())}
        raw = WORK / f"fold_{name}_author_raw.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "validation": held, "guard": protected, "construction": fitted})
        score = {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw), "held_gains": improvements,
                 "held_losses": losses, "guard_losses": guard_losses, "source_recoveries": recoveries,
                 "source_recoveries_with_target_margin": actual, "exact_guard_trajectories": exact,
                 "author_scores": {d: sum(x["pass"] for x in out.values()) for d, out in held.items()},
                 "source_margins": native_actions, "dose": dose}
        io.write_json(REPORT / f"fold_{name}_author.json", score)
        variants_out[name] = score
        print(name, score, flush=True)
        if name != "retired":
            with patch.multiple(trial, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
                trial.physical_copy("fold_" + name, plan["anchor"], {k: w.detach().cpu() for k, w in models.items()}, dose)
    candidate = variants_out["candidate"]
    qualified_original = (all(candidate["source_recoveries_with_target_margin"].values())
                          and not any(candidate["guard_losses"].values())
                          and not any(candidate["held_losses"].values()) and all(candidate["held_gains"].values()))
    teachers = {}
    if qualified_original:
        del model, models
        gc.collect()
        torch.cuda.empty_cache()
        teacher_roles = {"math": "math31", "code": "code31"}
        for domain, role in teacher_roles.items():
            teacher, tokenizer = native.load_model(plan["models"][role], device)
            relevant = [q for q in plan["author_check"][domain] if q["id"] in candidate["held_gains"][domain]]
            judged = originals.captured_run(teacher, tokenizer, plan, relevant, domain)
            teachers[domain] = [k for k, row in judged.items() if row["pass"] and row["finish"] == "eos"]
            del teacher
            gc.collect()
            torch.cuda.empty_cache()
    io.write_json(REPORT / "fold_admission.json", {"protocol_sha256": io.sha(LOCK), "author_gate": qualified_original,
                                                 "same_prompt_full_teacher_success": teachers,
                                                 "admitted": qualified_original and all(teachers.values())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    protocol = freeze()
    print("frozen dense SwiGLU action fold", io.sha(LOCK), flush=True)
    if not args.freeze_only:
        with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            run(protocol, device)
