"""Write two verified action preferences into native BF16 under complete path inequalities."""

import argparse
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_gsm_train_blind128 as archived_math
from scripts import olmo31_full_outcome_transfer as outcomes
from scripts import olmo31_functional_null_merge as prior
from scripts import olmo31_outcome_window_writeback as source_run
from scripts import olmo31_reachable_fork_merge as reach
from scripts import olmo31_whole_teacher_null_merge as authors

REPORT = prior.REPORT.parent / "action_margin_writeback"
WORK = prior.WORK.parent / "olmo31_action_margin_writeback"
LOCK = REPORT / "protocol.json"
HEAD = "lm_head.weight"
LIMIT, MATCH = 0.015, 0.005
io, trial, native = reach.io, reach.trial, reach.native


def disjoint_authors(earlier, validation):
    forbidden = {q["id"] for tag in ("construction", "guard") for rows in earlier[tag].values() for q in rows}
    result = {d: [q for q in rows if q["id"] not in forbidden] for d, rows in validation["author_check"].items()}
    gsm = trial.read(archived_math.LOCK)
    files = [archived_math.WORK / f"{name}.json" for name in ("fixed_masked", "math31", "code31")]
    anchor, *teachers = [authors.raw_rows(f, archived_math.LOCK) for f in files]

    def passes(q, raw):
        return raw["finish"] == "eos" and native.external.correct("math", q, raw["text"])[0]

    def priority(q):
        return hashlib.sha256(f"native-action-inequality/{q['id']}".encode()).digest()

    # Use historical grades only to supply disjoint specialist-supported author cases.
    known = forbidden | {q["id"] for q in result["math"]}
    for teacher in teachers:
        pool = sorted((q for q in gsm["cases"] if q["id"] not in known
                       and passes(q, teacher[q["id"]]) and not passes(q, anchor[q["id"]])), key=priority)
        if len(pool) < 3:
            raise ValueError("Insufficient disjoint specialist-supported GSM author examples")
        result["math"].extend(q | {"archived_specialist_only": True} for q in pool[:3])
        known.update(q["id"] for q in pool[:3])
    return result, (archived_math.LOCK, *files)


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    earlier = prior.freeze()
    validation = authors.freeze()
    if earlier["anchor"] != validation["anchor"] or earlier["guard"] != validation["guard"]:
        raise ValueError("The verified actions and the independent authors must use the same receiver")
    confirmed = earlier["verified"]
    if len(confirmed) != 2 or {row["domain"] for row in confirmed} != {"math", "code"}:
        raise ValueError("Expected the two previously verified functional actions")
    author_check, author_pins = disjoint_authors(earlier, validation)
    paths = (Path(__file__), prior.LOCK, authors.LOCK, outcomes.LOCK, source_run.LOCK,
             Path(earlier["originals"]["guard"]), Path(earlier["originals"]["fixed_masked"]),
             Path("src/drydistill/olmo_decode.py"), Path(native.__file__), *author_pins)
    plan = {k: earlier[k] for k in ("anchor", "models", "construction", "guard", "originals", "verified",
                                   "stops", "parameters")}
    plan |= {"pins": {str(p): io.sha(p) for p in paths}, "author_check": author_check,
             "edit_rows": sorted({row["chosen"] for row in confirmed}), "tensor": HEAD,
             "margin": earlier["selection"]["target_native_margin"], "maximum_row_relative_l2": LIMIT,
             "control_relative_row_dose_tolerance": MATCH,
             "rule": "Solve minimum squared motion in two existing output rows. On verified source states, impose "
                     "the previous positive margin against every potentially changed competitor. On all actual original "
                     "guard decisions, constrain the native winner to retain at least half its original winning margin "
                     "up to 0.02, including true EOS. Zero original margin stays nonnegative. The best untouched row "
                     "represents all untouched competitors. Use at most four coefficient corrections for physical BF16 "
                     "rounding on the same construction states. Require exact native replay of the original winners.",
             "control": "Identical source inequalities, optimizer, row cap and BF16 dose, without guard inequalities.",
             "admission": "Recover both verified functional cases naturally with EOS, retain all ten original successful "
                          "author trajectories exactly, and the held-author rule requiring a new specialist-supported "
                          "success per domain with no lost original success. An independent panel must be disjoint from all "
                          "these authors and previous independent panels, fixed before reading any of its outcomes."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


class ReadoutRecorder(Decoder):
    def __init__(self, model, context, edited):
        device = next(model.parameters()).device
        self.edited = torch.tensor(edited, dtype=torch.long, device=device)
        self.width = len(edited) + 1
        self.states = torch.empty(native.BATCH, context, model.config.hidden_size, device=device, dtype=model.dtype)
        self.scores = torch.empty(native.BATCH, context, self.width, device=device, dtype=model.dtype)
        self.winners = torch.empty(native.BATCH, context, device=device, dtype=torch.long)
        self.unchanged = torch.empty_like(self.winners)
        self.hook = model.lm_head.register_forward_pre_hook(self.capture_hidden)
        try:
            super().__init__(model, batch=native.BATCH, context=context)
        except BaseException:
            self.hook.remove()
            raise

    def capture_hidden(self, _module, inputs):
        self.hidden = inputs[0]

    def frame(self, logits):
        unchanged_score, unchanged_id = logits.index_fill(-1, self.edited, -torch.inf).max(-1)
        scores = torch.cat([logits.index_select(-1, self.edited), unchanged_score[:, None]], dim=-1)
        return logits.argmax(-1), self.hidden, scores, unchanged_id

    def _step(self):
        return self.frame(self.forward(self.token, self.slots, self.position))

    def save_at(self, slots, positions, frame):
        winners, hidden, logits, unchanged = frame
        self.states[slots, positions] = hidden
        self.scores[slots, positions] = logits
        self.winners[slots, positions] = winners
        self.unchanged[slots, positions] = unchanged

    def prefill(self, seq, slots):
        logits = super().prefill(seq, slots)
        where = torch.tensor(slots, device=self.device)
        lengths = torch.tensor([len(ids) - 1 for ids in seq], device=self.device)
        self.save_at(where, lengths, self.frame(logits))
        return logits

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        where = torch.where(self.position > 0, self.position, self.context - 1).long()
        self.save_at(self.slots.long(), where, self.output)
        return self.output[0].tolist()

    def trail(self, slot, positions):
        return tuple(x[slot, positions].clone() for x in (self.states, self.scores, self.winners, self.unchanged))


@torch.inference_mode()
def capture(model, tok, plan, domain, queue, archived, requested=None):
    cap = native.CAPS[domain]
    context = ((max(len(q["input_ids"]) for q in queue) + cap + 127) // 128) * 128
    sources, records = {}, []
    with decoder_layer_rope():
        decoder = ReadoutRecorder(model, context, plan["edit_rows"])
        try:
            for at in range(0, len(queue), native.BATCH):
                block = queue[at:at + native.BATCH]
                slots = {q["id"]: i for i, q in enumerate(block)}
                witness = native.external.WitnessTokenizer(tok)
                items = [(q, q["input_ids"], cap) for q in block]
                for q, _, count, finish in decoder.generate(items, plan["stops"], witness, lambda *_: False):
                    key, original = q["id"], archived[q["id"]]
                    if not reach.equal_path({"tokens": list(witness.ids), "finish": finish}, original):
                        raise ValueError(f"The original native path did not replay for {key}")
                    first = len(q["input_ids"]) - 1
                    if requested is not None:
                        if key in requested:
                            sources[key] = decoder.trail(slots[key], slice(first + requested[key], first + requested[key] + 1))
                    else:
                        record = decoder.trail(slots[key], slice(first, first + count + (finish == "eos")))
                        expected = original["tokens"] + ([original["actual_stop"]] if finish == "eos" else [])
                        if record[2].tolist() != expected:
                            raise ValueError(f"The complete protected decision log differs for {key}")
                        records.append(record)
        finally:
            decoder.hook.remove()
    return sources, records


def inequalities(records, n_edit, target, margin):
    features, logits, winners, unchanged = records
    width = features.shape[-1]
    edit_ids = target["edit_ids"]
    labels = winners if target["positive"] is None else target["positive"]
    symbol = torch.cat([edit_ids.expand(len(features), -1), unchanged[:, None]], dim=-1)
    selected = symbol.eq(labels[:, None])
    if not (selected.sum(-1) == 1).all():
        raise ValueError("Could not locate the chosen action within the complete competitor set")
    chosen = selected.int().argmax(-1)
    gaps = logits.gather(-1, chosen[:, None]) - logits
    bounds = torch.full_like(gaps, margin) if target["positive"] is not None else gaps.clamp(min=0, max=0.04) * 0.5
    mask = ~selected
    basis = torch.cat([torch.eye(n_edit, device=features.device), torch.zeros(1, n_edit, device=features.device)])
    signs = basis[chosen][:, None] - basis[None]
    code = signs[mask]
    states = features.float()[torch.where(mask)[0]]
    return (code[:, :, None] * states[:, None]).reshape(-1, n_edit * width), (bounds - gaps)[mask]


def solve_cone(matrix, bounds, tol=2e-6, max_steps=64):
    norms = matrix.norm(dim=1)
    if (norms <= 0).any():
        raise ValueError("A comparison without editable rows entered the margin solver")
    matrix, bounds = matrix / norms[:, None], bounds / norms
    active = torch.empty(0, dtype=torch.long, device=matrix.device)
    x = torch.zeros(matrix.shape[1], device=matrix.device)
    for iteration in range(max_steps):
        violation = bounds - matrix @ x
        worst = float(violation.max())
        if worst <= tol:
            return x, {"active_pool": len(active), "iterations": iteration, "unit_normal_max_violation": worst}
        values, ids = violation.topk(min(len(bounds), 12))
        merged = torch.unique(torch.cat((active, ids[values > tol])))
        if len(merged) == len(active):
            break
        active = merged
        normals = matrix[active].double()
        gram = (normals @ normals.T).cpu().numpy()
        needed = bounds[active].double().cpu().numpy() * 1000.0

        def dual(multiplier):
            response = gram @ multiplier
            return float(multiplier @ (0.5 * response - needed)), response - needed

        result = minimize(dual, np.zeros(len(needed)), jac=True, bounds=[(0.0, None)] * len(needed),
                          method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-9, "ftol": 1e-14})
        x = (torch.as_tensor(result.x, device=matrix.device) @ normals / 1000.0).float()
    raise ValueError(f"Could not satisfy the frozen action inequalities; worst normalized residual {worst:.7g}")


def fold(weights, matrix, bounds):
    matrix, bounds = matrix.float(), bounds.float()
    total = torch.zeros(weights.numel(), device=weights.device)
    checkpoints = []
    for index in range(4):
        written = (weights.float() + total.view_as(weights)).bfloat16()
        shift = (written.float() - weights.float()).flatten()
        gap = bounds - matrix @ shift
        checkpoints.append({"max_raw_margin_residual": float(gap.max()), "dose": float(shift.square().sum())})
        if float(gap.max()) <= 0.0005 or index == 3:
            return written, checkpoints
        correction, stats = solve_cone(matrix, gap)
        total = shift + correction
        checkpoints[-1]["solver"] = stats


def compare_native(candidate, guarded, case, positive):
    fitted = {q["id"] for q in positive}
    recovered = sorted(q["id"] for rows in candidate.values() for q in rows.values()
                       if q["id"] in fitted and q["pass"] and q["finish"] == "eos")
    original_guards = {d: {k: reach.equal_path(v, guarded[d][k]) for k, v in rows.items()}
                       for d, rows in case.items()}
    return recovered, original_guards


@torch.inference_mode()
def run(plan, device):
    torch.set_float32_matmul_precision("highest")
    model, tok = native.load_model(plan["anchor"], device)
    original = reach.read_pinned(Path(plan["originals"]["guard"]), outcomes.LOCK)
    construction = reach.read_pinned(Path(plan["originals"]["fixed_masked"]), source_run.LOCK)
    guard_states, positive_states = [], {}
    for domain, queue in plan["construction"].items():
        wanted = {q["id"]: q["index"] for q in plan["verified"] if q["domain"] == domain}
        found, _ = capture(model, tok, plan, domain, queue, construction[domain], wanted)
        _, history = capture(model, tok, plan, domain, plan["guard"][domain], original[domain])
        positive_states.update(found)
        guard_states.extend(history)
        print("native capture", domain, len(found), sum(len(x[0]) for x in history), flush=True)
    guards = tuple(torch.cat(parts) for parts in zip(*guard_states, strict=True))
    sources = tuple(torch.cat(parts) for parts in zip(*(positive_states[q["id"]] for q in plan["verified"]), strict=True))
    guard_count = len(guards[0])
    del guard_states, positive_states
    if sources[2].tolist() != [q["rival"] for q in plan["verified"]]:
        raise ValueError("An original verified source no longer exhibits its archived native action")
    selected = torch.tensor(plan["edit_rows"], device=device)
    targets = torch.tensor([q["chosen"] for q in plan["verified"]], device=device)
    def specs(positive):
        return {"edit_ids": selected, "positive": positive}
    pmat, pbounds = inequalities(sources, len(selected), specs(targets), plan["margin"])
    gmat, gbounds = inequalities(guards, len(selected), specs(None), plan["margin"])
    # A duplicate winner unchanged by both editable rows need not enter the solve.
    relevant = gmat.abs().amax(-1) > 0
    gmat, gbounds = gmat[relevant], gbounds[relevant]
    weight = model.get_parameter(HEAD)
    original_rows = weight.index_select(0, selected).clone()
    candidate, progress = fold(original_rows, torch.cat((pmat, gmat)), torch.cat((pbounds, gbounds)))
    direction, control_solver = solve_cone(pmat, pbounds)
    direction = direction.view_as(candidate)
    matched, doses = [], []
    for row, after, unit in zip(original_rows, candidate, direction, strict=True):
        delta = after.float() - row.float()
        dose = float(delta.square().sum(dtype=torch.float64))
        if not dose or float(delta.norm() / row.float().norm()) > LIMIT:
            raise ValueError("The two-row physical edit exceeded its frozen relative norm bound")
        actual, control, _ = trial.long.selection.matched(row, unit * (dose**0.5 / float(unit.norm())), dose)
        if abs(actual / dose - 1.0) > MATCH:
            raise ValueError("The positive-only physical control could not match the directed row displacement")
        matched.append(control)
        doses.append({"candidate": dose, "positive_only": actual})
    controls = torch.stack(matched)
    io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), "protected_decisions": guard_count,
                 "guard_inequalities": len(gbounds), "source_inequalities": len(pbounds), "physical_dose": doses,
                 "bf16_rounds": progress, "positive_only_solver": control_solver})
    del guards, sources, pmat, gmat
    gc.collect()
    torch.cuda.empty_cache()
    baseline = authors.free_run(model, tok, plan, "author_check")
    io.write_json(WORK / "anchor_author_raw.json", {"protocol_sha256": io.sha(LOCK), "rows": baseline})
    edits = {"candidate": candidate, "positive_only": controls}
    for name, after in edits.items():
        weight.index_copy_(0, selected, after)
        observed = {}
        for domain, rows in plan["construction"].items():
            observed.update(prior.base.native_actions(model, plan, domain, rows, plan["verified"]))
        held = authors.free_run(model, tok, plan, "author_check")
        protected = authors.free_run(model, tok, plan, "guard")
        fitted = authors.free_run(model, tok, plan, "construction")
        recovered, traces = compare_native(fitted, protected, original, plan["verified"])
        scores = authors.analyze(plan, original, baseline, held, protected)
        native_actions = len(observed) == 2 and all(row["same_expected_action"] and row["margin"] > 0
                                                     for row in observed.values())
        scores["qualified"] &= native_actions and len(recovered) == 2 and all(all(v.values()) for v in traces.values())
        raw = WORK / f"{name}_author_raw.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "validation": held, "guard": protected, "construction": fitted})
        io.write_json(REPORT / f"{name}_author.json", scores | {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw),
                      "recovered_native_function_cases": recovered, "path_identity": traces, "native_source_actions": observed})
        with patch.multiple(trial, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
            trial.physical_copy(name, plan["anchor"], {HEAD: weight.detach().cpu()}, {HEAD: doses})
        print(name, scores, "source recoveries", recovered, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    protocol = freeze()
    print("frozen native output action inequalities", io.sha(LOCK), flush=True)
    if not args.freeze_only:
        with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            run(protocol, device)
