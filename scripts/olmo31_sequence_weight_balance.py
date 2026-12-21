"""Fit a fixed-size two-teacher merge from actual BF16 full-sequence responses."""

import argparse
import math
from fractions import Fraction
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from safetensors import safe_open
from scipy.optimize import linprog
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.fusion_export import Weights
from drydistill.generation import early_stop, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from scripts import audit_math500_teacher_complementarity as math_scores
from scripts import olmo_math_code_middle_transport as earlier
from scripts import transfer_olmo31_ffn128_topology as topology
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "olmo31_sequence_weight_balance"
REPORT = REPORTS / NAME
INITIAL_LOCK = REPORT / "protocol.json"
LOCK = REPORT / "protocol_rounded_control.json"
FIT = REPORT / "fit.json"
ART = topology.revision.experiment.ARTIFACTS / NAME
RUN = Path("results/ifeval_fusion") / NAME
SOURCE = {"code31": topology.SOURCE["code31"], "math31": Path("data/models/olmo-math31")}
TRAJECTORIES = REPORTS / "math_revision_trajectory" / "supplemented_trajectories.json"
ROLES = ("balanced_fit", "same_dose_uniform", "suppression_only")
PARAMETERS = 7_298_011_136
SCALES = (1.0, 0.65, 0.40)
DONOR_DOSE = 0.75
SUPPRESSION_DOSE = 0.55
MATRIX = "model.layers.{}.mlp.down_proj.weight"


def freeze():
    first_attempt = REPORT / "initial_dose_failure.json"
    first = read_json(first_attempt)
    verify(INITIAL_LOCK, first["protocol_sha256"])
    verify(REPORT / "initial_runner.py", first["runner_sha256"])
    prior = read_json(earlier.PLAN)
    fit = read_json(TRAJECTORIES)
    anchor = topology.receipt("code31_transfer")
    masks = read_json(anchor)["ffn_indices"]
    if len(masks) != 32 or any(len(set(row)) != 128 for row in masks):
        raise ValueError("Expected the already frozen FFN128 transfer coordinates")
    files = (Path(__file__), TRAJECTORIES, earlier.PLAN, anchor, topology.LOCK, INITIAL_LOCK, first_attempt,
             Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/generation.py"), Path(math_scores.__file__))
    controls = {}
    for name, folder in SOURCE.items():
        baseline = earlier.raw(name)
        info = read_json(baseline)
        verify(earlier.PLAN, info["plan_sha256"])
        receipt = folder / "source.json"
        verify(receipt, info["checkpoint_sha256"])
        controls[name] = {"baseline": str(baseline), "baseline_sha256": sha(baseline),
                          "receipt_sha256": sha(receipt), "path": str(folder)}
    pairs, guards = fit["pairs"], fit["guards"]
    training = {r["id"] for r in pairs + guards}
    if len(pairs) != 6 or len(guards) != 12 or training & {c["row"]["id"] for c in prior["blind"]}:
        raise ValueError("Unexpected construction or reused out-of-sample diagnostic membership")
    tok = Tokenizer.from_file(prior["settings"]["tokenizer"])
    verify(Path(prior["settings"]["tokenizer"]), sha(SOURCE["code31"] / "tokenizer.json"))
    if any(not r["input"] for r in pairs + guards) or tok.get_vocab_size() <= 100265:
        raise ValueError("Incomplete exact calibration trajectories")
    plan = {"sources": {str(p): sha(p) for p in files}, "teachers": controls,
            "coordinates": masks, "expected_parameters": PARAMETERS,
            "pairs": pairs, "guards": guards, "reused_diagnostic": prior["blind"], "settings": prior["settings"],
            "dose": {"suppression": SUPPRESSION_DOSE, "donor": DONOR_DOSE},
            "fit_scales": list(SCALES), "down_layers": [[j, j + 7] for j in range(0, 32, 8)],
            "guards_log_probability_floors": {"per_guard": -0.055, "domain_mean": -0.018, "per_good": -0.025},
            "objective": "0.75 mean increase in paired good-minus-bad weighted log-probability plus 0.25 mean good lift. "
                         "Each score averages complete sequence log-probability and trailing 64 targets; "
                         "a natural EOS is scored as the total mass of all registered stop IDs. "
                         "Estimate main effects by actual BF16 endpoint probes at the frozen model; "
                         "fit bounded coefficients with minimum use of both mechanisms, then score true joint endpoints.",
            "controls_scope": "Same shape uniform by depth at the same BF16 energy separately for suppression and "
                              "donor. A suppression-only control reuses exactly the chosen suppression coefficients. "
                              "The 60-case reused diagnostic was excluded from all fit computations.",
            "control_rounding": "Use the two adjacent uniform BF16 endpoints. Choose transitions across all layers "
                                "in seed 20261219 permutation order to hit the true squared-energy budget. The "
                                "unrounded fit and diagnostic remain those recorded in the initial protocol.",
            "bootstrap": [10_000, 20261219]}
    return topology.budget.energy.previous.seal(LOCK, plan)


def replay_matrix(plan, device):
    stops = plan["settings"]["stops"]
    rows = []
    for trace in plan["pairs"]:
        rows.extend((trace["input"], trace[side]["continuation"], trace[side]["terminal"])
                    for side in ("good", "bad"))
    rows.extend((g["input"], g["continuation"], g["terminal"]) for g in plan["guards"])
    pad = stops[0]
    packed = []
    ranked = sorted(enumerate(rows), key=lambda y: len(y[1][0]) + len(y[1][1]))
    for i in range(0, len(rows), 4):
        group = ranked[i:i + 4]
        width = max(len(prompt) + len(seq) - int(terminal != "eos") for _, (prompt, seq, terminal) in group)
        inputs, masks, targets, spans = [], [], [], []
        for key, (prompt, result, terminal) in group:
            if not result or not prompt or result[-1] in stops:
                raise ValueError("Expected a nonempty emitted sequence without its stopping token")
            eos = terminal == "eos"
            sequence = prompt + (result if eos else result[:-1])
            inputs.append(sequence + [pad] * (width - len(sequence)))
            masks.append([1] * len(sequence) + [0] * (width - len(sequence)))
            targets.append(torch.tensor(result, device=device))
            spans.append((key, len(prompt) - 1, len(result), eos))
        packed.append((torch.tensor(inputs, device=device), torch.tensor(masks, device=device), targets, spans))
    return packed


def scores(model, batches, stops):
    total = sum(len(b[3]) for b in batches)
    scores = np.empty(total, dtype=np.float64)
    for ids, attention, targets, spans in batches:
        states = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        for row, (key, start, count, terminal) in enumerate(spans):
            features = states[row, start:start + count + int(terminal)]
            sums = []
            for start_chunk in range(0, count, 128):
                end = min(count, start_chunk + 128)
                lp = F.log_softmax(model.lm_head(features[start_chunk:end]).float(), dim=-1)
                sums.append(lp.gather(1, targets[row][start_chunk:end, None]).flatten())
            if terminal:
                lp = F.log_softmax(model.lm_head(features[-1:]).float(), dim=-1)
                sums.append(lp[:, stops].logsumexp(-1))
            values = torch.cat(sums)
            scores[key] = 0.5 * float(values.mean()) + 0.5 * float(values[-64:].mean())
    return scores


class Columns:
    """Disjoint existing down-projection columns for suppression and donor transfer."""

    def __init__(self, model, student_masks, device):
        self.entries = []
        teacher = Weights(SOURCE["math31"])
        for i, layer in enumerate(model.model.layers):
            weight = layer.mlp.down_proj.weight
            cut = torch.tensor(student_masks[i], device=device)
            other = torch.ones(weight.shape[1], dtype=torch.bool, device=device)
            other[cut] = False
            keep = other.nonzero().flatten()
            base_cut = weight.index_select(1, cut)
            base_keep = weight.index_select(1, keep)
            donor = teacher.tensor(MATRIX.format(i), device).index_select(1, keep).float() - base_keep.float()
            self.entries.append((i // 8, weight, cut, keep, base_cut, base_keep, donor))

    def put(self, theta):
        for g, weight, cut, keep, old_cut, old_keep, donor in self.entries:
            narrow = (old_cut.float() * (1.0 - SUPPRESSION_DOSE * theta[g])).to(weight.dtype)
            larger = (old_keep.float() + (DONOR_DOSE * theta[g + 4]) * donor).to(weight.dtype)
            weight.index_copy_(1, cut, narrow)
            weight.index_copy_(1, keep, larger)

    def norms(self, theta):
        energy = [0.0, 0.0]
        for g, _, _, _, old_cut, old_keep, donor in self.entries:
            a = (old_cut.float() * (1.0 - SUPPRESSION_DOSE * theta[g])).to(old_cut.dtype)
            b = (old_keep.float() + (DONOR_DOSE * theta[g + 4]) * donor).to(old_keep.dtype)
            energy[0] += float((a.float() - old_cut.float()).square().sum(dtype=torch.float64))
            energy[1] += float((b.float() - old_keep.float()).square().sum(dtype=torch.float64))
        return energy

    def actual_norms(self):
        energy = [0.0, 0.0]
        for _, weight, cut, keep, old_cut, old_keep, _ in self.entries:
            for i, (axis, original) in enumerate(((cut, old_cut), (keep, old_keep))):
                change = weight.index_select(1, axis).float() - original.float()
                energy[i] += float(change.square().sum(dtype=torch.float64))
        return energy

    def ties(self, mechanism, low, high, target_extra):
        layers = []
        for layer, (_, _, _, _, old_cut, old_keep, donor) in enumerate(self.entries):
            if mechanism == 0:
                base = old_cut
                before = (base.float() * (1 - SUPPRESSION_DOSE * low)).to(base.dtype)
                after = (base.float() * (1 - SUPPRESSION_DOSE * high)).to(base.dtype)
            else:
                base = old_keep
                before = (base.float() + (DONOR_DOSE * low) * donor).to(base.dtype)
                after = (base.float() + (DONOR_DOSE * high) * donor).to(base.dtype)
            different = (before != after).flatten().nonzero().flatten()
            if different.numel():
                start = base.flatten()[different].double()
                lo = before.flatten()[different].double()
                hi = after.flatten()[different]
                gain = (hi.double() - start).square() - (lo - start).square()
                if bool((gain < 0).any()):
                    raise ValueError("An increasing uniform coefficient reduced a coordinate's squared dose")
                layers.append((layer, different, hi, gain))
        if not layers:
            return [], 0, 0.0
        one = layers[0][1]
        gains = torch.cat([x[3] for x in layers])
        rng = torch.Generator(device=one.device).manual_seed(20261219 + mechanism)
        order = torch.randperm(len(gains), device=one.device, generator=rng)
        cumulative = gains.new_zeros(len(gains) + 1)
        cumulative[1:] = gains[order].cumsum(0)
        count = int((cumulative - target_extra).abs().argmin())
        choose = torch.zeros(len(gains), device=one.device, dtype=torch.bool)
        choose[order[:count]] = True
        writes = []
        beginning = 0
        for layer, index, after, _ in layers:
            keep = choose[beginning:beginning + len(index)]
            writes.append((layer, mechanism, index[keep], after[keep]))
            beginning += len(index)
        return writes, count, float(cumulative[count])

    def apply_ties(self, writes):
        for layer, mechanism, offsets, replacement in writes:
            _, weight, cut, keep, _, _, _ = self.entries[layer]
            indices = cut if mechanism == 0 else keep
            values = weight.index_select(1, indices).contiguous()
            values.view(-1).index_copy_(0, offsets, replacement)
            weight.index_copy_(1, indices, values)


def populations(delta, plan):
    n = len(plan["pairs"])
    good, bad = delta[:2*n:2], delta[1:2*n:2]
    rest = delta[2*n:]
    domains = np.stack([rest[[x["domain"] == domain for x in plan["guards"]]].mean(axis=0)
                        for domain in ("math", "code")])
    return good - bad, good, rest, domains


def lp_step(state_probes, plan):
    margin, good, guards, domains = populations(state_probes, plan)
    limits = plan["guards_log_probability_floors"]
    coefficients = np.vstack((-good, -guards, -domains, np.ones((1, 8)),
                              [-1.0]*4 + [0.0]*4, [0.0]*4 + [-1.0]*4))
    bounds = [-limits["per_good"]]*len(good) + [-limits["per_guard"]]*len(guards)
    bounds += [-limits["domain_mean"]]*len(domains) + [2.8, -0.35, -0.75]
    goal = 0.75 * margin.mean(0) + 0.25 * good.mean(0)
    result = linprog(-goal, A_ub=coefficients, b_ub=bounds, bounds=[(0, 1)]*8, method="highs")
    if result.success:
        return result.x, True
    return np.full(8, 0.25), False


def assess(delta, plan):
    margin, good, guards, domains = populations(delta, plan)
    floors = plan["guards_log_probability_floors"]
    shortfall = (max(0, floors["per_good"] - good.min()) + max(0, floors["per_guard"] - guards.min())
                 + max(0, floors["domain_mean"] - domains.min()))
    return {"closure_objective": float(0.75 * margin.mean() + 0.25 * good.mean()),
            "math_margin": margin.tolist(), "good": good.tolist(), "guards": guards.tolist(),
            "guards_domain_means_math_code": domains.tolist(), "shortfall": float(shortfall),
            "guard_feasible": bool(shortfall == 0)}


def uniform(columns, energies):
    theta = np.zeros(8)
    ties, detail = [], []
    for i, target in enumerate(energies):
        sl = slice(4*i, 4*(i+1))
        low, high = 0.0, 1.0
        for _ in range(18):
            theta[sl] = (low + high) / 2
            e = columns.norms(theta)[i]
            if e < target:
                low = theta[sl][0]
            else:
                high = theta[sl][0]
        theta[sl] = low
        low_energy = columns.norms(theta)[i]
        updates, count, gain = columns.ties(i, low, high, max(0.0, target - low_energy))
        ties.extend(updates)
        detail.append({"low": low, "high": high, "lower_endpoint_energy": low_energy,
                       "ties_to_upper_endpoint": count, "added_energy": gain, "target": target})
    return theta, ties, detail


def candidate_manifest(role):
    return REPORT / f"{role}.json"


@torch.inference_mode()
def construct(device):
    plan = freeze()
    for role, folder in SOURCE.items():
        verify(folder / "source.json", plan["teachers"][role]["receipt_sha256"])
        for shard, digest in Weights(folder).provenance()["weights"].items():
            verify(folder / shard, digest)
    torch.cuda.set_device(device)
    model = load_checkpoint(SOURCE["code31"], device)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Code anchor has a different parameter count")
    columns = Columns(model, plan["coordinates"], device)
    batches = replay_matrix(plan, device)
    started = monotonic()
    with olmo_layer_rope(model):
        base = scores(model, batches, plan["settings"]["stops"])
        responses, audits = [], []
        for i, theta in enumerate(np.eye(8)):
            columns.put(theta)
            response = scores(model, batches, plan["settings"]["stops"]) - base
            responses.append(response)
            audits.append(assess(response, plan))
            print("actual endpoint", i, audits[-1]["closure_objective"], flush=True)
        fitted, solved = lp_step(np.stack(responses, axis=1), plan)
        steps = []
        for scale in SCALES:
            theta = fitted * scale
            columns.put(theta)
            shift = assess(scores(model, batches, plan["settings"]["stops"]) - base, plan)
            steps.append((theta, shift))
        theta, _ = max(steps, key=lambda item: (-item[1]["shortfall"], item[1]["closure_objective"]))
        energy = columns.norms(theta)
        balanced, tie_writes, rounding = uniform(columns, energy)
        if any(e < 0.001 for e in energy):
            raise ValueError("Both mechanisms must change native BF16 weights")
        columns.put(balanced)
        columns.apply_ties(tie_writes)
        balanced_energy = columns.actual_norms()
        if any(abs(x-y)/x > 0.0025 for x, y in zip(energy, balanced_energy, strict=True)):
            raise ValueError("The depth-uniform control does not match the actual energy by mechanism")
        suppress = theta.copy()
        suppress[4:] = 0
        variants = dict(zip(ROLES, (theta, balanced, suppress), strict=True))
        profiles = {}
        for role, coefficient in variants.items():
            columns.put(coefficient)
            if role == "same_dose_uniform":
                columns.apply_ties(tie_writes)
            profiles[role] = {"theta": coefficient.tolist(), "actual_energy": columns.actual_norms(),
                              **assess(scores(model, batches, plan["settings"]["stops"]) - base, plan)}
        print("true joint replay", profiles, flush=True)
    iterations = 1 + len(responses) + len(steps) + len(variants)
    positions = sum(len(x["input"]) + len(x[s]["continuation"]) - int(x[s]["terminal"] != "eos")
                    for x in plan["pairs"] for s in ("good", "bad"))
    positions += sum(len(x["input"]) + len(x["continuation"]) - int(x["terminal"] != "eos")
                     for x in plan["guards"])
    payload = {"protocol_sha256": sha(LOCK), "anchor_scores": base.tolist(), "lp_solved": solved,
               "actual_endpoint_audits": audits, "actual_endpoint_score_shifts": np.stack(responses).tolist(),
               "joint_line_search": [{"theta": t.tolist(), **a} for t, a in steps], "candidates": profiles,
               "uniform_rounding": rounding,
               "unmasked_full_sequence_rows_per_replay": len(base), "replay_token_positions": positions,
               "total_model_scored_token_positions": positions * iterations,
               "body_forwards": len(batches) * iterations, "backward": 0, "new_generated_teacher_tokens": 0,
               "seconds_to_score": monotonic() - started, "gpu_peak_bytes": torch.cuda.max_memory_allocated(device)}
    topology.budget.energy.previous.seal(FIT, payload)
    dense = read_weights(SOURCE["code31"])
    config = read_json(SOURCE["code31"] / "config.json")
    for role, coefficient in variants.items():
        columns.put(coefficient)
        if role == "same_dose_uniform":
            columns.apply_ties(tie_writes)
        state = dense.copy()
        for i, layer in enumerate(model.model.layers):
            state[MATRIX.format(i)] = layer.mlp.down_proj.weight.detach().cpu().contiguous()
        count = sum(tensor.numel() for tensor in state.values())
        if count != PARAMETERS or len(state) != 355:
            raise ValueError("Candidate does not match the stock architecture")
        target = ART / role
        digest = write_student(state, config, SOURCE["code31"], target)
        copyfile(SOURCE["code31"] / "chat_template.jinja", target / "chat_template.jinja")
        with safe_open(target / "model.safetensors", framework="pt", device="cpu") as f:
            if any(not torch.equal(v.view(torch.int16), f.get_tensor(k).view(torch.int16)) for k, v in state.items()):
                raise ValueError("Native stock checkpoint failed the bytewise reload check")
        write_json(candidate_manifest(role), {"protocol_sha256": sha(LOCK), "fit_sha256": sha(FIT),
                                              "weights_sha256": digest, "parameters": count,
                                              "native_config_sha256": sha(target / "config.json"),
                                              "tokenizer_sha256": sha(target / "tokenizer.json"),
                                              "path": str(target), "deployment": profiles[role]})
        del state
        print("exported", role, digest, flush=True)


@torch.inference_mode()
def evaluate(role, device):
    plan = freeze()
    row_cache = RUN / f"{role}.json"
    manifest = candidate_manifest(role)
    info = read_json(manifest)
    verify(LOCK, info["protocol_sha256"])
    verify(FIT, info["fit_sha256"])
    if row_cache.exists():
        verify(manifest, read_json(row_cache)["candidate_sha256"])
        return
    folder = ART / role
    verify(folder / "model.safetensors", info["weights_sha256"])
    verify(folder / "config.json", info["native_config_sha256"])
    verify(folder / "tokenizer.json", info["tokenizer_sha256"])
    model = load_checkpoint(folder, device)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Wrong actual size after reloading the candidate")
    torch.cuda.set_device(device)
    settings = plan["settings"]
    items = [(c["row"], c["input"], c["limit"]) for c in plan["reused_diagnostic"]]
    tok = earlier.WitnessTokenizer(Tokenizer.from_file(settings["tokenizer"]))
    context = 64 * math.ceil(max(len(ids) + limit for _, ids, limit in items) / 64)
    rows = []
    start = monotonic()
    with decoder_layer_rope():
        dec = Decoder(model, batch=settings["batch_size"], context=context)
        preflight = dec.verify(items[0][1][:40])
        for row, text, count, finish in dec.generate(
            items, settings["stops"], tok, lambda r, t: r["task"] == "mbpp_diag" and early_stop(r, t)
        ):
            outcome = score(row, text)
            if row["task"] == "gsm_diag":
                outcome["explicit_correct"] = math_scores.explicit_answer(text, finish == "eos") == Fraction(row["answer"].replace(",", ""))
            if len(tok.ids) != count:
                raise ValueError("Emitted tokens disagree with the exact generation witness")
            rows.append({"id": row["id"], "task": row["task"], "text": text, "generated": list(tok.ids),
                         "finish": finish, "total_new": count} | outcome)
    if len(rows) != len(items) or len({r["id"] for r in rows}) != len(items) or not all(preflight["top1"]):
        raise ValueError("Candidate native generation failed coverage or accuracy preflight")
    RUN.mkdir(parents=True, exist_ok=True)
    write_json(row_cache, {"protocol_sha256": sha(LOCK), "candidate_sha256": sha(manifest),
                           "verification": preflight, "rows": rows, "wall_seconds": monotonic() - start})
    print(role, len(rows), sha(row_cache), flush=True)


def report():
    plan = freeze()
    data = {}
    raw_hashes = {}
    for role, control in plan["teachers"].items():
        p = Path(control["baseline"])
        verify(p, control["baseline_sha256"])
        data[role] = read_json(p)["rows"]
        raw_hashes[role] = sha(p)
    for role in ROLES:
        p = RUN / f"{role}.json"
        measured = read_json(p)
        verify(LOCK, measured["protocol_sha256"])
        verify(candidate_manifest(role), measured["candidate_sha256"])
        data[role] = measured["rows"]
        raw_hashes[role] = sha(p)
    ids = {task: [c["row"]["id"] for c in plan["reused_diagnostic"] if c["row"]["task"] == task]
           for task in ("gsm_diag", "mbpp_diag")}
    indexed = {role: {r["id"]: r for r in rows} for role, rows in data.items()}
    if any(set(rows) != set(ids["gsm_diag"] + ids["mbpp_diag"]) for rows in indexed.values()):
        raise ValueError("Prior teacher and candidate diagnostic rows differ")
    names = list(indexed)
    candidate = names.index("balanced_fit")
    results = {}
    for metric in ("strict_eos", "raw"):
        rows = {"math": np.array([[r[q]["explicit_correct"] and r[q]["finish"] == "eos"
                                   if metric == "strict_eos" else r[q]["correct"] for q in ids["gsm_diag"]]
                                   for r in indexed.values()], dtype=float),
                "code": np.array([[r[q]["correct"] for q in ids["mbpp_diag"]] for r in indexed.values()], dtype=float)}
        p, q = bootstrap(rows, *plan["bootstrap"])
        results[metric] = {
            "counts": {k: dict(zip(names, map(int, v.sum(1)), strict=True)) for k, v in rows.items()},
            "vs_best_teacher": paired(p["specialty"][candidate] - max(p["specialty"][:2]),
                                      q["specialty"][candidate] - q["specialty"][:2].max(axis=0)),
            "contrast": {role: {k: paired(v[candidate] - v[i], q[k][candidate] - q[k][i]) for k, v in p.items()}
                         for i, role in enumerate(names) if role != "balanced_fit"},
        }
    status = {"previously_reused_diagnostic_only": True,
              "admission_requires_new_independent_confirmation": True}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "fit_sha256": sha(FIT),
                                       "status": status, "raw_sha256": raw_hashes, "results": results})
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "report", *ROLES))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "construct":
        construct(args.device)
    elif args.action == "report":
        report()
    else:
        evaluate(args.action, args.device)
