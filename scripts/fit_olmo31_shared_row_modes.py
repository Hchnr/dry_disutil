"""Construct two fixed BF16 rows from the original mode-study development states."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts import audit_olmo31_shared_row_modes as modes
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = modes.REPORT / "static_readout"
WORK = modes.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
OUT = REPORT / "construction.json"
ROWS = (369, 422)
VIEWS = {"original_break": "code_dev", "direct_break": "code_dev",
         "math_canonical": "math_dev", "math_reordered": "math_dev"}
NEAR = 0.5
RANK_TOL = 1e-10
STEPS = 128
DOSE_TOL = 0.01
SEED = 642901


def freeze():
    prior = modes.READ(modes.LOCK)
    receipts = [modes.REPORT / f"{key}.json" for key in VIEWS]
    protocol = {
        "pins": {str(p): sha(p) for p in (Path(__file__).resolve(), modes.LOCK, *receipts)},
        "views": VIEWS, "rows": list(ROWS), "near_base_winner": NEAR,
        "rank_tolerance": RANK_TOL, "quantization_iterations": STEPS,
        "control_seed": SEED, "relative_squared_dose_tolerance": DOSE_TOL,
        "reference_heads": prior["models"],
        "fit": "Keep exact dense BF16 logits for both rows at all saved code_dev states. Restore exact base "
               "BF16 logits at saved math_dev states where the row won, became winner, or was <=0.5 below "
               "the base winner. Use minimum L2 correction to the dense row on normalized state constraints, "
               "and use quantized residual refinement toward BF16 bin centers.",
        "control": "Use a seeded code-null direction preserving the fit correction's length and inner product "
                   "with the dense update. Enforce the same exact code BF16 bin centers. Match physical "
                   "squared dose within 1% per row relative to both source and dense rows.",
        "admission": "Require BF16 score delta replay against all used raw events and exact retained code "
                     "and restored math scores on the saved development constraints. Build a row bundle "
                     "only if candidate/control pass code guard and match both physical doses, plus fit "
                     "meets its arithmetic criterion. Any standalone checkpoint needs native BF16 verification.",
        "scope": "CPU construction probe. Only original frozen code_dev and math_dev events. "
                 "Readout state, final two rows, all other weights remain those of dense 25-row parent.",
    }
    if LOCK.exists():
        if modes.READ(LOCK) != protocol:
            raise ValueError("Static mode-fit protocol changed")
    else:
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, protocol)
    return protocol


def collect():
    cohorts = defaultdict(dict)
    for view, wanted in VIEWS.items():
        receipt = modes.READ(modes.REPORT / f"{view}.json")
        verify(modes.LOCK, receipt["protocol_sha256"])
        verify(receipt["json"], receipt["json_sha256"])
        verify(receipt["features"], receipt["features_sha256"])
        events = modes.READ(receipt["json"])["events"]
        idx = [i for i, q in enumerate(events)
               if q["cohort"] == wanted and q["id"] != modes.REGRESSION and not modes.held_task(q["id"])]
        state = torch.load(receipt["features"], map_location="cpu", weights_only=True)
        if state.dtype != torch.bfloat16 or state.shape != (len(events), 3, 4096):
            raise ValueError("Unexpected dimensions or storage dtype in frozen capture")
        retained = state[idx, -1].double()
        for i, h in zip(idx, retained, strict=True):
            q = events[i]
            expected_role = "forward" if wanted == "code_dev" else "math_forward"
            if q["role"] != expected_role or q["group"] != view:
                raise ValueError("A non-registration state entered the fit")
            key = q["id"], q["group"], q["step"], q["role"]
            record = cohorts[wanted].setdefault(key, (h, []))
            if not torch.equal(h, record[0]):
                raise ValueError("The same native histories produced different captures")
            record[1].append(q)
    return cohorts


def weights(protocol):
    physical = modes.public.hold.REPORT.parent / "observed_competitors" / "physical_checkpoints.json"
    checkpoint = modes.READ(physical)
    dense = checkpoint["models"]["forward"]
    source = {"path": checkpoint["source_path"], "shards": protocol["reference_heads"]["math_forward"]}
    if dense["shards"] != protocol["reference_heads"]["forward"]:
        raise ValueError("Unexpected dense starting point")
    rows = list(modes.TARGET)
    with ExitStack() as stack:
        first = Checkpoint(stack, source)
        second = Checkpoint(stack, dense)
        original = first.tensor("lm_head.weight")[rows].double()
        edited = second.tensor("lm_head.weight")[rows].double()
    return rows, original, edited


def logits(x, w):
    return (x @ w.T).to(torch.bfloat16).double()


def prepare(cohort, ids, base, dense):
    keys = list(cohort)
    states = torch.stack([cohort[k][0] for k in keys])
    old, new = logits(states, base), logits(states, dense)
    gaps, winners, changed = [], [], []
    seen = edits = errors = 0
    for i, k in enumerate(keys):
        refs = cohort[k][1]
        tops = set()
        for q in refs:
            j = ids.index(q["row"])
            delta = float(new[i, j] - old[i, j])
            errors += delta != q["delta"]
            seen += 1
            edits += q["old"] != q["new"]
            tops.add(float(old[i, j]) - q["gap"])
        if len(tops) != 1:
            raise ValueError("Inconsistent reconstructed base greedy score")
        gaps.append(old[i] - tops.pop())
        winners.append(refs[0]["old"])
        changed.append(refs[0]["new"])
    return {"states": states, "base": old, "dense": new, "gaps": torch.stack(gaps),
            "old_winners": torch.tensor(winners), "new_winners": torch.tensor(changed),
            "labels": seen, "flip_events": edits, "delta_parity_errors": errors,
            "contexts": len(keys), "tasks": len({k[0] for k in keys})}


def basis(x):
    a, s, vh = torch.linalg.svd(x, full_matrices=False)
    live = s > s[0] * RANK_TOL
    return vh[live], (vh[live].T / s[live]) @ a[:, live].T


def system(x):
    norms = x.norm(dim=1)
    unit = x / norms[:, None]
    rowspace, pinv = basis(unit)
    return norms, pinv, rowspace


def quantize(start, x, y, inverse, norms):
    current = start.clone()
    better = None
    for step in range(STEPS + 1):
        w = current.to(torch.bfloat16).double()
        raw = x @ w
        nbad = int((raw.to(torch.bfloat16).double() != y).sum())
        key = nbad, float((raw - y).square().sum())
        if better is None or key < better[0]:
            better = key, w, step
        if nbad == 0:
            break
        current += inverse @ ((y - raw) / norms)
    return better[1], better[2]


def sq(x):
    return float(x.square().sum())


def project_out(vec, span):
    return vec - span.T @ (span @ vec)


def compare(a, b):
    return abs(a - b) / a if a else float("inf")


def construct(code, math, index, row_id, w, d):
    c = code["states"]
    cy = code["dense"][:, index]
    chosen = ((math["gaps"][:, index] >= -NEAR) | (math["old_winners"] == row_id)
              | (math["new_winners"] == row_id))
    a = math["states"][chosen]
    ay = math["base"][chosen, index]
    x, y = torch.cat((c, a)), torch.cat((cy, ay))
    n, pinv, _ = system(x)
    fitted = d + pinv @ ((y - x @ d) / n)
    fit, fstep = quantize(fitted, x, y, pinv, n)

    cn, cp, rowspace = system(c)
    core = d + cp @ ((cy - c @ d) / cn)
    ref_update = project_out(core - w, rowspace)
    unit = ref_update / ref_update.norm()
    wanted = project_out(fit - core, rowspace)
    parallel = (wanted @ unit) * unit
    residual = wanted - parallel
    generator = torch.Generator().manual_seed(SEED + row_id)
    random = project_out(torch.randn(4096, generator=generator, dtype=torch.float64), rowspace)
    random = random - (random @ unit) * unit
    control_target = core + parallel + random * (residual.norm() / random.norm())
    control, cstep = quantize(control_target, c, cy, cp, cn)

    def row_report(row):
        cg = logits(c, row[None])[:, 0]
        ag = logits(a, row[None])[:, 0]
        return {"exact_code_logits": int((cg == cy).sum()),
                "exact_arithmetic_base_logits": int((ag == ay).sum()),
                "arithmetic_shift_rms": float((ag - ay).square().mean().sqrt()),
                "dose_from_base": sq(row - w), "dose_from_dense": sq(row - d),
                "changed_from_dense_coordinates": int((row != d).sum())}

    versions = {key: row_report(value) for key, value in
                (("source", w), ("dense", d), ("fit", fit), ("control", control))}
    budgets = {key: compare(versions["fit"][key], versions["control"][key]) for key in
               ("dose_from_base", "dose_from_dense")}
    gates = {
        "fit_code_exact": versions["fit"]["exact_code_logits"] == len(c),
        "control_code_exact": versions["control"]["exact_code_logits"] == len(c),
        "fit_math_exact": versions["fit"]["exact_arithmetic_base_logits"] == len(a),
        "dose_match": max(budgets.values()) <= DOSE_TOL,
    }
    stat = {"code_states": len(c), "arithmetic_near_states": len(a), "code_rank": len(rowspace),
            "arith_archive_risk_states": int(((math["old_winners"] != math["new_winners"]) &
                ((math["old_winners"] == row_id) | (math["new_winners"] == row_id))).sum()),
            "fit_quantization_step": fstep, "control_quantization_step": cstep,
            "versions": versions, "dose_match_relative_squared_error": budgets, "gates": gates}
    return fit.to(torch.bfloat16), control.to(torch.bfloat16), stat


def run(protocol):
    cohorts = collect()
    keys, w, d = weights(protocol)
    code = prepare(cohorts["code_dev"], keys, w, d)
    math = prepare(cohorts["math_dev"], keys, w, d)
    proof = {"protocol_sha256": sha(LOCK), "parameters_per_row": 4096, "row_storage": "BF16",
             "vector_views": {key: {k: v for k, v in value.items() if not isinstance(v, torch.Tensor)}
                              for key, value in (("code_dev", code), ("math_dev", math))},
             "rows": {}, "artifact": None}
    if any(q["delta_parity_errors"] for q in proof["vector_views"].values()):
        write_json(OUT, {**proof, "disposition": "CPU score parity gate failed"})
        return
    fitted, control = [], []
    for token in ROWS:
        i = keys.index(token)
        left, right, result = construct(code, math, i, token, w[i], d[i])
        fitted.append(left)
        control.append(right)
        proof["rows"][token] = result
    if all(all(item["gates"].values()) for item in proof["rows"].values()):
        output = WORK / "replacement_rows.safetensors"
        save_file({"fit": torch.stack(fitted), "control": torch.stack(control),
                   "before": d[:len(ROWS)].to(torch.bfloat16).contiguous(),
                   "row_ids": torch.tensor(ROWS, dtype=torch.int64)}, output)
        proof["artifact"] = {"path": str(output), "sha256": sha(output), "insertion_parent": "forward"}
    write_json(OUT, proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "fit"))
    args = cli.parse_args()
    plan = freeze()
    if args.mode == "fit":
        torch.set_num_threads(4)
        run(plan)
    else:
        print(sha(LOCK))
