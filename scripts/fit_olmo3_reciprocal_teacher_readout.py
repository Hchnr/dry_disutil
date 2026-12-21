"""Fold verified teacher releases into native BF16 readout rows and freeze controls."""

import fcntl
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from scripts import olmo3_execution_panel_fit as solver
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts import search_olmo3_reciprocal_teacher_paths as search
from scripts.ifeval_run import sha, verify, write_json


LOCK = panel.REPORT / "fit_protocol.json"
RECERTIFIED = panel.WORK / "recertified_witnesses.json"
CONTROLS = panel.WORK / "control_rows.safetensors"
FIT = panel.REPORT / "joint_fit.json"
MAX_ROWS = 48


def freeze(plan):
    if LOCK.exists():
        config = panel.prior.READ(LOCK)
        for path, digest in config["pins"].items():
            verify(Path(path), digest)
        return config
    receipt = panel.prior.READ(search.RECEIPT)
    verify(search.ORACLE, receipt["raw_sha256"])
    verify(search.LOCK, receipt["protocol_sha256"])
    eligible = panel.prior.READ(search.LOCK)["eligible"]
    outcomes = panel.prior.READ(search.ORACLE)["outcomes"]
    proposals = [(case, row["winning"]) for case, row in outcomes.items() if "winning" in row]
    counts = {role: 0 for role in panel.DONORS}
    selected, rows = {}, set()
    for case, winner in sorted(proposals, key=lambda r: (len(eligible[r[0]]), len(r[1]["competitive_steps"]),
                                                          r[1]["forced_count"], r[0])):
        if not winner["competitive_steps"]:
            continue
        donor = min(winner["donors"], key=lambda s: (counts[s], panel.DONORS.index(s)))
        targets = {x["target"] for x in winner["competitive_steps"]}
        if len(rows | targets) <= MAX_ROWS and counts[donor] < plan["max_witness_per_donor"]:
            rows |= targets
            counts[donor] += 1
            selected[case] = donor
    files = (search.ORACLE, search.RECEIPT, search.LOCK, panel.LOCK, Path(__file__), Path(solver.__file__),
             panel.prior.REPORT / "native_oracles.json", panel.output_path(panel.BASE, "adapt"))
    config = {"pins": {str(p): sha(p) for p in files}, "selected_donors": selected,
              "counts": counts, "margin": 0.25, "guard": 0.125, "max_rounds": 24,
              "row_relative_limit": 0.14, "compressed_parameters": plan["baseline"]["parameters"],
              "maximum_rows": MAX_ROWS, "min_case_pool": "all reproducible after GPU0 native-cache rebasing",
              "guards": "Original ADAPT successes plus up to four previously verified program repairs.",
              "controls": "Independently fit each teacher from the same protected states. Also move the same "
                          "readout rows toward their source teacher's raw BF16 values at the joint fit's "
                          "per-row L2 dose, with no hidden-state direction in that control."}
    write_json(LOCK, config)
    return config


def old_guards():
    old = panel.prior.freeze()
    keys = {k for k, v in panel.prior.READ(panel.prior.REPORT / "native_oracles.json")["summary"].items()
            if v["dose"] is not None}
    return old["old_repaired"] + [q for q in old["cases"]["adapt"] if q["id"] in keys]


def recertify(net, tokenizer, plan, config):
    if RECERTIFIED.exists():
        data = panel.prior.READ(RECERTIFIED)
        verify(LOCK, data["fit_protocol_sha256"])
        return data["outcomes"]
    outcomes = panel.prior.READ(search.ORACLE)["outcomes"]
    eligible = {q["id"]: q for q in plan["cases"]["adapt"]}
    verified, failed = {}, {}
    for key in config["selected_donors"]:
        target = outcomes[key]["winning"]
        case = eligible[key]
        natural = panel.oracle.generate(net, tokenizer, case, plan)[0]
        pivot = target["first_different"]
        words = target["branch_words"]
        if natural["strict"] or panel.oracle.common_prefix(natural["tokens"], words) != pivot:
            failed[key] = "B1 already passes or the original decision prefix changed on GPU0"
            continue
        patcher = panel.oracle.BranchPatch(case["input_ids"], natural["tokens"], words, pivot, target["forced_count"])
        generated = panel.oracle.generate(net, tokenizer, case, plan, branch=patcher)[0]
        if not generated["strict"] or not patcher.steps or len(patcher.steps) > 8:
            failed[key] = "Native release failed or exceeded the competitive action budget on GPU0"
            continue
        verified[key] = {"native_single": natural, "winning": target | {"generated": generated,
                                                                          "competitive_steps": patcher.steps}}
        print("same-card certified", key, config["selected_donors"][key], len(patcher.steps), flush=True)
    write_json(RECERTIFIED, {"fit_protocol_sha256": sha(LOCK), "outcomes": verified, "failures": failed})
    return verified


def dense_rows(spec, ids):
    root = Path(spec["path"])
    head = panel.prior.READOUT
    index = panel.prior.READ(root / "model.safetensors.index.json")
    shard = index["weight_map"][head]
    verify(root / shard, spec["shards"][shard])
    with safe_open(root / shard, framework="pt") as handle:
        stored = handle.get_slice(head)
        return torch.cat([stored[i:i+1, :] for i in ids]).float()


def raw_weight_control(plan, teacher_by_row, ids, anchor, aligned):
    anchor = anchor.float().cpu()
    move = (aligned.float() - anchor).norm(dim=1)
    target = anchor.clone()
    for role in panel.DONORS:
        index = [i for i, token in enumerate(ids) if role in teacher_by_row[token]]
        if index:
            teacher_rows = dense_rows(plan["models"][role], [ids[i] for i in index])
            target[index] += (teacher_rows - anchor[index]) / torch.tensor(
                [len(teacher_by_row[ids[i]]) for i in index], dtype=torch.float32)[:, None]
    direction = target - anchor
    norm = direction.norm(dim=1).clamp_min(1e-12)
    return (anchor + direction * (move / norm)[:, None]).bfloat16()


def export(plan, ids, rows, config):
    core = panel.prior.CORE
    path = Path(plan["baseline"]["path"])
    physical = load_file(path / "model.safetensors")
    head = physical[panel.prior.READOUT]
    old_rows = head[ids].clone()
    head.index_copy_(0, ids, rows)
    changed = (old_rows != rows).any(1)
    metadata = {"fit_sha256": sha(FIT), "controls_sha256": sha(CONTROLS),
                "changed_tensors": [panel.prior.READOUT], "changed_readout_rows": ids[changed].tolist(),
                "changed_coordinates": int((old_rows != rows).sum())}
    parents = [load_file(path / k) for k in core.AUX]
    with patch.multiple(core, REPORT=panel.REPORT, WORK=panel.WORK, LOCK=LOCK):
        core.record_package(panel.JOINT, physical, parents, panel.prior.READ(path / "config.json"),
                            panel.prior.READ(path / "mapping.json"), path, metadata, config)


@torch.inference_mode()
def fit(plan, config, device):
    if (panel.REPORT / f"{panel.JOINT}.json").exists():
        raise FileExistsError("The joint candidate is already frozen")
    if not config["selected_donors"]:
        write_json(FIT, {"fit_protocol_sha256": sha(LOCK), "selected": {}, "failure": "No native donor release"})
        return
    net, tokenizer = panel.open_role(plan, panel.BASE, device)
    verified = recertify(net, tokenizer, plan, config)
    teacher_by_row = {}
    for key, hit in verified.items():
        for step in hit["winning"]["competitive_steps"]:
            teacher_by_row.setdefault(step["target"], set()).add(config["selected_donors"][key])
    ids = sorted(teacher_by_row)
    if not ids or len(ids) > config["maximum_rows"]:
        write_json(FIT, {"fit_protocol_sha256": sha(LOCK), "selected": list(verified),
                         "editable_rows": ids, "failure": "GPU0 release replay produced no feasible fixed row budget"})
        return
    edited = torch.tensor(ids, device=device)
    anchor = net.lm_head.weight.index_select(0, edited)
    baseline = panel.prior.READ(panel.output_path(panel.BASE, "adapt"))["rows"]
    known = {r["id"] for r in baseline if r["strict"]}
    guards = [q for q in plan["cases"]["adapt"] if q["id"] in known] + old_guards()
    frames = []
    for case in [q for q in plan["cases"]["adapt"] if q["id"] in verified] + guards:
        witness = verified.get(case["id"])
        trace = solver.capture(net, tokenizer, plan, config, case, witness, edited)
        print("captured", case["id"], "release" if witness else "guard", len(trace), flush=True)
        frames.extend(trace)
    if set(verified) != {f.key for f in frames if f.kind == "fork"}:
        raise ValueError("A captured action path was lost")
    joint, passes = solver.fit_frames(frames, anchor, edited, config)
    controls = {"ids": edited.cpu(), "raw_teacher_rows": raw_weight_control(plan, teacher_by_row, ids, anchor, joint)}
    individual = {}
    for role in panel.DONORS:
        keys = {q for q in verified if config["selected_donors"][q] == role}
        if keys:
            group = [f for f in frames if f.kind == "guard" or f.key in keys]
            try:
                rows, _ = solver.fit_frames(group, anchor, edited, config)
            except ValueError as error:
                individual[role] = str(error)
                continue
            controls[f"only_{role}"] = rows.contiguous()
    save_file(controls, CONTROLS)
    counts = {kind: sum(f.kind == kind for f in frames) for kind in ("fork", "witness", "guard")}
    norms = (joint.float() - anchor.float().cpu()).norm(dim=1)
    raw_norms = (controls["raw_teacher_rows"].float()-anchor.float().cpu()).norm(dim=1)
    summary = {"fit_protocol_sha256": sha(LOCK), "recertified_raw_sha256": sha(RECERTIFIED),
               "groups": {k: config["selected_donors"][k] for k in verified},
               "teacher_by_row": {k: sorted(v) for k, v in teacher_by_row.items()}, "states": counts,
               "case_frames": {q: sum(f.key == q for f in frames) for q in sorted({f.key for f in frames})},
               "passes": passes, "control_row_norms": raw_norms.tolist(), "joint_row_norms": norms.tolist(),
               "controls": list(controls.keys() - {"ids"}), "source_fit_failures": individual}
    write_json(FIT, summary)
    del net
    export(plan, edited.cpu(), joint, config)


if __name__ == "__main__":
    config_plan = panel.freeze()
    fitting = freeze(config_plan)
    with (panel.prior.CORE.panel.WORK.parent / "cuda0.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("highest")
        fit(config_plan, fitting, torch.device("cuda:0"))
