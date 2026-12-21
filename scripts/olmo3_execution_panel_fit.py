"""Jointly write several verified program releases into fixed native BF16 output rows."""

import argparse
from dataclasses import dataclass
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
from scipy.optimize import minimize
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from scripts import olmo3_execution_panel as panel
from scripts import olmo3_execution_prefix_oracle as oracle
from scripts.ifeval_run import sha, verify, write_json


LOCK = panel.REPORT / "fit_protocol.json"
FIT = panel.REPORT / "joint_fit.json"
MARGIN = 0.25
GUARD = 0.125
MAX_ROUNDS = 12
MAX_CHANGED_ROWS = 48
MAX_RELATIVE_ROW = 0.14
ADD_IN_ROUND = 48
RIDGE = 1e-9
CHUNK = 32


def freeze():
    if LOCK.exists():
        config = panel.READ(LOCK)
        for p, digest in config["pins"].items():
            verify(Path(p), digest)
        return config
    plan = panel.freeze()
    receipt_path = panel.REPORT / "native_oracles.json"
    receipt = panel.READ(receipt_path)
    verify(panel.LOCK, receipt["protocol_sha256"])
    raw = Path(receipt["raw"])
    verify(raw, receipt["raw_sha256"])
    runs = panel.READ(raw)["outcomes"]
    winning = [key for key,r in runs.items() if "winning" in r]
    if not winning:
        raise ValueError("No native strict executions were causally reached on the frozen support cases")
    changed = sorted({t["target"] for key in winning for t in runs[key]["winning"]["competitive_steps"]})
    if len(changed) > MAX_CHANGED_ROWS:
        raise ValueError("Causal target row count exceeds the frozen edit scope")
    adaptation = panel.output_path(panel.BASE, "adapt")
    receipt_adapt = panel.REPORT / f"{panel.BASE}_adapt.json"
    verify(adaptation, panel.READ(receipt_adapt)["raw_sha256"])
    deps = (Path(__file__), Path(panel.__file__), Path(oracle.__file__), panel.LOCK,
            receipt_path, raw, receipt_adapt, adaptation)
    config = {"pins": {str(p): sha(p) for p in deps}, "witnesses": winning, "oracle_raw": str(raw),
              "base_adapt_raw": str(adaptation), "changed_target_rows": changed, "margin": MARGIN, "guard": GUARD,
              "max_rounds": MAX_ROUNDS, "row_relative_limit": MAX_RELATIVE_ROW,
              "compressed_parameters": plan["baseline"]["parameters"],
              "scope": "Full successful paths, including release and natural EOS, from the actual cached student "
                       "oracle. Preserve old successful natural trajectories and support successes. At each seen "
                       "state compare the desired token to every mutable row and the best frozen vocabulary "
                       "row; add active violations as sparse row-pair constraints. Verify the rounded native "
                       "row response at all states. Report simulated independent overlay interference without "
                       "selecting between outputs on the holdout."}
    write_json(LOCK, config)
    return config


@dataclass
class Frame:
    key: str
    kind: str
    offset: int
    desired: int
    hidden: torch.Tensor
    editable_scores: torch.Tensor
    immutable_token: int
    immutable_score: float
    native_top: int
    floor: float


def capture(net, tok, plan, config, case, witness, edited):
    frames = []
    patcher = None
    if witness is not None:
        winner = witness["winning"]
        patcher = oracle.BranchPatch(case["input_ids"], witness["native_single"]["tokens"], winner["branch_words"],
                                     winner["first_different"], winner["forced_count"])
        forced = {s["generated_index"]: s["target"] for s in winner["competitive_steps"]}
    else:
        forced = {}

    def tap(_module, args, result):
        hidden = args[0].reshape(-1, net.config.hidden_size)[-1].detach()
        score = result.reshape(-1, result.shape[-1])[-1].detach().float()
        step = len(frames)
        native_top = int(score.argmax())
        wanted = forced.get(step, native_top)
        fixed = score.scatter(0, edited, -torch.inf)
        best, best_id = fixed.max(0)
        rivals = score.clone()
        rivals[wanted] = -torch.inf
        margin = float(score[wanted]-rivals.max())
        kind = "fork" if step in forced else ("witness" if witness is not None else "guard")
        floor = config["margin"] if kind == "fork" else max(0.0, min(margin, config["guard"]))
        frames.append(Frame(case["id"], kind, step, wanted, hidden.cpu(), score[edited].cpu(),
                            int(best_id), float(best), native_top, floor))

    handle = net.lm_head.register_forward_hook(tap)
    try:
        actual = oracle.generate(net, tok, case, plan, branch=patcher)[0]
    finally:
        handle.remove()
    if witness is not None and (not actual["strict"] or actual["tokens"] != witness["winning"]["generated"]["tokens"]
                               or patcher.steps != witness["winning"]["competitive_steps"]):
        raise ValueError(f"Oracle witness does not exactly replay from its cached path: {case['id']}")
    if not actual["strict"]:
        return []
    if len(frames) != len(actual["tokens"])+1 or frames[-1].desired not in plan["stops"]:
        raise ValueError(f"Successful code path omitted its native terminal action: {case['id']}")
    return frames


def constraint_solve(active, states, scores, rows):
    keys = list(active)
    pos = np.asarray([x[0] for x in keys])
    winner = np.asarray([x[1] for x in keys])
    rival = np.asarray([x[2] for x in keys])
    # Immutable rows have an all-zero coefficient in the editable row space.
    incidence = ((winner[:, None] == winner) & (winner[:, None] < rows)).astype(float)
    incidence += (rival[:, None] == rival) & (rival[:, None] < rows)
    incidence -= (winner[:, None] == rival) & (winner[:, None] < rows)
    incidence -= (rival[:, None] == winner) & (rival[:, None] < rows)
    compact = states[pos]
    gram = (compact @ compact.T)*incidence
    typical = float(np.mean(np.diag(gram)))
    if typical <= 0 or not np.isfinite(typical):
        raise ValueError("No editable row can satisfy the selected constraint system")
    hessian = gram+np.eye(len(keys))*typical*RIDGE
    rhs = np.array([active[key] for key in keys])-scores[pos,winner]+scores[pos,rival]

    def objective(dual):
        gradient = hessian @ dual-rhs
        return float(dual @ (gradient-rhs)*0.5), gradient

    fit = minimize(objective, np.zeros(len(keys)), jac=True, method="L-BFGS-B",
                   bounds=[(0.0, None)]*len(keys), options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 4000})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Joint competitive dual did not converge: {fit.message}")
    result = np.zeros((rows, states.shape[1]), dtype=np.float64)
    for tokens, sign in ((winner, 1), (rival, -1)):
        move = tokens < rows
        np.add.at(result, tokens[move], sign*fit.x[move, None]*compact[move])
    return torch.from_numpy(result.astype(np.float32))


@torch.no_grad()
def fit_frames(frames, anchor, edited, config):
    width = len(edited)
    device = anchor.device
    features = torch.stack([f.hidden for f in frames])
    original = torch.cat((torch.stack([f.editable_scores for f in frames]),
                          torch.tensor([f.immutable_score for f in frames])[:,None]), 1).numpy()
    labels = np.column_stack((np.tile(edited.cpu().numpy(), (len(frames), 1)),
                              np.array([f.immutable_token for f in frames])))
    rownums = np.arange(len(frames))
    desired = np.argmax(labels == np.array([f.desired for f in frames])[:,None], axis=1)
    if not np.array_equal(labels[rownums,desired], np.array([f.desired for f in frames])):
        raise ValueError("At least one desired token is neither editable nor the best immutable alternative")
    floors = np.array([f.floor for f in frames])
    states = features.double().numpy()
    norm = anchor.float().norm(dim=1).cpu().clamp_min(1e-12)
    reference = [F.linear(x.to(device),anchor).float().cpu() for x in features.split(CHUNK)]
    active, passes = {}, []

    def assess(value):
        changed = [F.linear(x.to(device),value).float().cpu() for x in features.split(CHUNK)]
        mapped = torch.cat([a-b for a,b in zip(changed,reference,strict=True)])
        changed_scores = (torch.from_numpy(original[:, :width])+mapped).bfloat16().float().numpy()
        scores = np.column_stack((changed_scores,original[:,width]))
        masked = scores.copy()
        masked[rownums,desired] = -np.inf
        second_score = masked.max(axis=1)
        second_id = np.where(masked == second_score[:,None], labels, np.iinfo(np.int64).max).argmin(axis=1)
        margin = scores[rownums,desired]-scores[rownums,second_id]
        violation = (margin < floors-1e-6) | ((margin == 0) & (labels[rownums,second_id] < labels[rownums,desired]))
        return margin, violation, second_id

    value = anchor
    for i in range(config["max_rounds"]+1):
        margins, violations, second = assess(value)
        relative = (value.float()-anchor.float()).norm(dim=1).cpu()/norm
        record = {"step": i, "active": len(active), "violations": int(violations.sum()),
                  "relative_max": float(relative.max()),
                  "states": {k: sum(f.kind == k for f in frames) for k in ("fork", "witness", "guard")},
                  "violations_by_kind": {k: sum(bool(v) and f.kind == k for v,f in zip(violations,frames,strict=True))
                                         for k in ("fork", "witness", "guard")}}
        passes.append(record)
        print("competitive constraints", record, flush=True)
        if not violations.any():
            if float(relative.max()) > config["row_relative_limit"]:
                raise ValueError("Rounded edit exceeds the frozen trusted per-row displacement")
            return value.cpu(), passes
        if i == config["max_rounds"]:
            break
        priority = sorted(np.flatnonzero(violations), key=lambda j: (frames[j].kind!="fork", margins[j]-floors[j], j))
        native_delta = (value.float()-anchor.float()).cpu()
        for j in priority[:ADD_IN_ROUND]:
            target, rival = int(desired[j]), int(second[j])
            key = (int(j),target,rival)
            if target == rival or (target == width and rival == width):
                raise ValueError("A fixed row pair cannot be changed by the intended edit")
            actual_change = 0.0
            if target < width:
                actual_change += float(torch.dot(features[j].float(),native_delta[target]))
            if rival < width:
                actual_change -= float(torch.dot(features[j].float(),native_delta[rival]))
            required = float(floors[j]+original[j,rival]-original[j,target])
            current = float(floors[j]-margins[j]+actual_change)
            active[key] = max(required, current, active.get(key, 0.0))+0.0625
        delta = constraint_solve(active,states,original,width)
        value = (anchor.float()+delta.to(device)).bfloat16()
    raise ValueError(f"The fixed active set did not clear native competitive violations: {passes[-1]}")


def export(plan, edited, rows, config):
    path = Path(plan["baseline"]["path"])
    physical = load_file(path/"model.safetensors")
    parents = [load_file(path/k) for k in panel.CORE.AUX]
    current = physical[panel.READOUT]
    changed = (current[edited] != rows).any(dim=1)
    ids = edited[changed]
    if len(ids) == 0:
        raise ValueError("A successful fit must alter physical readout rows")
    current.index_copy_(0, ids, rows[changed])
    metadata = {"changed_tensors": [panel.READOUT], "changed_readout_rows": ids.tolist(),
                "native_oracle_fit_sha256": sha(FIT), "oracle_receipt_sha256": sha(panel.REPORT/"native_oracles.json")}
    with patch.multiple(panel.CORE,REPORT=panel.REPORT,WORK=panel.WORK,LOCK=LOCK):
        panel.CORE.record_package(panel.RELEASE, physical, parents, panel.READ(path/"config.json"),
                                  panel.READ(path/"mapping.json"), path, metadata, config)


@torch.inference_mode()
def build(plan, config, device):
    source = panel.READ(Path(config["oracle_raw"]))["outcomes"]
    oracle_base = {x["id"]:x for x in panel.READ(Path(config["base_adapt_raw"]))["rows"]}
    net = oracle.parent.open_model(plan["baseline"],device)
    tok = Tokenizer.from_file(str(Path(plan["baseline"]["path"])/"tokenizer.json"))
    edited = torch.tensor(config["changed_target_rows"],device=device)
    states = []
    for case in plan["cases"]["adapt"] + plan["old_repaired"]:
        id_ = case["id"]
        witness = source[id_] if id_ in config["witnesses"] else None
        if witness is None and id_ in oracle_base and not oracle_base[id_]["strict"]:
            continue
        captured = capture(net,tok,plan,config,case,witness,edited)
        states.extend(captured)
        print(id_, "witness" if witness else "protected", len(captured), flush=True)
    anchor = net.lm_head.weight[edited].detach()
    if len({x.key for x in states if x.kind == "fork"}) != len(config["witnesses"]):
        raise ValueError("Every chosen successful release must be captured")
    rows, passes = fit_frames(states,anchor,edited,config)
    changed = (anchor.cpu() != rows).sum(dim=1).tolist()
    summary = {"protocol_sha256": sha(LOCK), "passes": passes, "changed_coordinates_count_by_row": changed,
               "case_frame_counts": {key: sum(f.key == key for f in states) for key in sorted({f.key for f in states})}}
    # Report disagreement of independently feasible local edits on actual joint guard states.
    if len(config["witnesses"]) > 1:
        separate = []
        for key in config["witnesses"]:
            subset = [f for f in states if f.kind == "guard" or f.key == key]
            try:
                local, _ = fit_frames(subset,anchor,edited,config)
            except ValueError as err:
                separate.append({"case":key,"infeasible_separate":str(err)})
                continue
            separate.append({"case":key, "changed_existing_rows": int((local!=anchor.cpu()).any(1).sum()),
                             "delta":local.float()-anchor.float().cpu()})
        if all("delta" in x for x in separate):
            base = anchor.float().cpu()
            combined = (base+sum(x["delta"] for x in separate)).bfloat16()
            # The logit envelope for immutable rows was captured from the exact native prefix.
            x = torch.stack([f.hidden for f in states]).to(device)
            b = F.linear(x,anchor).float().cpu()
            tentative = (torch.stack([f.editable_scores for f in states])+
                         F.linear(x,combined.to(device)).float().cpu()-b).bfloat16().float()
            acts = []
            tokens = edited.cpu().tolist()
            for f, l in zip(states,tentative.tolist(),strict=True):
                top = max(zip(l+[f.immutable_score],tokens+[f.immutable_token]),key=lambda q:(q[0],-q[1]))[1]
                if top != f.desired:
                    acts.append({"case":f.key,"kind":f.kind,"offset":f.offset,"desired":f.desired,"overlay":top})
            summary["independent_addition_diagnostic"] = {"actual_top1_conflicts": acts, "states": len(states)}
        else:
            summary["independent_addition_diagnostic"] = {"individual": [x for x in separate if "delta" not in x]}
    write_json(FIT,summary)
    del net
    export(plan,edited.cpu(),rows,config)


if __name__ == "__main__":
    plan, config = panel.freeze(), freeze()
    gpu = plan["primary_gpu"]
    with (panel.CORE.panel.WORK.parent/f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        build(plan,config,device)
