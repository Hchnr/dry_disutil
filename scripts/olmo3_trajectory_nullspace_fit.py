"""Fit last-down fork actions outside the span of every protected oracle input."""

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.functional import linear

from scripts import olmo3_trajectory_nullspace_capture as oracle
from scripts.ifeval_run import sha, verify, write_json

old = oracle.previous
probe = oracle.probe
REPORT, WORK = oracle.REPORT, oracle.WORK
LOCK = REPORT / "fit_protocol.json"
SCALES = (.75, 1., 1.5, 2., 3.)
FEEDBACK = (0, 2, 6)
RELATIVE_CAP = .002
FORK_MARGIN = .375
RIDGE = .02


def read_tapes():
    record = oracle.freeze()
    receipts = {}
    for part in (0, 1):
        path = REPORT / f"oracle_part{part}.json"
        receipt = probe.fit_read(path)
        verify(oracle.LOCK, receipt["oracle_protocol_sha256"])
        for k, spec in receipt["tapes"].items():
            if k in receipts:
                raise ValueError("Duplicated oracle tape")
            verify(spec["path"], spec["sha256"])
            receipts[k] = spec
    if set(receipts) != {"guards", *(r["id"] for r in record["cases"])}:
        raise ValueError("Oracle tapes do not match the frozen cohort")
    return receipts


def freeze():
    oracle.freeze()
    if LOCK.exists():
        record = probe.fit_read(LOCK)
        for f, digest in record["pins"].items():
            verify(f, digest)
        return record
    files = (Path(__file__), oracle.LOCK, Path(oracle.__file__), Path(old.__file__),
             Path("src/drydistill/olmo_decode.py"))
    record = {"pins": {str(f): sha(f) for f in files}, "target_tensor": old.TARGET, "scales": SCALES,
              "feedback_rounds": FEEDBACK, "body_relative_frobenius_cap": RELATIVE_CAP,
              "fork_margin": FORK_MARGIN, "ridge": RIDGE, "minimum_exact_oracle_paths": 2,
              "minimum_old_guard_winners": 22, "maximum_equal_dose_error": .005,
              "basis": "FP64 thin QR of all exact baseline inputs outside the five forced actions, including "
                       "pre-fork and natural EOS states, and all previously frozen old guards. No score filters.",
              "solve": "Project the fork input to the QR complement. Use derivatives through the two real RMS "
                       "normalizations for the top three rivals at each of the five branches. Solve the normalized "
                       "ridge Gram system in closed form. All continuous edited outputs are zero on protected inputs.",
              "rounding": "For each scale and fixed feedback count, subtract the protected component of the actual "
                          "BF16-rounded update from the shadow delta at unit rate. Use a fresh shadow for every scale.",
              "admission": "Before searching, verify exact native BF16 winners, top values and down outputs for the "
                           "unchanged shape-preserving tail graph. Scan the frozen order SCALES × FEEDBACK; first "
                           "candidate preserving every action and native EOS on at least two complete oracle paths, "
                           "at least 22 old guard winners, and with both matched reverse norm and superior complete "
                           "oracle count qualifies. Cold native free generation validates the predicted paths."}
    write_json(LOCK, record)
    return record


def load_data(specs):
    plan = oracle.freeze()
    paths = []
    for row in plan["cases"]:
        data = load_file(specs[row["id"]]["path"])
        if len(data["target"]) != row["positions"]:
            raise ValueError("Trajectory tape length changed")
        paths.append(row | {"data": data})
    return paths, load_file(specs["guards"]["path"])


def solve(net, paths, guards):
    labels, native, activations, grads, demands, protected = [], [], [], [], [], []
    device = net.lm_head.weight.device
    for row in paths:
        data = row["data"]
        fork, length = row["fork"], row["actions"]
        protected.extend((data["activation"][:fork], data["activation"][fork + length:]))
        for i in range(fork, fork + length):
            positive = int(data["target"][i])
            state = {k: data[k][i] for k in ("down", "residual")}
            logits = data["fork_logits"][i - fork].float()
            rivals = [int(t) for t in data["leaders"][i] if int(t) != positive][:3]
            for other in rivals:
                margin = float(logits[positive] - logits[other])
                if margin >= FORK_MARGIN:
                    continue
                activations.append(data["activation"][i])
                grads.append(old.contrast(net, state, positive, other))
                demands.append(FORK_MARGIN - margin)
                labels.append((row["id"], i, positive, other))
                native.append(margin)
    protected.append(guards["feature"])
    P = torch.cat(protected).to(device=device, dtype=torch.float64)
    if P.shape[0] >= P.shape[1]:
        raise ValueError("Full downstream nullspace has no guaranteed free dimension")
    Q = torch.linalg.qr(P.T, mode="reduced").Q.contiguous()
    H = torch.stack(activations).to(device=device, dtype=torch.float64)
    projected = H - (H @ Q) @ Q.T
    G = torch.stack(grads).to(device)
    kernel = (G @ G.T) * (projected @ projected.T)
    norm = kernel.diag().sqrt()
    if (norm <= 1e-12).any():
        raise ValueError("The exact trajectory consumes a required fork direction")
    normalized = kernel / norm[:, None] / norm[None, :]
    normalized.diagonal().add_(RIDGE)
    target = torch.tensor(demands, device=device, dtype=torch.float64)
    alpha = torch.linalg.solve(normalized, target / norm) / norm
    ideal = G.T @ (alpha[:, None] * projected)
    protected_leakage = float((ideal @ Q).norm() / ideal.norm())
    if protected_leakage > 1e-10:
        raise ValueError("The continuous writeback leaks outside the protected nullspace")
    geometry = {"protected_rows": P.shape[0], "activation_width": P.shape[1], "complement_columns": Q.shape[0] - Q.shape[1],
                "fork_constraints": len(labels), "rank_bound_before_rounding": len(labels),
                "protected_basis_error": protected_leakage, "full_fork_feature_norms": H.norm(dim=1).tolist(),
                "projected_fork_feature_norms": projected.norm(dim=1).tolist(), "native_fork_margins": native,
                "linear_predicted_fork_margins": (torch.tensor(native, device=device) + kernel @ alpha).tolist(),
                "sites": labels}
    return ideal.float(), Q.float(), geometry


class Tail:
    """Exact B1 BF16 readout with cached residuals and last-down inputs."""

    def __init__(self, net, paths, guards):
        self.post = net.model.layers[-1].post_feedforward_layernorm
        self.final = net.model.norm
        self.head = net.lm_head
        self.weight = net.model.layers[-1].mlp.down_proj.weight
        self.device = self.weight.device
        self.paths = paths
        self.n = sum(row["positions"] - 1 for row in paths)
        flat = {}
        for name in ("activation", "residual", "down", "target"):
            from_guards = "feature" if name == "activation" else name
            flat[name] = torch.cat([r["data"][name][1:] for r in paths] + [guards[from_guards]]).to(self.device)
        self.flat = flat
        self.expected_guard = guards["target"]
        self.index = torch.zeros(1, dtype=torch.long, device=self.device)
        length = len(flat["activation"])
        self.winner = torch.empty(length, dtype=torch.long, device=self.device)
        self.margin = torch.empty(length, device=self.device)
        self.values = torch.empty((length, oracle.TOP), dtype=self.weight.dtype, device=self.device)
        self.down_equal = torch.empty(length, dtype=torch.bool, device=self.device)
        self.down_leak = torch.empty(length, device=self.device)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
            self.index.zero_()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.step()

    def response(self, activation, residual, target, old_down):
        down = linear(activation, self.weight)
        hidden = residual + self.post(down)[:, -1:]
        logits = self.head(self.final(hidden[:, -1]))
        values, indices = logits.topk(oracle.TOP, dim=-1)
        best_other = torch.where(indices[:, 0] == target, values[:, 1], values[:, 0])
        selected = logits.gather(1, target.long().reshape(-1, 1))[:, 0]
        difference = down[:, -1].float() - old_down.float()
        return (logits.argmax(-1), selected.float() - best_other.float(), values, difference.eq(0).all(-1),
                difference.square().sum(-1))

    def step(self):
        i = self.index
        data = {name: value.index_select(0, i) for name, value in self.flat.items()}
        values = self.response(data["activation"][:, None], data["residual"][:, None], data["target"], data["down"])
        for dest, src in zip((self.winner, self.margin, self.values, self.down_equal, self.down_leak), values, strict=True):
            dest.index_copy_(0, i, src)
        i.add_(1)

    def run(self, weight, check_baseline=False):
        self.weight.copy_(weight)
        self.index.zero_()
        for _ in range(len(self.flat["activation"])):
            self.graph.replay()
        result = []
        start = 0
        for row in self.paths:
            data = row["data"]
            stop = start + row["positions"] - 1
            pre = self.response(data["prefill_activation"].to(self.device), data["residual"][:1, None].to(self.device),
                                data["target"][:1].to(self.device), data["down"][:1].to(self.device))
            source = (self.winner, self.margin, self.values, self.down_equal, self.down_leak)
            winner, margin, values, exact, leak = [torch.cat((a, x[start:stop])).cpu()
                                                   for a, x in zip(pre, source, strict=True)]
            start = stop
            if check_baseline and (not torch.equal(winner, data["native"])
                                   or not torch.equal(values, data["values"]) or not bool(exact.all())):
                raise ValueError(f"Unedited native BF16 tail replay diverged on {row['id']}")
            errors = (winner != data["target"]).nonzero().flatten().tolist()
            acts = range(row["fork"], row["fork"] + row["actions"])
            guarded = torch.ones(len(winner), dtype=torch.bool)
            guarded[row["fork"]:acts.stop] = False
            result.append({"id": row["id"], "positions": len(winner), "errors": len(errors),
                           "first_error": errors[0] if errors else None, "error_positions": errors,
                           "fork_winners": sum(i not in errors for i in acts), "fork_margins": margin[list(acts)].tolist(),
                           "eos_winner": len(winner) - 1 not in errors,
                           "protected_exact_down_outputs": int(exact[guarded].sum()),
                           "protected_down_output_squared_change": float(leak[guarded].double().sum())})
        held = int(self.winner[self.n:].cpu().eq(self.expected_guard).sum())
        if check_baseline and (held != len(self.expected_guard) or not bool(self.down_equal[self.n:].all())):
            raise ValueError("Unedited tail replay diverged on old guard shapes")
        return {"cases": result, "complete": sum(r["errors"] == 0 for r in result), "old_guards": held}


def dose(weight, base):
    return float((weight.float() - base.float()).square().sum(dtype=torch.float64))


def store_models(weights, parent):
    out = {}
    with ExitStack() as stack:
        cp = old.Checkpoint(stack, parent)
        target_shard = cp.index[old.TARGET]
        for role, weight in weights.items():
            folder = WORK / role
            folder.mkdir(exist_ok=True)
            for f in Path(parent["path"]).iterdir():
                if f.is_file() and f.name != target_shard:
                    shutil.copy2(f, folder / f.name)
            tensors = {k: (weight.cpu() if k == old.TARGET else cp.tensor(k))
                       for k, f in cp.index.items() if f == target_shard}
            pending = folder / f"{target_shard}.pending"
            save_file(tensors, str(pending), metadata={"format": "pt"})
            with safe_open(pending, framework="pt", device="cpu") as stored:
                if any(not torch.equal(stored.get_tensor(k).view(torch.int16), w.view(torch.int16)) for k, w in tensors.items()):
                    raise ValueError("The cold artifact did not preserve exact BF16 weights")
            pending.replace(folder / target_shard)
            shards = {f: sha(folder / f) for f in cp.files}
            if any(shards[f] != parent["shards"][f] for f in cp.files if f != target_shard):
                raise ValueError("A copied unrelated shard changed")
            out[role] = {"path": str(folder), "shards": shards}
            write_json(REPORT / f"{role}.json", {"fit_protocol_sha256": sha(LOCK), "model": out[role],
                                                "parameters": probe.BASE.PARAMETERS, "changed_tensor": old.TARGET})
    return out


@torch.inference_mode()
def construct(device):
    plan = freeze()
    tapes = read_tapes()
    rows, guards = load_data(tapes)
    parent = oracle.freeze()["parent"]
    net = old.load(parent, device)
    edit, Q, geometry = solve(net, rows, guards)
    print("continuous geometry", {k: geometry[k] for k in ("protected_rows", "complement_columns", "protected_basis_error")},
          "fork feature norm fractions", [round(a / b, 4) for a, b in zip(
              geometry["projected_fork_feature_norms"], geometry["full_fork_feature_norms"], strict=True)], flush=True)
    tail = Tail(net, rows, guards)
    base = tail.weight.detach().clone()
    baseline = tail.run(base, check_baseline=True)
    print("bit-identical B1 source tape reconstruction", baseline["old_guards"], flush=True)
    size = float(base.float().norm())
    max_scale = size * plan["body_relative_frobenius_cap"] / float(edit.norm())
    record = {"fit_protocol_sha256": sha(LOCK), "tapes": tapes, "geometry": geometry,
              "baseline": baseline, "trials": [], "artifact_ready": False}
    write_json(REPORT / "construction.json", record)
    for factor in sorted({min(s, max_scale) for s in plan["scales"]}):
        shadow = edit * factor
        for iteration in range(max(plan["feedback_rounds"]) + 1):
            fitted = (base.float() + shadow).bfloat16()
            if iteration in plan["feedback_rounds"]:
                candidate = tail.run(fitted)
                energy = dose(fitted, base)
                trial = {"scale": factor, "feedback": iteration, "relative_dose": energy ** .5 / size,
                         "squared_dose": energy, "fitted": candidate}
                record["trials"].append(trial)
                print("candidate", factor, iteration, round(trial["relative_dose"], 7),
                      "oracle mismatch counts", [r["errors"] for r in candidate["cases"]], flush=True)
                if (candidate["complete"] >= plan["minimum_exact_oracle_paths"]
                        and candidate["old_guards"] >= plan["minimum_old_guard_winners"]
                        and trial["relative_dose"] <= plan["body_relative_frobenius_cap"]):
                    reverse, matched = old.opposite(base.cpu(), shadow.cpu(), 1., energy)
                    opposite = tail.run(reverse.to(device))
                    trial["reverse"] = opposite
                    trial["reverse_squared_dose"] = matched
                    if (opposite["complete"] < candidate["complete"]
                            and abs(matched - energy) <= energy * plan["maximum_equal_dose_error"]):
                        record["models"] = store_models({"fitted": fitted, "reverse": reverse}, parent)
                        record["artifact_ready"] = True
                        write_json(REPORT / "construction.json", record)
                        return
                write_json(REPORT / "construction.json", record)
            if iteration < max(plan["feedback_rounds"]):
                actual = fitted.float() - base.float()
                shadow = shadow - (actual @ Q) @ Q.T
    write_json(REPORT / "construction.json", record | {"decision": "The frozen full-trajectory gate did not pass."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "construct"))
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    else:
        construct(args.device)
