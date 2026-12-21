"""Use the native RMSNorm Jacobians to write competing logits into the final FFN."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import minimize
import torch
from torch.nn.functional import linear

from scripts import capture_olmo31_sorting_ffn_paths as source
from scripts.ifeval_run import sha, verify, write_json


study, suite, guard = source.study, source.suite, source.guard
REPORT, WORK = source.REPORT, source.WORK
LOCK = REPORT / "fit_protocol.json"
PROOF = REPORT / "candidate.json"
ROLE = "ffn_margin_transport"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    capture = study.leases.pinned(source.OUT)
    refs = (Path(__file__), source.LOCK, source.OUT)
    protocol = {"pins": {str(p): sha(p) for p in refs}, "capture_positions": capture["positions"],
                "rank": 18, "source_margin": .15, "guard_margin": .03125, "updates": 14,
                "add_per_round": 32, "screen_chunk": 96,
                "scope": "Orthonormal motor directions from the genuine readout margin Jacobian, with "
                         "both actual RMS norms represented. Rebase increments on exact archived BF16 "
                         "activations to cancel flattened-layout rounding. Least Frobenius update in this "
                         "span, corrected against full BF16 head logits on the same training cache. "
                         "No inverse gain and no gradient updates to a full teacher model. "
                         "The original LM head is held fixed throughout."}
    write_json(LOCK, protocol)
    return protocol


def pullback(x, vector, gain, eps):
    inverse = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    weighted = gain * vector
    return (weighted - x * (x * weighted).mean(-1, keepdim=True) * inverse.square()) * inverse


def bf16_rms(x, gain, eps):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps) * gain).to(torch.bfloat16)


class CacheGeometry:
    def __init__(self, raw, spec, plan, device):
        saved = Path(spec["path"]) / "model.safetensors"
        verify(saved, spec["weights_sha256"])
        settings = study.READ(Path(spec["path"]) / "config.json")
        self.device = device
        self.rank = plan["rank"]
        layer = settings["num_hidden_layers"] - 1
        self.ffn = f"model.layers.{layer}.mlp.down_proj.weight"
        norm = f"model.layers.{layer}.post_feedforward_layernorm.weight"
        self.eps = settings["rms_norm_eps"]
        with safe_open(saved, framework="pt", device="cpu") as weights:
            self.weight = weights.get_tensor(self.ffn).to(device)
            self.head = weights.get_tensor("lm_head.weight").to(device)
            self.inner_gain = weights.get_tensor(norm).to(device).float()
            self.outer_gain = weights.get_tensor("model.norm.weight").to(device).float()
        def on_gpu(key):
            return torch.from_numpy(raw[key]).to(device)
        self.skip, self.down, self.z, self.normed = (on_gpu(key).view(torch.bfloat16)
                                                     for key in ("skip", "down", "swiglu", "head"))
        self.final = self.skip + bf16_rms(self.down, self.inner_gain, self.eps)
        self.ref_head = bf16_rms(self.final, self.outer_gain, self.eps)
        self.flat_head_rows = int((self.ref_head == self.normed).all(dim=1).sum())
        self.flat_head_values = int((self.ref_head == self.normed).sum())
        self.win = on_gpu("desired")
        self.source = on_gpu("source_change")
        self.top = on_gpu("rivals").long()
        self.top_score = on_gpu("scores")
        self.want_score = on_gpu("desired_score")
        self.native_weight = self.weight.float()
        self.chunk = plan["screen_chunk"]
        idx = self.source.nonzero()[:, 0]
        other = on_gpu("native")[idx]
        w = self.head[self.win[idx]].float() - self.head[other].float()
        native_v = pullback(self.final[idx].float(), w, self.outer_gain, self.eps)
        rows = pullback(self.down[idx].float(), native_v, self.inner_gain, self.eps)
        _, spectrum, v = torch.linalg.svd(rows, full_matrices=False)
        self.spectrum = spectrum.cpu().tolist()
        self.basis = v[:self.rank].T.contiguous()
        self.ref_down = torch.cat([linear(self.z[idx], self.weight)
                                   for idx in torch.arange(len(self.z), device=device).split(self.chunk)])
        self.down_AA_exact = int((self.ref_down == self.down).all(dim=1).sum())

    def pair_beta(self, i, rival):
        vector = self.head[self.win[i]].float() - self.head[rival].float()
        v = pullback(self.final[i].float(), vector, self.outer_gain, self.eps)
        return pullback(self.down[i].float(), v, self.inner_gain, self.eps) @ self.basis

    def model_h(self, idx, weight):
        native = linear(self.z[idx], weight)
        delta = native.float() - self.ref_down[idx].float()
        changed = (self.down[idx].float() + delta).to(torch.bfloat16)
        flat = bf16_rms(self.skip[idx] + bf16_rms(changed, self.inner_gain, self.eps),
                       self.outer_gain, self.eps)
        return (self.normed[idx].float() + (flat.float() - self.ref_head[idx].float())).to(torch.bfloat16)

    def planned_changes(self, coefficient):
        return (self.native_weight + self.basis @ coefficient).to(torch.bfloat16)


def screen(cache, theta):
    weight = cache.planned_changes(theta)
    records = []
    for idx in torch.arange(len(cache.z), device=cache.device).split(cache.chunk):
        h = cache.model_h(idx, weight)
        original = linear(cache.normed[idx], cache.head).float()
        logits = linear(h, cache.head).float()
        known = cache.top[idx]
        logits.scatter_(1, known, cache.top_score[idx] + logits.gather(1, known) - original.gather(1, known))
        wanted = cache.win[idx, None]
        old_want = original.gather(1, wanted)[:, 0]
        predicted = logits.gather(1, wanted)[:, 0]
        present = (known == wanted).any(dim=1)
        scores = torch.where(present, predicted, cache.want_score[idx] + predicted - old_want)
        logits.scatter_(1, wanted, -torch.inf)
        enemy, rival = logits.max(1)
        old_enemy = original.gather(1, rival[:, None])[:, 0]
        hits = known == rival[:, None]
        saved = torch.where(hits, cache.top_score[idx], -torch.inf).max(1).values
        native_gap = cache.want_score[idx] - torch.where(hits.any(1), saved, old_enemy)
        margin = scores - enemy
        predicted_win = (margin > 0) | ((margin == 0) & (wanted[:, 0] < rival))
        records.append(torch.stack((rival.float(), margin, native_gap, predicted_win.float()), dim=1).cpu())
    return torch.cat(records).numpy()


def constrained(cache, active, z):
    chosen = sorted(active)
    i = torch.tensor([q[0] for q in chosen], device=cache.device)
    t = torch.tensor([q[1] for q in chosen], device=cache.device)
    c = cache.pair_beta(i, t).cpu().double().numpy()
    h = z[i.cpu().numpy()].astype(np.float64)
    length = np.linalg.norm(c, axis=1) * np.linalg.norm(h, axis=1)
    if any(length <= 1e-12):
        raise ValueError("An active BF16 decision had no linear response")
    right = np.array([active[key] for key in chosen]) / length
    gram = (c @ c.T) * (h @ h.T) / length[:, None] / length
    opt = minimize(lambda a: (float(.5 * a @ gram @ a - right @ a), gram @ a - right),
                   np.zeros(len(chosen)), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(chosen),
                   options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 900})
    coeff = (c * (np.maximum(opt.x, 0) / length)[:, None]).T @ h
    return torch.tensor(coeff, dtype=torch.float32, device=cache.device), str(opt.message)


def solve(cache, plan, z):
    source_change = cache.source.cpu().numpy()
    desired = cache.win.cpu().numpy()
    theta = torch.zeros((cache.basis.shape[1], cache.z.shape[1]), device=cache.device)
    chosen = np.flatnonzero(source_change)
    ground = cache.want_score.cpu().numpy()
    top, scores = cache.top.cpu().numpy(), cache.top_score.cpu().numpy()
    active = {(i, t): float(u - ground[i] + plan["source_margin"])
              for i in chosen for t, u in zip(top[i], scores[i], strict=True) if t != desired[i]}
    trajectory = []
    for step in range(plan["updates"] + 1):
        observed = screen(cache, theta)
        targets = np.where(source_change, plan["source_margin"],
                           np.clip(.5 * observed[:, 2], 0, plan["guard_margin"]))
        defect = targets - observed[:, 1]
        wrong = observed[:, 3] == 0
        missed_source = int((wrong & source_change).sum())
        missed_guard = int((wrong & ~source_change).sum())
        log = {"round": step, "active": len(active), "missed_source": missed_source,
               "missed_guard": missed_guard, "source_min_margin": float(observed[source_change, 1].min()),
               "weight_frobenius_continuous": float(theta.norm())}
        trajectory.append(log)
        print("FFN physical screen", log, flush=True)
        if step == plan["updates"] or not np.any(wrong):
            return theta, trajectory, observed
        violated = np.flatnonzero(wrong | (source_change & (defect > 0)))
        ranked = sorted(violated, key=lambda pos: (not source_change[pos], -defect[pos]))[:plan["add_per_round"]]
        pairs = [(i, int(observed[i, 0])) for i in ranked]
        i = torch.tensor([row[0] for row in pairs], device=cache.device)
        rival = torch.tensor([row[1] for row in pairs], device=cache.device)
        local = cache.z[i].float() @ theta.T
        actual = (local * cache.pair_beta(i, rival)).sum(1).cpu().numpy()
        for k, (j, token) in enumerate(pairs):
            base = float(targets[j] - observed[j, 2])
            corrected = float(actual[k] + max(float(defect[j]), .018) + .015625)
            active[(j, token)] = max(active.get((j, token), base), corrected, base)
        theta, status = constrained(cache, active, z)
        trajectory[-1]["dual"] = status
    raise AssertionError("Reached outside bounded fit loop")


def export(parent_spec, tensor, changed):
    parent = Path(parent_spec["path"])
    original = parent / "model.safetensors"
    destination = WORK / ROLE
    if not destination.exists():
        with TemporaryDirectory(dir=WORK, prefix="ffn-margin-stage-") as temp:
            stage = Path(temp)
            with safe_open(original, framework="pt", device="cpu") as weights:
                content = {key: weights.get_tensor(key) for key in weights.keys()}
                content[tensor] = changed
                save_file(content, stage / original.name, metadata=weights.metadata())
            del content
            for path in parent.iterdir():
                if path.is_file() and path.suffix not in (".safetensors", ".bin"):
                    shutil.copy2(path, stage / path.name)
            stage.rename(destination)
    saved = destination / original.name
    parameters, altered = 0, []
    with safe_open(original, framework="pt", device="cpu") as before, safe_open(saved, framework="pt", device="cpu") as after:
        if before.keys() != after.keys():
            raise ValueError("The tensor inventory changed during physical export")
        for key in before.keys():
            a, b = before.get_tensor(key), after.get_tensor(key)
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f"The native parameter format changed for {key}")
            if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                altered.append(key)
            if key == tensor and not torch.equal(changed.view(torch.uint8), b.view(torch.uint8)):
                raise ValueError("The serialized BF16 tensor is not the fitted tensor")
            parameters += b.numel()
    if altered != [tensor] or parameters != study.PARAMS:
        raise ValueError("More than one matrix changed or the physical parameter count moved")
    return {"path": str(destination), "parameters": parameters, "weights_sha256": sha(saved),
            "tokenizer_sha256": sha(destination / "tokenizer.json"), "config_sha256": sha(destination / "config.json"),
            "altered_tensors": altered}


@torch.inference_mode()
def fit(gpu):
    if PROOF.exists():
        return study.leases.pinned(PROOF)
    plan, settings = study.freeze(), freeze()
    raw = study.leases.pinned(source.OUT)
    parent = plan["models"]["fixed_masked"]
    refs = [LOCK, source.LOCK, source.OUT]
    with np.load(raw["archive"], allow_pickle=False) as data, study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        cache = CacheGeometry(data, parent, settings, device)
        z = torch.from_numpy(data["swiglu"]).view(torch.bfloat16).float().numpy()
        theta, steps, observed = solve(cache, settings, z)
        proposed = cache.planned_changes(theta)
        actual = proposed.float() - cache.native_weight
        summary = {"frob": float(actual.norm()), "relative_frob": float(actual.norm() / cache.native_weight.norm()),
                   "bf16_changed": int((proposed != cache.weight).sum()), "matrix": cache.ffn,
                   "shape": list(actual.shape), "continuous_basis_rank": cache.basis.shape[1]}
        report = {"gpu": gpu, "fit": steps, "flattened_norm_exact_states": cache.flat_head_rows,
                  "flattened_norm_exact_values": cache.flat_head_values, "rebase_states": len(z),
                  "flattened_down_AA_exact": cache.down_AA_exact, "spectrum": cache.spectrum,
                  "physical_delta": summary, "eligible_for_cold": steps[-1]["missed_source"] == 0}
        if report["eligible_for_cold"]:
            changed, original = proposed.cpu(), cache.weight.cpu()
            basis, coefficients = cache.basis.cpu().numpy(), theta.cpu().numpy()
            report["model"] = export(parent, cache.ffn, changed)
            movement = WORK / "coefficient.npz"
            np.savez(movement, basis=basis, coefficients=coefficients, observed=observed)
            refs.append(movement)
            if torch.equal(changed, original):
                raise ValueError("The physical delta vanished after serialization")
    report["pins"] = {str(path): sha(path) for path in refs}
    write_json(PROOF, report)
    print(report["physical_delta"], report["eligible_for_cold"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    fit(args.gpu)
