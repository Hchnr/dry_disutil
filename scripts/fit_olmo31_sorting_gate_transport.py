"""Carry native sorting decisions in existing SwiGLU gates at fixed model size."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn.functional import linear, silu

from scripts import fit_olmo31_sorting_activation_guard as prior
from scripts.ifeval_run import sha, verify, write_json

onset, old, study = prior.onset, prior.old, prior.study
down = old.previous
WORK = down.WORK / "gate_margin_transport"
REPORT = down.REPORT / "gate_margin_transport"
LOCK, OUT = REPORT / "protocol.json", REPORT / "candidate.json"
ROLE = "ffn_gate_transport"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    refs = (Path(__file__), Path(prior.__file__), onset.LOCK, onset.OUT, onset.capture.OUT,
            old.OUT, old.source.OUT, old.protocol.LOCK, down.LOCK, study.LOCK)
    plan = {"pins": {str(p): sha(p) for p in refs}, "support_rows": 256, "support_rank": 18,
            "guard_stabilizer": .1, "solver": onset.freeze()["settings"],
            "scope": "Same frozen FFN source and onset archives. Derive the gate and up projections "
                     "directly from the archived MLP input. Select gate channels by a source-to-protection "
                     "margin response ratio; verify a physical BF16 gate-only update with both native RMS norms "
                     "and the entire vocabulary. No new model forward for the fit."}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def silu_derivative(z):
    probability = z.sigmoid()
    return probability * (1 + z * (1 - probability))


def select_rows(source, protected, width, stabilizer):
    signal = source.square().mean(dim=0)
    interference = protected.square().mean(dim=0)
    floor = stabilizer * interference.mean()
    priority = signal / (interference + floor).clamp_min(torch.finfo(signal.dtype).tiny).sqrt()
    return priority.argsort(descending=True, stable=True)[:width].sort().values


class GateGeometry(down.CacheGeometry):
    def __init__(self, archive, base, plan, device, track_map):
        super().__init__(archive, base, plan["solver"], device)
        self.original_swiglu = self.z
        # The archived FFN input is the residual immediately after attention.
        self.z = self.skip
        self.gate_key = self.ffn.replace("down_proj", "gate_proj")
        up_key = self.ffn.replace("down_proj", "up_proj")
        checkpoint = Path(base["path"]) / "model.safetensors"
        with safe_open(checkpoint, framework="pt", device="cpu") as src:
            self.gate_weight = src.get_tensor(self.gate_key).to(device)
            up_weight = src.get_tensor(up_key).to(device)
        self.anchors = old.anchors(self, track_map, old.protocol.freeze()["protection"])
        indices = torch.arange(len(self.z), device=device).split(self.chunk)
        gate = torch.cat([linear(self.z[i], self.gate_weight) for i in indices])
        up = torch.cat([linear(self.z[i], up_weight) for i in indices])
        actual = silu(gate) * up
        self.gate_up_matches = int((actual == self.original_swiglu).sum())
        self.gate_up_rows = int((actual == self.original_swiglu).all(1).sum())
        jacobian = silu_derivative(gate.float()) * up.float()
        positives = self.source.nonzero()[:, 0]
        archived_winners = torch.from_numpy(archive["native"]).to(device)
        support = self.derivative_to_intermediate(positives, archived_winners[positives]) * jacobian[positives]
        p_rows = torch.tensor([i for i, _, _ in self.anchors], device=device)
        p_tokens = torch.tensor([token for _, token, _ in self.anchors], device=device)
        p_gap = torch.tensor([gap for _, _, gap in self.anchors], dtype=torch.float32, device=device)
        protection = self.derivative_to_intermediate(p_rows, p_tokens) * jacobian[p_rows]
        protection /= p_gap.clamp_min(.25)[:, None]
        self.channels = select_rows(support, protection, plan["support_rows"], plan["guard_stabilizer"])
        support_slice = support[:, self.channels]
        _, sigma, vectors = torch.linalg.svd(support_slice, full_matrices=False)
        self.basis = vectors[:plan["support_rank"]].T.contiguous()
        self.gate_spectrum = sigma.tolist()
        self.selected_source_energy_share = float(support_slice.square().sum() / support.square().sum())
        protect_selected = protection[:, self.channels]
        self.selected_guard_energy_share = float(protect_selected.square().sum() / protection.square().sum())
        self.gate_cut = self.gate_weight[self.channels]
        self.gate_flat = gate[:, self.channels]
        self.up_flat = up[:, self.channels]
        self.base_cut = actual[:, self.channels]
        self.jacobian_cut = jacobian[:, self.channels]
        self.ref_gate_cut = torch.cat([linear(self.z[i], self.gate_cut) for i in indices])

    def derivative_to_intermediate(self, i, rival):
        w = self.head[self.win[i]].float() - self.head[rival].float()
        outer = down.pullback(self.final[i].float(), w, self.outer_gain, self.eps)
        inner = down.pullback(self.down[i].float(), outer, self.inner_gain, self.eps)
        return inner @ self.native_weight

    def pair_beta(self, i, rival):
        full = self.derivative_to_intermediate(i, rival)[:, self.channels]
        return (full * self.jacobian_cut[i]) @ self.basis

    def planned_changes(self, coefficient):
        return (self.gate_cut.float() + self.basis @ coefficient).to(torch.bfloat16)

    def model_h(self, idx, weight):
        flat = linear(self.z[idx], weight)
        gate = (self.gate_flat[idx].float() + (flat.float() - self.ref_gate_cut[idx].float())).to(torch.bfloat16)
        gated = silu(gate) * self.up_flat[idx]
        original = self.original_swiglu[idx]
        swiglu = original.clone()
        swiglu[:, self.channels] = (original[:, self.channels].float() +
                                    (gated.float() - self.base_cut[idx].float())).to(torch.bfloat16)
        transformed = linear(swiglu, self.weight)
        pre_rms = (self.down[idx].float() + (transformed.float() - self.ref_down[idx].float())).to(torch.bfloat16)
        head = down.bf16_rms(self.skip[idx] + down.bf16_rms(pre_rms, self.inner_gain, self.eps),
                             self.outer_gain, self.eps)
        return (self.normed[idx].float() + (head.float() - self.ref_head[idx].float())).to(torch.bfloat16)


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    plan = freeze()
    original = study.leases.pinned(old.source.OUT)
    early = study.leases.pinned(onset.capture.OUT)
    base = study.freeze()["models"]["fixed_masked"]
    with np.load(original["archive"], allow_pickle=False) as main, np.load(early["archive"], allow_pickle=False) as extra:
        if set(main.files) != set(extra.files):
            raise ValueError("The archived FFN records do not share a common schema")
        archive = {name: np.concatenate((main[name], extra[name])) for name in main.files}
    refs = [LOCK]
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        track_map = {"tracks": original["tracks"] + early["tracks"]}
        cache = GateGeometry(archive, base, plan, device, track_map)
        guard = old.protocol.freeze()["protection"]
        strength = study.leases.pinned(old.OUT)["selected_strength"]
        metric = old.ReadoutMetric(cache, cache.anchors, strength, guard["score_temperature"])
        theta, trace = old.solve(cache, plan["solver"], metric)
        movement = cache.planned_changes(theta)
        delta = movement.double() - cache.gate_cut.double()
        original_gate = cache.gate_weight.clone()
        changed = original_gate.clone()
        changed[cache.channels] = movement
        record = {"gpu": gpu, "role": ROLE, "trace": trace, "archive_positions": len(cache.z),
                  "archived_swiglu_exact_values": cache.gate_up_matches,
                  "archived_swiglu_exact_rows": cache.gate_up_rows,
                  "swiglu_values": cache.original_swiglu.numel(),
                  "support_channels": cache.channels.tolist(), "singular_values": cache.gate_spectrum,
                  "source_energy_share_in_support": cache.selected_source_energy_share,
                  "guard_energy_share_in_support": cache.selected_guard_energy_share,
                  "relative_gate_F": float(delta.norm() / original_gate.double().norm()),
                  "edited_gate_values": int(delta.ne(0).sum()), "edited_gate_rows": int(delta.ne(0).any(1).sum()),
                  "eligible_for_cold": trace[-1]["guard_misses"] == trace[-1]["source_misses"] == 0}
        if record["eligible_for_cold"]:
            destination = (WORK / ROLE).resolve()
            record["model"] = prior.export(base, cache.gate_key, changed.cpu(), destination)
            data = WORK / "gate_coefficients.npz"
            np.savez(data, channels=cache.channels.cpu().numpy(), basis=cache.basis.cpu().numpy(),
                     theta=theta.cpu().numpy())
            refs.append(data)
    record["pins"] = {str(p): sha(p) for p in refs}
    write_json(OUT, record)
    print(ROLE, record["eligible_for_cold"], record["edited_gate_values"], record["relative_gate_F"], flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit"), default="fit", nargs="?")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.gpu)
