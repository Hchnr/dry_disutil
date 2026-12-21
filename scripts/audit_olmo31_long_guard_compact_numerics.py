"""Separate saved Q/K width, BF16 launch shape, and denominator in old native histories."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.query_compact import CompactProjection
from scripts import olmo31_long_guard_compact_overlay as release
from scripts import olmo31_long_math_guard as old
from scripts.ifeval_run import sha, verify, write_json


READ, GROUPS = old.READ, old.GROUPS
REPORT = release.REPORT / "native_old_development_numerics"
WORK = release.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROLES = ("dense", "native", "padded_all", "padded_late", "denominator_oracle", "shape_and_denominator_oracle")
LATE = (27, 30)
MARGIN = .03125
BANDS = {"first": (0, 1), "early": (1, 32), "middle": (32, 256), "late": (256, 768), "tail": (768, 2048)}


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for f, h in p["pins"].items():
            verify(Path(f), h)
        return p
    source = READ(old.LOCK)
    verify(old.ROWS, source["rows_sha256"])
    base = READ(release.overlay.public.qk.LOCK)
    joined = READ(release.LOCK)
    compact_file = release.REPORT / "physical_audit.json"
    compact = READ(compact_file)
    verify(release.LOCK, compact["protocol_sha256"])
    direct = release.REPORT / "complete_head_identity.json"
    exactly = READ(direct)
    if exactly["model_sha256"] != compact["model_sha256"] or not exactly["same_bytes"]:
        raise ValueError("Expected the verified exact long-guard readout in both models")
    receipts = {g: old.REPORT / f"{g}_capture.json" for g in GROUPS}
    raw = {g: READ(f) for g, f in receipts.items()}
    shared = sorted(set.intersection(*({r["id"] for r in data["spans"]} for data in raw.values())),
                    key=lambda k: hashlib.sha256(("math-guard-same-budget-native-v1/" + k).encode()).digest())
    if len(shared) != 8 or base["batch"] != 8:
        raise ValueError("Expected eight captured dual-format histories on the original physical batch")
    files = [Path(__file__), old.LOCK, old.ROWS, release.LOCK, release.overlay.public.qk.LOCK, compact_file, direct,
             Path("src/drydistill/query_compact.py"), Path("src/drydistill/olmo_fixed_shape_decode.py"), *receipts.values()]
    for r in raw.values():
        verify(old.LOCK, r["protocol_sha256"])
        verify(r["raw"], r["raw_sha256"])
        verify(r["bundle"], r["bundle_sha256"])
        files.extend((Path(r["raw"]), Path(r["bundle"])))
    paths = {}
    cases = READ(old.ROWS)
    for g in GROUPS:
        src = {r["id"]: r["input_ids"] for r in cases[g]}
        completed = {r["id"]: r["tokens"] for r in READ(raw[g]["raw"]) if r["id"] in shared}
        at = 0
        by_id = {}
        with safe_open(raw[g]["bundle"], framework="pt", device="cpu") as bundle:
            trace = bundle.get_tensor("related")
            for span in raw[g]["spans"]:
                stop = at + span["states"]
                key = span["id"]
                if key in completed:
                    winner = trace[at:stop, -4].to(torch.int64).tolist()
                    if winner[:-1] != completed[key] or winner[-1] not in base["stops"]:
                        raise ValueError("The old exact teacher-forced sequence differs from its native archived capture")
                    by_id[key] = {"id": key, "prompt": src[key], "history": winner}
                at = stop
        paths[g] = [by_id[k] for k in shared]
    p = {"pins": {str(f): sha(f) for f in files}, "fixed_rescue_layers_zero_based": list(LATE),
         "old_id_split": {"development_A": shared[:4], "development_B": shared[4:]}, "paths": paths,
         "native_shapes": source["shape"], "dense": joined["dense_static"], "compact": compact,
         "frozen_roles": list(ROLES), "margin_threshold_logit": MARGIN, "bands": BANDS, "seed": 6023871,
         "delta_definition": "A recovered state has native thin argmax different from the full dense long_guard "
                             "argmax and the diagnostic arm argmax matching it. Introduced is the reverse. "
                             "Always replay the identical original successful old history regardless of actual argmax. "
                             "No new math, program, author or generalization labels are read.",
         "practical_threshold": "Padded GEMM is only an upgrade candidate if there are no introduced mismatches "
                                "at early positions 0–31, both disjoint old ID halves have positive net recovery "
                                "after position 255, and the combined question-cluster bootstrap lower 95% endpoint "
                                "is at least zero. The dense-row oracles are measurement controls only. No structure "
                                "or runtime deployment is changed in this diagnostic."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


class PaddedWeight(torch.nn.Module):
    def __init__(self, thin):
        super().__init__()
        w = thin.weight.new_zeros((thin.out_features, thin.weight.shape[1]))
        w.index_copy_(0, thin.keep, thin.weight)
        self.register_buffer("weight", w)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight)


class DenominatorOnly(torch.nn.Module):
    def __init__(self, thin, dense, norm):
        super().__init__()
        self.thin, self.dense, self.norm = thin, dense, norm

    def forward(self, x):
        a = self.thin(x)
        full_variance = self.dense(x).float().pow(2).mean(-1, keepdim=True)
        full_scale = torch.rsqrt(full_variance + self.norm.variance_epsilon)
        return (self.norm.weight * (a.float() * full_scale)).to(a.dtype)


def intercept(compact, dense, arm):
    scopes = ExitStack()
    for i, (student, teacher) in enumerate(zip(compact.model.layers, dense.model.layers, strict=True)):
        for s in ("q", "k"):
            if arm == "native" or (arm == "padded_late" and i not in LATE):
                continue
            p, n = f"{s}_proj", f"{s}_norm"
            thin, true = getattr(student.self_attn, p), getattr(teacher.self_attn, p)
            if not isinstance(thin, CompactProjection):
                continue
            if thin.rank != 0 or not torch.equal(thin.weight, true.weight[thin.keep]):
                raise ValueError("The frozen readout experiment requires the original uncompensated narrow rows")
            if arm.startswith("padded"):
                x = PaddedWeight(thin)
            elif arm == "denominator_oracle":
                x = DenominatorOnly(thin, true, getattr(student.self_attn, n))
                scopes.enter_context(patch.object(student.self_attn, n, torch.nn.Identity()))
            elif arm == "shape_and_denominator_oracle":
                x = true
            else:
                raise ValueError("Unknown native diagnostic arm")
            scopes.enter_context(patch.object(student.self_attn, p, x))
    return scopes


def models(plan, device):
    teacher_root = Path(plan["dense"]["path"])
    for filename, digest in plan["dense"]["shards"].items():
        verify(teacher_root / filename, digest)
    p = plan["compact"]
    child_root = Path(p["checkpoint"])
    verify(child_root / "model.safetensors", p["model_sha256"])
    teacher = release.overlay.compact.prior.compression_nll.load_checkpoint(teacher_root, device)
    compact = release.overlay.load_variable(child_root, device)
    actual = [sum(x.numel() for x in model.parameters()) for model in (teacher, compact)]
    if actual != [plan["dense"]["parameters"], p["physical_parameters"]]:
        raise ValueError("Unregistered physical checkpoint dimensions")
    if not torch.equal(teacher.lm_head.weight.view(torch.int16), compact.lm_head.weight.view(torch.int16)):
        raise ValueError("Readout head differs in the controlled native comparison")
    return teacher, compact


def replay(net, group, plan, ref_ids=None):
    data = plan["paths"][group]
    shape = plan["native_shapes"][group]
    histories = [r["history"] for r in data]
    prompts = [r["prompt"] for r in data]
    lengths = [len(r) for r in prompts]
    total = max(map(len, histories))
    device = net.device
    idx = torch.arange(total, device=device)[:, None]
    valid = idx < torch.tensor([len(h) for h in histories], device=device)[None]
    force = torch.tensor([h + [0] * (total - len(h)) for h in histories], device=device).T.contiguous()
    with decoder_layer_rope():
        dec = FixedShapeDecoder(net, batch=8, context=shape["context"], max_prompt=shape["prompt_width"])
    scores = dec.prefill(prompts, list(range(8)))
    saved = []
    for i in range(total):
        var = scores.float()
        pair, ids = var.topk(2, dim=-1)
        # CUDA topk tie order is unspecified, while the decoder explicitly takes the first ID.
        best = var.argmax(-1)
        exact = var.gather(1, best[:, None]).flatten()
        runner = torch.where(ids[:, 0] == best, pair[:, 1], pair[:, 0])
        target = best if ref_ids is None else ref_ids[i]
        selected = var.gather(1, target[:, None]).flatten()
        contender = torch.where(best == target, runner, exact)
        force_score = var.gather(1, force[i, :, None]).flatten()
        saved.append(torch.stack((best.float(), exact - runner, selected - contender, force_score), dim=1))
        if i + 1 < total:
            dec.step([h[i] if i + 1 < len(h) else 0 for h in histories],
                     [l + i if i + 1 < len(h) else 0 for l, h in zip(lengths, histories, strict=True)])
            scores = dec.decode_logits
    grid = torch.stack(saved).cpu().numpy()
    return grid, valid.cpu().numpy()


@torch.inference_mode()
def run(plan, group, device):
    teacher, compact = models(plan, device)
    output = {}
    indices = None
    buffers = {}
    for arm in ROLES:
        target = teacher if arm == "dense" else compact
        scope = ExitStack() if arm == "dense" else intercept(compact, teacher, arm)
        with scope:
            before = sum(p.numel() * p.element_size() for p in target.parameters())
            padding = sum(m.weight.numel() * m.weight.element_size() for m in target.modules() if isinstance(m, PaddedWeight))
            grid, flags = replay(target, group, plan, indices)
        if arm == "dense":
            indices = torch.from_numpy(grid[..., 0]).to(device, dtype=torch.int64)
        output[arm] = grid.tolist()
        buffers[arm] = {"model_live_parameter_bytes": before, "test_padded_weight_buffer_bytes": padding}
        print("native same-history", group, arm, int(flags.sum()), "padded buffer bytes", padding, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    path = WORK / f"{group}.json"
    old.SAVE(path, {"role_scores": output, "valid": flags.tolist(), "buffers": buffers})
    write_json(REPORT / f"{group}.json", {"protocol_sha256": sha(LOCK), "raw": str(path), "raw_sha256": sha(path),
               "physical_reference_sha256": plan["compact"]["model_sha256"]})


def report(plan):
    totals, by_doc, receipts = {}, {}, {}
    for group in GROUPS:
        receipt = REPORT / f"{group}.json"
        proof = READ(receipt)
        verify(LOCK, proof["protocol_sha256"])
        verify(proof["raw"], proof["raw_sha256"])
        receipts[str(receipt)] = sha(receipt)
        raw = READ(proof["raw"])
        valid = np.array(raw["valid"], dtype=bool)
        ids = [r["id"] for r in plan["paths"][group]]
        expected = np.array(raw["role_scores"]["dense"])
        baseline = np.array(raw["role_scores"]["native"])
        native_diff = baseline[..., 0] != expected[..., 0]
        for arm in ROLES[1:]:
            value = np.array(raw["role_scores"][arm])
            model_diff = value[..., 0] != expected[..., 0]
            record = {}
            for split, names in plan["old_id_split"].items():
                per = {}
                keep = np.isin(ids, names)[None]
                for band, (start, stop) in BANDS.items():
                    positions = ((np.arange(len(valid)) >= start) & (np.arange(len(valid)) < stop))[:, None]
                    used = valid & keep & positions
                    small = used & (expected[..., 1] <= plan["margin_threshold_logit"])
                    restored = used & native_diff & ~model_diff
                    introduced = used & ~native_diff & model_diff
                    per[band] = {"positions": int(used.sum()), "dense_near_ties": int(small.sum()),
                                 "native_misses": int((used & native_diff).sum()), "arm_misses": int((used & model_diff).sum()),
                                 "restored": int(restored.sum()), "introduced": int(introduced.sum()),
                                 "near_tie_native_misses": int((small & native_diff).sum())}
                record[split] = per
            totals.setdefault(arm, {})[group] = record | {"memory": raw["buffers"][arm]}
            tail = valid & (np.arange(len(valid)) >= 256)[:, None]
            for col, name in enumerate(ids):
                chosen = tail[:, col]
                delta = int((chosen & native_diff[:, col]).sum()) - int((chosen & model_diff[:, col]).sum())
                by_doc.setdefault(arm, {}).setdefault(name, []).append(delta)
    decisions = {}
    combine = np.random.default_rng(plan["seed"])
    for arm in ("padded_all", "padded_late"):
        a = np.array([sum(v) for v in by_doc[arm].values()])
        b = combine.integers(len(a), size=(30000, len(a)))
        band = np.quantile(a[b].sum(1), [.025, .975]).tolist()
        nets = {s: sum(r[s][bk]["restored"] - r[s][bk]["introduced"] for r in totals[arm].values() for bk in ("late", "tail"))
                for s in plan["old_id_split"]}
        early = sum(r[s][bk]["introduced"] for r in totals[arm].values() for s in plan["old_id_split"] for bk in ("first", "early"))
        decisions[arm] = {"late_net_by_old_question": by_doc[arm], "late_net_by_split": nets,
                          "early_new_mismatches": early, "late_net_bootstrap_by_question_95": band,
                          "meets_old_development_upgrade_prerequisites": not early and all(x > 0 for x in nets.values()) and band[0] >= 0}
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "input_receipts": receipts,
               "results": totals, "decision": decisions})
    print("preregistered old development decision", decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", *GROUPS, "report"))
    parser.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = parser.parse_args()
    p = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), flush=True)
    elif args.stage == "report":
        report(p)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", args.device)
        torch.cuda.set_device(device)
        lock_path = old.parent.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.device}.lease"
        with lock_path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(p, args.stage, device)
