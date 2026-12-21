"""Fit a fixed low-rank up projection to signed Code-gate effects at code states."""

import argparse
from pathlib import Path

from drydistill.generation import prompt
from scripts import ifeval_layer_branch_graft as branch
from scripts import ifeval_layer_gate_guard as gate_guard
from scripts import ifeval_layer_gate_restore as restore
from scripts import ifeval_layer_natural_entry as natural
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_graft import sources
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "ifeval_layer_up_signed"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
RECEIPT = REPORTS / f"{STEM}_capture.json"
ENERGY = REPORTS / f"{STEM}_feasibility.json"
DECISION = REPORTS / f"{STEM}_decision.json"
ROOT = Path("results/ifeval_fusion/layer_up_signed")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_up_signed")
CAPTURE = ROOT / "synthetic_gate_inputs.pt"


def prior(settings):
    verify(gate_guard.PLAN, settings["guard_plan_sha256"])
    verify(gate_guard.ENERGY, settings["guard_result_sha256"])
    guard_settings = read_json(gate_guard.PLAN)
    plan, attention, old, _ = gate_guard.verify_lock(guard_settings)
    gate = guard_settings["gate_reference"]
    return {**plan, "candidates": [settings["candidate"]]}, attention, old, gate


def verify_lock(settings):
    plan, attention, old, gate = prior(settings)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(gate_guard.LOCK, lock["instruction_guard_lock_sha256"])
    verify("configs/generation.json", lock["generation_config_sha256"])
    return plan, attention, old, gate, lock


def freeze(settings):
    from tokenizers import Tokenizer

    plan, attention, old, gate = prior(settings)
    anchor = old["anchor_checkpoint"]
    for path in ("configs", "data"):
        branch.bind_path(ROOT / path, Path(path))
    for name in (anchor, attention, plan["whole_layer_reference"], gate):
        for path in ("results/generation", "ifeval", "artifacts/f"):
            branch.bind_path(ROOT / path / name, restore.ROOT / path / name)
        branch.bind_path(ARTIFACTS / name, restore.ARTIFACTS / name)
    if LOCK.exists():
        verify_lock(settings)
        return
    config = read_json(DIRECT_CONFIG)
    generation_path = Path("configs/generation.json")
    generation = read_json(generation_path)
    vocab_path = Path(config["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab_path, config["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab_path))
    samples = settings["samples"]
    overlap = audit_overlap(
        [{"format": row["prompt"], "plain": row["prompt"], "response": row["response"]} for row in samples],
        config,
    )
    instruction = [
        {"key": row["id"], "prompt": row["prompt"]}
        for row in samples
        if row["partition"].startswith("instruction")
    ]
    _, chat = branch.pinned_runner().prompts(instruction, config["tokenizer"], config["generation"])
    rendered = {row["key"]: ids for row, ids, _ in chat}
    tokenized = []
    for sample in samples:
        prefix = rendered.get(sample["id"])
        if prefix is None:
            text = sample["prompt"]
            if sample["partition"] == "math_fit":
                text, _ = prompt({"task": "gsm_diag", "question": text}, generation)
            prefix = tokenizer.encode(text, add_special_tokens=False).ids
        continuation = tokenizer.encode(sample["response"], add_special_tokens=False).ids[
            : settings["continuation_head_positions"]
        ]
        tokenized.append(
            {
                "id": sample["id"],
                "partition": sample["partition"],
                "ids": prefix + continuation,
                "capture_start": max(0, len(prefix) - settings["prompt_tail_positions"]),
            }
        )
    input_tokens = sum(len(row["ids"]) for row in tokenized)
    if input_tokens > settings["calibration_input_tokens_max"]:
        raise ValueError(f"signed fit synthetic inputs exceed the frozen ceiling: {input_tokens}")
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "instruction_guard_lock_sha256": sha(gate_guard.LOCK),
            "generation_config_sha256": sha(generation_path),
            "partitions": ["code_fit", "instruction_fit", "math_fit", "code_probe", "instruction_probe"],
            "calibration_input_tokens": input_tokens,
            "overlap": overlap,
            "tokenized": tokenized,
        },
    )
    print("frozen synthetic inputs", input_tokens, flush=True)


def capture(settings, device):
    plan, _, old, _, lock = verify_lock(settings)
    gate_guard.capture_inputs(
        plan["layers_zero_based"],
        natural.ARTIFACTS / old["anchor_checkpoint"],
        lock,
        (LOCK, ROOT, CAPTURE, RECEIPT),
        device,
    )


def fit_up(inputs, if_gates, target, weights, rank, ridge):
    """Fit per-neuron coefficients in one shared, fixed input basis."""
    import torch

    x = inputs.double()
    _, _, vh = torch.linalg.svd(torch.nn.functional.normalize(x, dim=1), full_matrices=False)
    basis = vh[:rank].T
    reduced = x @ basis
    eye = torch.eye(basis.shape[1], dtype=x.dtype, device=x.device)
    coefficients = []
    for gates, effects in zip(if_gates.T.split(128), target.T.split(128), strict=True):
        a = gates.double() * weights
        design = a.unsqueeze(2) * reduced
        gram = design.mT @ design
        regularizer = (gram.diagonal(dim1=-2, dim2=-1).mean(dim=1) * ridge).clamp_min(1e-12)
        rhs = design.mT @ (effects.double() * weights).unsqueeze(2)
        coefficients.append(torch.linalg.solve(gram + regularizer[:, None, None] * eye, rhs).squeeze(2))
    return (torch.cat(coefficients) @ basis.T).float()


def intermediate_values(inputs, gate, up):
    from torch.nn.functional import linear, silu

    return silu(linear(inputs, gate)), linear(inputs, up)


def replay(inputs, anchor_gate, donor_gate, up, candidate_up, down, scale, eps):
    import torch

    def residual(product):
        out = torch.nn.functional.linear(product, down).float()
        return (out * (out.square().mean(dim=1, keepdim=True) + eps).rsqrt() * scale).bfloat16().float()

    g, values = intermediate_values(inputs, anchor_gate, up)
    donor_g, candidate_values = intermediate_values(inputs, donor_gate, candidate_up)
    baseline = residual(g * values)
    donor = residual(donor_g * values) - baseline
    candidate = residual(g * candidate_values) - baseline
    return {
        "donor_squared_change": float(donor.square().sum(dtype=torch.float64)),
        "candidate_squared_change": float(candidate.square().sum(dtype=torch.float64)),
        "candidate_squared_error_to_donor": float((candidate - donor).square().sum(dtype=torch.float64)),
        "candidate_donor_dot": float((candidate * donor).sum(dtype=torch.float64)),
        "positions": inputs.shape[0],
    }


def evaluate(settings, device):
    import torch

    from drydistill.fusion_export import Weights

    plan, _, old, gate, lock = verify_lock(settings)
    receipt = read_json(RECEIPT)
    verify(LOCK, receipt["lock_sha256"])
    verify(CAPTURE, receipt["capture_sha256"])
    if receipt["calibration_input_tokens"] != lock["calibration_input_tokens"]:
        raise ValueError("capture token count differs from the sealed calibration inputs")
    records = torch.load(CAPTURE, map_location="cpu", weights_only=True)
    code, if_source = sources(plan)
    anchor = Weights(natural.ARTIFACTS / old["anchor_checkpoint"])
    gate_donor = Weights(restore.ARTIFACTS / gate)
    cap = read_json(restore.ENERGY)["actual_bf16_squared_displacement_from_natural_entry"]
    detail, replacements = {}, {}
    with torch.inference_mode():
        for layer in plan["layers_zero_based"]:
            base = f"model.layers.{layer}"
            up_key = base + ".mlp.up_proj.weight"
            natural_gate, natural_up, down = (
                anchor.tensor(base + f".mlp.{kind}_proj.weight", device) for kind in ("gate", "up", "down")
            )
            code_gate = gate_donor.tensor(base + ".mlp.gate_proj.weight", device)
            scale = anchor.tensor(base + ".post_feedforward_layernorm.weight", device).float()
            states = {
                tag: torch.cat(
                    [records[row["id"]][layer] for row in lock["tokenized"] if row["partition"] == tag]
                ).to(device)
                for tag in lock["partitions"]
            }
            positive = states["code_fit"]
            protect = torch.cat((states["instruction_fit"], states["math_fit"]))
            fit = torch.cat((positive, protect))
            natural_activation, values = intermediate_values(fit, natural_gate, natural_up)
            donor_activation, _ = intermediate_values(positive, code_gate, natural_up)
            target = torch.zeros_like(values, dtype=torch.float32)
            target[: len(positive)] = (donor_activation * values[: len(positive)]).float() - (
                natural_activation[: len(positive)] * values[: len(positive)]
            ).float()
            weights = torch.cat(
                (
                    torch.full((len(positive),), len(positive) ** -0.5, device=device),
                    torch.full(
                        (len(protect),), (settings["guard_weight"] / len(protect)) ** 0.5, device=device
                    ),
                )
            ).double()
            update = fit_up(
                fit, natural_activation, target, weights, settings["basis_rank"], settings["relative_ridge"]
            )
            candidate_up = (natural_up.float() + update).bfloat16()
            replacements[up_key] = candidate_up.cpu()
            actual = candidate_up.float() - natural_up.float()
            detail[up_key] = {
                "actual_bf16_squared_displacement": float(actual.square().sum(dtype=torch.float64)),
                "changed_bf16_coordinates": int(actual.ne(0).sum()),
                "replay": {
                    part: replay(
                        inputs,
                        natural_gate,
                        code_gate,
                        natural_up,
                        candidate_up,
                        down,
                        scale,
                        code.cfg["rms_norm_eps"],
                    )
                    for part, inputs in states.items()
                },
            }
    energy = sum(row["actual_bf16_squared_displacement"] for row in detail.values())
    outcomes = {part: gate_guard.ratios(detail, part) for part in lock["partitions"]}
    meets = {
        "physical_bf16_energy": 0 < energy <= cap,
        "heldout_code_effect": outcomes["code_probe"]["relative_candidate_error_to_donor_rms"]
        <= settings["maximum_code_error_relative_to_gate_donor_effect"],
        "heldout_instruction_protection": outcomes["instruction_probe"]["relative_candidate_change_rms"]
        <= settings["maximum_instruction_displacement_relative_to_gate_donor_effect"],
    }
    report = {
        "lock_sha256": sha(LOCK),
        "calibration_input_tokens": receipt["calibration_input_tokens"],
        "actual_bf16_squared_displacement": energy,
        "max_bf16_energy_from_full_gate_donor": cap,
        "function_space_replay": outcomes,
        "prefilter_components": meets,
        "feasible_for_diagnostic": all(meets.values()),
        "tensors": detail,
    }
    if ENERGY.exists() and read_json(ENERGY) != report:
        raise ValueError("previously sealed signed up feasibility changed")
    write_json(ENERGY, report)
    print("feasibility", meets, outcomes, flush=True)
    if all(meets.values()):
        branch.write_checkpoint(
            settings["candidate"],
            code,
            if_source,
            replacements,
            report,
            experiment=(PLAN, ARTIFACTS, ENERGY),
            calibration_input_tokens=receipt["calibration_input_tokens"],
            checkpoint_base=anchor,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture", "export", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument(
        "--cohort", choices=("diagnostic", "formal-generation", "holdout-ifeval"), default="diagnostic"
    )
    args = parser.parse_args()
    settings = read_json(PLAN)
    if args.action == "freeze":
        freeze(settings)
    elif args.action == "capture":
        capture(settings, args.device)
    elif args.action == "export":
        evaluate(settings, args.device)
    else:
        plan, attention, _, _, _ = verify_lock(settings)
        evidence = read_json(ENERGY)
        verify(LOCK, evidence["lock_sha256"])
        if not evidence["feasible_for_diagnostic"]:
            raise ValueError("the predeclared held-out synthetic feasibility gate did not pass")
        if args.action == "run":
            branch.run_verified(
                plan,
                settings["candidate"],
                args.device,
                args.cohort,
                experiment=(PLAN, ENERGY, ARTIFACTS, ROOT, DECISION),
            )
        else:
            from scripts.report_ifeval_layer_intermediate import report

            report(
                plan,
                settings["candidate"],
                attention,
                (STEM, LOCK, ENERGY, DECISION, ROOT, ARTIFACTS),
                comparison=plan["diagnostic_control"],
                calibration_budget=settings["calibration_input_tokens_max"],
            )


if __name__ == "__main__":
    main()
