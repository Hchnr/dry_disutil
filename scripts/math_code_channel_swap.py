"""Select and copy small Math SwiGLU channel bundles for executable code."""

import argparse
import gc
import json
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import check, early_stop, load_rows, prompt, score
from drydistill.generation import run as generate
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision as sources
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_phase_the_let as phase
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_code_channel_swap.json")
LOCK = REPORTS / "math_code_channel_swap_lock.json"
LOCAL = REPORTS / "math_code_channel_swap_probes.json"
SCORES = REPORTS / "math_code_channel_swap_scores.json"
ROOT = Path("results/ifeval_fusion/math_code_channel_swap")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_code_channel_swap")


def anchor_path(cfg):
    return Path("/tmp/dry_disutil_20261218") / phase.STEM / cfg["anchor"]


def tensor_keys(cfg):
    prefix = f"model.layers.{cfg['layer_zero_based']}.mlp."
    return [prefix + leaf + ".weight" for leaf in ("gate_proj", "up_proj", "down_proj")]


def freeze(cfg):
    anchor = anchor_path(cfg)
    verify(anchor / "fusion.json", cfg["anchor_manifest_sha256"])
    verify(REPORTS / f"{phase.STEM}_scores.json", cfg["anchor_diagnostic_sha256"])
    verify(sources.MODELS / cfg["donor"] / "source.json", cfg["donor_manifest_sha256"])
    protocol = diagnostic.freeze(read_json(diagnostic.PLAN))
    gen = protocol["archived_code_settings"]["config"]
    tokenizer = Tokenizer.from_file(gen["tokenizer"])
    fingerprint = {
        "script_sha256": sha(Path(__file__)),
        "plan_sha256": sha(PLAN),
        "frozen_diagnostic_sha256": sha(diagnostic.LOCK),
        "source_manifest_sha256": cfg["donor_manifest_sha256"],
        "anchor_manifest_sha256": cfg["anchor_manifest_sha256"],
        "swapped_tensors": tensor_keys(cfg),
    }
    if LOCK.exists():
        existing = read_json(LOCK)
        if any(existing[k] != v for k, v in fingerprint.items()):
            raise ValueError("code channel experiment changed after freeze")
        return existing

    def text_rows(names):
        return [
            {"question": f"{x['question']} {x.get('reference', x.get('work', ''))}"}
            for name in names
            for x in cfg[name]
        ]

    groups = ("fit_code", "math_protect", "held_code", "held_math")
    c, h = text_rows(groups[:2]), text_rows(groups[2:])
    existing = load_rows("gsm_diag") + load_rows("mbpp_diag")
    overlap = {
        "fit_protect_vs_probe": diagnostic.overlap_audit(c, h),
        "all_vs_original_development": diagnostic.overlap_audit(c + h, existing),
    }
    streams = {}
    for group in groups:
        records = []
        for row in cfg[group]:
            task = "mbpp_diag" if group.endswith("code") else "gsm_diag"
            spec = {**row, "task": task}
            prefix, limit = prompt(spec, gen)
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False).ids
            if task == "mbpp_diag":
                if check(row["reference"], row["tests"]) != "pass":
                    raise ValueError(f"reference tests failed: {row['id']}")
                body = tokenizer.encode(row["reference"], add_special_tokens=False).ids
            else:
                body = tokenizer.encode(row.get("work", ""), add_special_tokens=False).ids
            records.append({"row": spec, "input_ids": prefix_ids, "reference_ids": body, "limit": limit})
        streams[group] = records
    tokens = sum(len(r["input_ids"]) + len(r["reference_ids"]) for name in groups[:2] for r in streams[name])
    if tokens > cfg["construction_forward_token_limit"]:
        raise ValueError("exceeded the predeclared construction budget")
    value = {
        **fingerprint,
        "overlap": overlap,
        "inputs": streams,
        "fit_and_protect_forward_tokens": tokens,
        "generation_batch": gen["batch_size"],
        "cache_length": gen["cache_length"],
        "stop_ids": gen["stops"],
    }
    write_json(LOCK, value)
    return value


def capture(model, layer, item, gradient):
    state = {}

    def see_input(_module, args):
        state["x"] = args[0][0].detach()

    def see_down(_module, args, output):
        state["keys"] = args[0][0].detach()
        if gradient:
            state["raw"] = output.detach().requires_grad_(True)
            return state["raw"]
        return None

    handles = [
        layer.mlp.register_forward_pre_hook(see_input),
        layer.mlp.down_proj.register_forward_hook(see_down),
    ]
    try:
        prefix, tail = item["input_ids"], item["reference_ids"]
        full = torch.tensor([prefix + tail], device=model.device)
        start = len(prefix) - 1
        with torch.set_grad_enabled(gradient):
            output = model(full, use_cache=False, logits_to_keep=len(tail) + 1).logits[0, :-1].float()
            total = -F.cross_entropy(output, full[0, -len(tail) :], reduction="sum")
            if gradient:
                raw = torch.autograd.grad(total, state["raw"])[0]
                state["gradient"] = raw[0, start:-1].detach()
        return {
            **{k: state[k][start:-1] for k in ("x", "keys")},
            "gradient": state.get("gradient"),
            "nll": -float(total.detach()) / len(tail),
        }
    finally:
        for handle in handles:
            handle.remove()


def functional_energy(feature_delta, math_feature, code_column, column_delta):
    # Sum exact rank-one channel effect energies without materializing tokens × channels × width.
    a = feature_delta.square().mean(dim=0) * code_column.square().sum(dim=0)
    b = math_feature.square().mean(dim=0) * column_delta.square().sum(dim=0)
    cross = (math_feature * feature_delta).mean(dim=0) * (column_delta * code_column).sum(dim=0)
    return (a + b + 2 * cross).clamp_min(0)


def choose_channels(cfg, code, protect, anchor, donor):
    def features(batch):
        x = torch.cat([r["x"] for r in batch])
        old = torch.cat([r["keys"] for r in batch]).float()
        updated = (F.silu(F.linear(x, donor[0])) * F.linear(x, donor[1])).float()
        return updated - old, updated

    c, cm = features(code)
    p, pm = features(protect)
    old_down = anchor[2].float()
    down_delta = donor[2].float() - old_down
    grad = torch.cat([r["gradient"] for r in code]).float()
    effect = ((grad @ old_down) * c + (grad @ down_delta) * cm).mean(dim=0)
    code_energy = functional_energy(c, cm, old_down, down_delta)
    protected_energy = functional_energy(p, pm, old_down, down_delta)
    eligible = (
        (effect > 0)
        & (code_energy > 0)
        & (protected_energy <= cfg["maximum_math_to_code_energy_ratio"] * code_energy)
    )
    ranked = sorted(eligible.nonzero().flatten().tolist(), key=lambda i: (-float(effect[i]), i))
    index = ranked[: cfg["maximum_channels"]]
    measure = {
        "eligible": len(ranked),
        "selected": index,
        "code_positions": len(c),
        "protected_math_positions": len(p),
        "selected_first_order_logprob_gain": float(effect[index].sum()),
        "selected_code_effect_energy": float(code_energy[index].sum()),
        "selected_math_effect_energy": float(protected_energy[index].sum()),
    }
    return index, measure


@torch.inference_mode()
def local_generation(cfg, lock, model):
    tokenizer = Tokenizer.from_file(read_json(sources.baseline.GENERATION)["tokenizer"])
    inputs = sorted(
        (
            (r["row"], r["input_ids"], r["limit"])
            for label in ("held_code", "held_math")
            for r in lock["inputs"][label]
        ),
        key=lambda x: len(x[1]),
    )
    with decoder_layer_rope():
        decoder = Decoder(model, batch=6, context=lock["cache_length"])
        preflight = decoder.verify(inputs[0][1][:40])
        result = [
            {"id": r["id"], "task": r["task"], "text": text, "tokens": count, "finish": end, **score(r, text)}
            for r, text, count, end in decoder.generate(inputs, lock["stop_ids"], tokenizer, early_stop)
        ]
    return {"preflight": preflight, "rows": result}


def physical_export(cfg, replacements, selected):
    source = Weights(anchor_path(cfg))
    metadata = read_json(source.path / "fusion.json")
    folder = ARTIFACTS / cfg["candidate"]
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "method": cfg["candidate"],
        "lock_sha256": sha(LOCK),
        "anchor_sha256": cfg["anchor_manifest_sha256"],
        "donor_sha256": cfg["donor_manifest_sha256"],
        "local_evidence_sha256": sha(LOCAL),
        "channels": selected,
        "changed_tensor_keys": sorted(replacements),
        "shards": {},
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    fixed = 0
    for shard, digest in metadata["shards"].items():
        source_file = source.path / shard
        with safe_open(source_file, framework="pt", device="cpu") as old:
            keys = old.keys()
            if replacements.keys() & set(keys):
                tensors = {k: replacements[k] if k in replacements else old.get_tensor(k) for k in keys}
                _serialize(folder, shard, tensors, record)
                with safe_open(folder / shard, framework="pt", device="cpu") as saved:
                    for key in keys:
                        if not torch.equal(
                            saved.get_tensor(key).view(torch.int16), tensors[key].view(torch.int16)
                        ):
                            raise ValueError(f"wrong BF16 bits at {key}")
                        fixed += key not in replacements
            else:
                link = folder / shard
                if not link.exists():
                    link.symlink_to(source_file.resolve())
                if link.resolve() != source_file.resolve():
                    raise ValueError(f"unexpected fixed shard {shard}")
                record["shards"][shard] = digest
                for k in keys:
                    value = old.get_tensor(k)
                    record["index"]["weight_map"][k] = shard
                    record["index"]["metadata"]["total_size"] += value.numel() * value.element_size()
                    record["index"]["metadata"]["total_parameters"] += value.numel()
                    fixed += 1
    if fixed != 352 or record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("unexpected physical code channel inventory")
    record["unchanged_bitwise_tensors"] = fixed
    receipts = ROOT / "manifests"
    receipts.mkdir(parents=True, exist_ok=True)
    finalize(cfg["candidate"], source, folder, {"results": str(receipts)}, record)
    print("sealed", sha(folder / "fusion.json"), flush=True)


def construct(cfg, device):
    lock = freeze(cfg)
    folder = anchor_path(cfg)
    for shard, digest in read_json(folder / "fusion.json")["shards"].items():
        verify(folder / shard, digest)
    model = load_model(folder, device).requires_grad_(False)
    layer = model.model.layers[cfg["layer_zero_based"]]
    keys = lock["swapped_tensors"]
    anchor = [dict(model.named_parameters())[k] for k in keys]
    weights = Weights(sources.MODELS / cfg["donor"])
    donors = [weights.tensor(k, device) for k in keys]
    with olmo_layer_rope(model):
        code = [capture(model, layer, x, True) for x in lock["inputs"]["fit_code"]]
        negative = [capture(model, layer, x, False) for x in lock["inputs"]["math_protect"]]
        nll_before = [capture(model, layer, x, False)["nll"] for x in lock["inputs"]["held_code"]]
    with torch.no_grad():
        selected, geometry = choose_channels(cfg, code, negative, anchor, donors)
    if not selected:
        write_json(LOCAL, {"lock_sha256": sha(LOCK), "geometry": geometry, "candidate_constructed": False})
        raise ValueError("No channel met the frozen code-benefit and math-protection criteria")
    print("selected Code continuations", geometry, flush=True)
    pre = local_generation(cfg, lock, model)
    replacements = {}
    with torch.no_grad():
        for j, (name, original, donor) in enumerate(zip(keys, anchor, donors, strict=True)):
            original_row = original[:, selected] if j == 2 else original[selected, :]
            donor_row = donor[:, selected] if j == 2 else donor[selected, :]
            flips = int((original_row.view(torch.int16) != donor_row.view(torch.int16)).sum())
            if j == 2:
                original[:, selected] = donor_row
            else:
                original[selected, :] = donor_row
            replacements[name] = original.detach().cpu().contiguous()
            geometry.setdefault("changed_bf16_coordinates", {})[name] = flips
    with olmo_layer_rope(model):
        nll_after = [capture(model, layer, x, False)["nll"] for x in lock["inputs"]["held_code"]]
    post = local_generation(cfg, lock, model)
    write_json(
        LOCAL,
        {
            "lock_sha256": sha(LOCK),
            "geometry": geometry,
            "fit_reference_mean_nll": float(np.mean([r["nll"] for r in code])),
            "held_code_nll_before": nll_before,
            "held_code_nll_after": nll_after,
            "physical_anchor_local_outputs": pre,
            "candidate_local_outputs": post,
        },
    )
    del model, layer, weights, anchor, donors, code, negative
    gc.collect()
    torch.cuda.empty_cache()
    physical_export(cfg, replacements, selected)


def run(cfg, device):
    lock = freeze(cfg)
    name = cfg["candidate"]
    path = ARTIFACTS / name
    manifest = read_json(path / "fusion.json")
    verify(LOCK, manifest["lock_sha256"])
    verify(LOCAL, manifest["local_evidence_sha256"])
    for filename, digest in manifest["shards"].items():
        verify(path / filename, digest)
    for link, target in (
        (ROOT / "data", Path("data")),
        (ROOT / "configs", Path("configs")),
        (ROOT / "artifacts/f" / name, path),
    ):
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(target.resolve(), target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError(f"unexpected link: {link}")
    work = ROOT / "results/generation" / name
    if (work / "diag.jsonl").exists() and not (work / "diag.done.json").exists():
        raise ValueError("archive the incomplete original run before restarting")
    with decoder_layer_rope(), chdir(ROOT):
        generate(name, "diag", device, lock["generation_batch"])


def report(cfg):
    freeze(cfg)
    task_lock = read_json(diagnostic.LOCK)
    name = cfg["candidate"]
    folder = ROOT / "results/generation" / name
    manifest = ARTIFACTS / name / "fusion.json"
    done = read_json(folder / "diag.done.json")
    if (done["resumed"], done["count"], done["parameters"]) != (0, 64, 7_298_011_136):
        raise ValueError("partial or mismatched candidate evaluation")
    path = folder / "diag.jsonl"
    verify(path, done["sha256"])
    if read_json(folder / "diag.config.json") != dict(
        task_lock["archived_code_settings"], name=name, model_hash=sha(manifest)
    ):
        raise ValueError("changed decoder settings")
    outputs = {
        r["id"]: {k: v for k, v in r.items() if k != "text"}
        for line in path.read_text().splitlines()
        if (r := json.loads(line))
    }
    reference = read_json(REPORTS / f"{phase.STEM}_scores.json")["tasks"]
    base = read_json(diagnostic.PLAN)
    tasks = {}
    for task, ids in task_lock["diagnostic_ids"].items():
        rows = {key: reference[task]["rows"][key] | {name: outputs[key]} for key in ids}
        rng = np.random.default_rng(base["bootstrap_seed"])
        samples = rng.integers(0, len(rows), size=(base["bootstrap_reps"], len(rows)))
        metrics = {}
        for label in base["math_metrics"] if task == "gsm_diag" else ("executed",):
            values = {
                alias: [sources.passed(row[alias], label) for row in rows.values()]
                for alias in ("olmo-code", "olmo-math31", cfg["anchor"], name)
            }
            metrics[label] = {
                "correct": {alias: sum(values[alias]) for alias in values},
                "candidate_vs_anchor": diagnostic.paired(values[name], values[cfg["anchor"]], samples),
                "candidate_vs_code": diagnostic.paired(values[name], values["olmo-code"], samples),
                "wins_vs_anchor": [
                    key
                    for key, a, b in zip(ids, values[name], values[cfg["anchor"]], strict=True)
                    if a and not b
                ],
                "losses_vs_anchor": [
                    key
                    for key, a, b in zip(ids, values[name], values[cfg["anchor"]], strict=True)
                    if b and not a
                ],
            }
        tasks[task] = {"metrics": metrics, "rows": rows}
    passes = (
        tasks["gsm_diag"]["metrics"]["numeric_fallback"]["correct"][name] >= cfg["math_gate"]
        and tasks["mbpp_diag"]["metrics"]["executed"]["correct"][name] >= cfg["code_gate"]
    )
    write_json(
        SCORES,
        {
            "lock_sha256": sha(LOCK),
            "candidate_manifest_sha256": sha(manifest),
            "raw_output_sha256": done["sha256"],
            "development_gate": passes,
            "tasks": tasks,
        },
    )
    print({task: value["metrics"] for task, value in tasks.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "run", "report"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    config = read_json(PLAN)
    if args.action == "freeze":
        freeze(config)
        print("frozen", sha(LOCK), flush=True)
    elif args.action == "construct":
        construct(config, args.device)
    elif args.action == "run":
        run(config, args.device)
    else:
        report(config)


if __name__ == "__main__":
    main()
