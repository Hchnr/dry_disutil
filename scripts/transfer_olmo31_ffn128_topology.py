"""Transfer the frozen FFN128 topology to the stronger Code 3.1 lineage."""

import argparse
import gc
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from compression_nll import load_checkpoint
from olmo2_ffn_diagonal_propagation import measure_masks
from query_layered_frontier import write_student
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from scripts import eval_math_delta_code_revision as revision
from scripts import rebalance_fused_qk_ffn as budget
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "olmo31_ffn128_topology"
REPORT = REPORTS / NAME
WORK = Path("results/ifeval_fusion") / NAME
LOCK = REPORT / "protocol.json"
ART = revision.experiment.ARTIFACTS / NAME
SOURCE = {
    "code31": Path("data/models/olmo-code31"),
    "fused31": revision.experiment.ARTIFACTS / revision.STUDENT,
}
RECEIPTS = {"code31": SOURCE["code31"] / "source.json", "fused31": SOURCE["fused31"] / "fusion.json"}
REFERENCE = budget.REPORT / "ffn128.json"
OPTIONS = {"code31_transfer": ("code31", False), "code31_rescore": ("code31", True),
           "fused31_transfer": ("fused31", False)}
ROLES = ("code31", "fused31", *OPTIONS)
STRUCTURE = ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
             "head_dim", "vocab_size", "rope_parameters", "rope_scaling", "rope_theta", "sliding_window",
             "layer_types", "attention_bias", "hidden_act", "rms_norm_eps", "tie_word_embeddings")


def freeze():
    old = budget.freeze()
    original = read_json(REFERENCE)
    verify(budget.LOCK, original["protocol_sha256"])
    files = (
        Path(__file__), REFERENCE, budget.LOCK, budget.MASK_METADATA, budget.ART / "ffn128/config.json",
        revision.LOCK, revision.SCORES, *RECEIPTS.values(), Path(budget.__file__), Path("scripts/olmo2_ffn_diagonal_propagation.py"),
        Path("src/drydistill/query_compact.py"), Path("src/drydistill/width_search.py"), Path(budget.energy.engine.__file__),
    )
    protocol = {"sources": {str(p): sha(p) for p in files}, "expected_parameters": old["parameters"],
                "bodies": {role: str(path) for role, path in SOURCE.items()}, "variants": OPTIONS,
                "architecture": "Freeze the previous FFN128 packed topology and Q/K keep coordinates. "
                                "Always rebuild nine RMS repair rows from the target raw Q/K matrix. "
                                "No source weight is copied from the older version.",
                "ffn_control": "Compare transplanted FFN indices against a fresh, weight-only diagonal-moment "
                               "ranking on Code3.1 at the same widths and exact Q/K weights.",
                "fusion_control": "Also compress the previously exported Code3.1-anchored directional fusion "
                                  "with the same transferred masks and compare to its dense counterpart.",
                "cases": old["cohorts"]["reserve"], "generation": old["generation"],
                "ranking": old["ffn_ranking"],
                "scope": "Frozen topology transfer. Prior reserve cases are reused as diagnostics. "
                         "Neither new checkpoint was used in selecting the original physical topology."}
    # Normalize tuples in the variant mapping to match the serialized freeze.
    protocol["variants"] = {r: list(v) for r, v in OPTIONS.items()}
    return budget.energy.previous.seal(LOCK, protocol)


def verify_source(role, locked):
    path = RECEIPTS[role]
    verify(path, locked["sources"][str(path)])
    record = read_json(path)
    if role == "code31":
        shards = {item["path"]: item["lfs"]["oid"] for item in record["entries"]
                  if item["path"].endswith(".safetensors")}
    else:
        verify(revision.REGISTRATION, record["revision_registration_sha256"])
        shards = record["shards"] | record["extra_files"]
    for name, checksum in shards.items():
        verify(SOURCE[role] / name, checksum)
    return shards


def compat(source_config, reference):
    if any(source_config.get(k) != reference.get(k) for k in STRUCTURE):
        differs = [k for k in STRUCTURE if source_config.get(k) != reference.get(k)]
        raise ValueError(f"Frozen topology requires the same architecture: {differs}")
    if source_config["intermediate_size"] - 128 != reference["intermediate_size"]:
        raise ValueError("Unexpected FFN width")


@torch.inference_mode()
def recalculate(locked, device):
    verify_source("code31", locked)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(SOURCE["code31"], device)
    masks, _, timing = measure_masks(model, locked["ranking"] | {"removed_per_layer": 128}, device, diagonal=True)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return masks, timing


def qk_rebuild(dense, config, reference):
    seed = read_json(budget.MASK_METADATA)["seed"]
    output = dense.copy()
    for core, key in PROJECTION_CONFIGS.items():
        config[key] = reference[key]
        for layer, plan in enumerate(config[key]):
            stem = f"model.layers.{layer}.self_attn.{core}"
            matrix, gain = f"{stem}_proj.weight", f"{stem}_norm.weight"
            erase = torch.ones(len(dense[gain]), dtype=torch.bool)
            erase[plan["keep"]] = False
            output[matrix], output[gain], keep = query_weights(
                dense[matrix], dense[gain], erase, plan["rank"], seed + layer, plan["diagonal"]
            )
            if keep.tolist() != plan["keep"]:
                raise ValueError("Target Q/K mask differs from the fixed topology")
    return output


def apply_ffn(qk, masks, original_width):
    output = qk.copy()
    for layer, cut in enumerate(masks):
        if len(set(cut)) != 128 or min(cut) < 0 or max(cut) >= original_width:
            raise ValueError("Invalid FFN cut for the 128-channel budget")
        keep = torch.ones(original_width, dtype=torch.bool)
        keep[cut] = False
        for proj in ("gate", "up", "down"):
            key = f"model.layers.{layer}.mlp.{proj}_proj.weight"
            output[key] = (qk[key][:, keep] if proj == "down" else qk[key][keep]).contiguous()
    return output


@torch.inference_mode()
def export(device):
    locked = freeze()
    target_config = read_json(budget.ART / "ffn128/config.json")
    transfer = [v["removed"] for v in read_json(REFERENCE)["ffn"]]
    local, timing = recalculate(locked, device)
    torch.set_float32_matmul_precision("highest")
    overlap = [len(set(a) & set(b)) for a, b in zip(transfer, local, strict=True)]
    for body, source_folder in SOURCE.items():
        verify_source(body, locked)
        source_config = read_json(source_folder / "config.json")
        compat(source_config, target_config)
        native = read_weights(source_folder)
        full_count = sum(t.numel() for t in native.values())
        if full_count != budget.energy.previous.ORIGINAL:
            raise ValueError("Wrong dense source size")
        qk_reference = qk_rebuild(native, source_config, target_config)
        width = source_config["intermediate_size"]
        source_config["intermediate_size"] = target_config["intermediate_size"]
        for role, (src, rescore) in OPTIONS.items():
            if src != body:
                continue
            target = ART / role
            receipt = REPORT / f"{role}.json"
            if receipt.exists():
                data = read_json(receipt)
                verify(LOCK, data["protocol_sha256"])
                verify(target / "model.safetensors", data["weight_sha256"])
                continue
            masks = local if rescore else transfer
            state = apply_ffn(qk_reference, masks, width)
            count = sum(v.numel() for v in state.values())
            if count != locked["expected_parameters"] or len(state) != 355:
                raise ValueError("Wrong fixed physical budget")
            checksum = write_student(state, source_config, source_folder, target)
            copyfile(source_folder / "chat_template.jinja", target / "chat_template.jinja")
            with safe_open(target / "model.safetensors", framework="pt", device="cpu") as reopened:
                if any(not torch.equal(t.view(torch.int16), reopened.get_tensor(k).view(torch.int16))
                       for k, t in state.items()):
                    raise ValueError("Reloaded physical tensors differ")
            write_json(receipt, {
                "protocol_sha256": sha(LOCK), "source_receipt_sha256": sha(RECEIPTS[body]), "source": body,
                "path": str(target), "parameters": count, "weight_sha256": checksum,
                "config_sha256": sha(target / "config.json"), "tokenizer_sha256": sha(target / "tokenizer.json"),
                "ffn128_transferred": not rescore, "ffn_indices": masks, "ffn_overlap_vs_transfer": overlap,
                "qk_receipt": sha(REFERENCE), "new_calibration_tokens": 0, "model_forwards": 0,
                "model_backwards": 0, "rescoring_measurement": timing if rescore else None,
            })
            write_json(target / "mapping.json", read_json(receipt))
            print("ready", role, sha(receipt), sum(overlap), flush=True)
            del state
        del native, qk_reference


def receipt(role):
    return RECEIPTS[role] if role in SOURCE else REPORT / f"{role}.json"


@torch.inference_mode()
def run(role, device):
    plan = freeze()
    path = WORK / f"{role}.json"
    if path.exists():
        checked(role)
        return
    if role in SOURCE:
        verify_source(role, plan)
        folder = SOURCE[role]
        count = budget.energy.previous.ORIGINAL
    else:
        info = read_json(receipt(role))
        verify(LOCK, info["protocol_sha256"])
        folder = ART / role
        verify(folder / "model.safetensors", info["weight_sha256"])
        verify(folder / "config.json", info["config_sha256"])
        verify(folder / "tokenizer.json", info["tokenizer_sha256"])
        count = plan["expected_parameters"]
    torch.cuda.set_device(device)
    torch.manual_seed(plan["generation"]["seed"])
    model = load_checkpoint(folder, device)
    if sum(v.numel() for v in model.parameters()) != count:
        raise ValueError("The normal loader did not recover the frozen parameter count")
    tokenizer = Tokenizer.from_file(plan["generation"]["tokenizer"])
    native = Tokenizer.from_file(str(folder / "tokenizer.json"))
    for entry in plan["cases"]:
        text, limit = budget.energy.engine.prompt(entry["row"], plan["generation"])
        if native.encode(text, add_special_tokens=False).ids != entry["input"] or limit != entry["limit"]:
            raise ValueError(f"Native tokenizer changed the frozen input {entry['row']['id']}")
    rows, check = budget.energy.engine.generate(model, plan["cases"], tokenizer, plan["generation"])
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(path, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
                      "preflight": check, "rows": rows})
    print(role, len(rows), sha(path), flush=True)


def checked(role):
    path = WORK / f"{role}.json"
    raw = read_json(path)
    verify(LOCK, raw["protocol_sha256"])
    verify(receipt(role), raw["checkpoint_sha256"])
    return raw["rows"]


def report():
    plan = freeze()
    m = sorted(e["row"]["id"] for e in plan["cases"] if e["row"]["task"] == "gsm_diag")
    c = sorted(e["row"]["id"] for e in plan["cases"] if e["row"]["task"] == "mbpp_diag")
    raw = [checked(role) for role in ROLES]
    rows = [{r["id"]: r for r in data} for data in raw]
    if any(set(row) != set(m + c) or len(row) != len(data) for row, data in zip(rows, raw, strict=True)):
        raise ValueError("Different diagnostic prompts")
    number = np.array([[r[i]["correct"] for i in m] for r in rows], dtype=float)
    complete = np.array([[r[i]["correct"] and r[i]["finish"] != "length" for i in m] for r in rows], dtype=float)
    code = np.array([[r[i]["correct"] for i in c] for r in rows], dtype=float)
    comparisons = {}
    for key, maths in (("raw", number), ("complete", complete)):
        means, draws = bootstrap({"math": maths, "code": code}, 10_000, 20261219)
        comparisons[key] = {
            r: {base: {k: paired(v[i] - v[j], draws[k][i] - draws[k][j]) for k, v in means.items()}
                for j, base in enumerate(ROLES) if j != i}
            for i, r in enumerate(ROLES) if r in OPTIONS
        }
    result = {"protocol_sha256": sha(LOCK), "questions": [len(m), len(c)],
              "counts": {k: dict(zip(ROLES, map(int, v.sum(1)), strict=True))
                         for k, v in (("raw", number), ("complete", complete), ("code", code))},
              "comparisons": comparisons, "passed_code": {r: [q for q in c if rows[i][q]["correct"]]
                                                         for i, r in enumerate(ROLES)}}
    write_json(REPORT / "scores.json", result)
    print(result["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "report", *ROLES))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "export":
        export(args.device)
    elif args.action == "report":
        report()
    else:
        run(args.action, args.device)
