"""Write one dense OLMo Think checkpoint with grounded whole-branch transfers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from scripts import eval_olmo3_think_closed_code_prompt as closed
from scripts import eval_olmo3_think_complementarity as panel
from scripts import eval_olmo3_think_panel_students as students
from scripts.ifeval_run import sha, verify, write_json


REPORT = panel.REPORT / "late_middle_ffn_graft"
WORK = panel.WORK / "late_middle_ffn_graft"
DEST = WORK / "model"
LOCK = REPORT / "protocol.json"
LAYERS = tuple(range(16, 28))
BRANCH = ("gate_proj", "up_proj", "down_proj")
LABEL = "think_anchor_ffn_graft"
DOMAIN = ("math", "code")


def key(layer, branch):
    return f"model.layers.{layer}.mlp.{branch}.weight"


def references():
    return {
        "anchor": {domain: students.WORK / f"anchor_{domain}.json" for domain in DOMAIN},
        "think": {"math": panel.WORK / "think_shared_math.json", "code": panel.WORK / "think_closed_code.json"},
        **{role: {"math": panel.WORK / f"{role}_shared_math.json",
                  "code": panel.WORK / f"{role}_closed_code.json"} for role in ("math31", "code31")},
    }


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for f, digest in plan["pins"].items():
            verify(Path(f), digest)
        return plan
    teacher = panel.freeze()
    code = closed.freeze(teacher)
    existing = students.freeze()
    anchor = existing["roles"]["anchor"]
    think = teacher["models"]["think"]
    targets = (Path(anchor["path"]), Path(think["path"]))
    assert len(anchor["shards"]) == 1
    donor = panel.read(Path(anchor["receipt"]))
    for model, path in zip((anchor, think), targets, strict=True):
        if model == anchor:
            verify(path / "config.json", donor["config_sha256"])
            verify(path / "tokenizer.json", donor["tokenizer_sha256"])
    cfg = [panel.read(p/"config.json") for p in targets]
    if any(c.get(k) != teacher["compatible_geometry"][k] for c in cfg for k in panel.GEOMETRY):
        raise ValueError("The Think and anchor models differ in native geometry")
    toks = [Tokenizer.from_file(str(p / "tokenizer.json")) for p in targets]
    vocabs = [{identifier: name for name, identifier in t.get_vocab().items()} for t in toks]
    if set(vocabs[0]) != set(vocabs[1]) or len(vocabs[0]) != 100278:
        raise ValueError("The full Think and anchor ID inventories differ")
    aliases = {i: {"anchor": vocabs[0][i], "think": vocabs[1][i]} for i in sorted(vocabs[0])
               if vocabs[0][i] != vocabs[1][i]}
    token_configs = [panel.read(p / "tokenizer.json")["model"] for p in targets]
    if (set(aliases) != set(teacher["vocabulary_differences_from_math31"]["code31"])
            or any(model["type"] != "BPE" for model in token_configs)
            or token_configs[0]["merges"] != token_configs[1]["merges"]
            or set(teacher["stops"]).intersection(aliases)):
        raise ValueError("Mismatch beyond the eleven known reserved-ID aliases")
    queues = {"math": teacher["rows"]["math"], "code": code["rows"]}
    prompt_tokens = {}
    for domain, rows in queues.items():
        for row in rows:
            if (any(t.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"] for t in toks)
                    or set(row["input_ids"]).intersection(aliases)):
                raise ValueError("Exact archived prompt IDs changed")
        prompt_tokens[domain] = sum(len(row["input_ids"]) for row in rows)
    historical = references()
    files = {Path(__file__), panel.LOCK, closed.LOCK, students.LOCK, Path(panel.__file__), Path(closed.__file__),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path(anchor["receipt"]), Path(think["receipt"]),
             Path("scripts/ifeval_rollout_margin.py"), students.REPORT / "anchor.json"}
    files |= {path for domains in historical.values() for path in domains.values()}
    files |= {folder / file for folder in targets for file in ("config.json", "tokenizer.json")}
    files.add(targets[1] / "model.safetensors.index.json")
    plan = {
        "pins": {str(p): sha(p) for p in sorted(files)}, "role": LABEL, "sources": {"anchor": anchor, "think": think},
        "layers_zero_indexed": list(LAYERS), "replaced_tensor_keys": [key(i, p) for i in LAYERS for p in BRANCH],
        "parameters": teacher["params"], "prompt_tokens": prompt_tokens, "cases": {"math": 16, "code": 16},
        "reserved_token_aliases": {str(i): v for i, v in aliases.items()},
        "evaluation": {"math_protocol": str(panel.LOCK), "code_protocol": str(closed.LOCK),
                       "caps": {"math": teacher["caps"]["math"], "code": code["cap"]},
                       "stops": teacher["stops"], "batch": teacher["batch"]},
        "baseline_raw": {role: {d: str(p) for d, p in paths.items()} for role, paths in historical.items()},
        "weight_rule": "Keep Think embeddings, classifier, all norms, all attention, all tensors of the outside "
                       "twenty layers, and the complete vocabulary. Graft 12 contiguous late-middle SwiGLU "
                       "branches from the fixed anchor. Layers 16 through 27 are the first three quarters of "
                       "the anchor's documented late intervention block. The final four decoder layers and "
                       "readout remain Think. Copy the gate and up matrices exactly, and scale output rows of "
                       "the matching donor down matrix by the ratio of Think to anchor predicted RMS.",
        "weight_only_rms_proxy": "At each layer, model branch input as isotropic standard Gaussian. Each gate/up "
                                 "row pair induces jointly Gaussian preactivations from its weight norms and "
                                 "dot product. Use a fixed 16-point Gauss-Hermite rule for the second moment "
                                 "of SiLU(g)*u. The channel mean is 0.5*dot(g_row,u_row). Ignore inter-channel "
                                 "covariances, retain the exact correlated mean term at down output, and set "
                                 "each down row scale to sqrt(E_Think[z^2]/E_anchor[z^2]) bounded in [0.5,2]. "
                                 "Round once to BF16. No hidden-state recording, backward, router, or task label.",
        "scope": "One physical diagnostic artifact, frozen before its first output. The math+closed-code 16+16 "
                 "outcomes of the source models and older students are already exposed. No archived blind "
                 "tasks opened or further candidate chosen in this experiment.",
        "strict_goal": "On this same-item diagnostic retain at least 14 anchor math and 11 Think closed-code "
                       "strict scores, plus separately report itemwise source-arm retention. Report raw correct, "
                       "EOS, strict, paired intervals and exact answer sets even if the target is missed.",
    }
    write_json(LOCK, plan)
    return plan


def predicted_rms(gate, up, down, nodes, coeff):
    first = gate.float()
    second = up.float()
    var_g = first.square().sum(1)
    var_u = second.square().sum(1)
    cross = (first*second).sum(1)
    rho_squared = (cross.square() / (var_g*var_u).clamp_min(1e-20)).clamp(0, 1)
    sigma = (nodes[:, None] * var_g.sqrt()[None, :])
    gate_squared = F.silu(sigma).square()
    weight0 = coeff @ gate_squared
    weight2 = (coeff * nodes.square()) @ gate_squared
    second_moment = var_u * ((1-rho_squared)*weight0 + rho_squared*weight2)
    mean = 0.5*cross
    variance = (second_moment - mean.square()).clamp_min(0)
    w = down.float()
    return (w.square() @ variance + (w @ mean).square()).clamp_min(1e-20).sqrt()


def copy_same_disk(source, target):
    if target.exists():
        if target.samefile(source) or sha(target) == sha(source):
            return
        raise ValueError(f"Existing destination differs from the fixed source {target}")
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def source_inventory(plan):
    jobs = [(Path(spec["path"]) / file, mark) for spec in plan["sources"].values()
            for file, mark in spec["shards"].items()]
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda x: verify(*x), jobs))
    return {str(path): digest for path, digest in jobs}


@torch.inference_mode()
def build(plan):
    receipt = REPORT / "construction.json"
    if receipt.exists():
        p = panel.read(receipt)
        verify(LOCK, p["protocol_sha256"])
        for name, digest in p["files"].items():
            verify(DEST / name, digest)
        return p
    start = monotonic()
    checked = source_inventory(plan)
    donor = Path(plan["sources"]["anchor"]["path"]) / "model.safetensors"
    host = Path(plan["sources"]["think"]["path"])
    index_file = "model.safetensors.index.json"
    index = panel.read(host / index_file)["weight_map"]
    designed = set(plan["replaced_tensor_keys"])
    grid, quadrature = np.polynomial.hermite.hermgauss(16)
    nodes = torch.tensor(grid * np.sqrt(2), dtype=torch.float32)
    coefficients = torch.tensor(quadrature / np.sqrt(np.pi), dtype=torch.float32)
    evidence, manifest = {}, {}
    DEST.mkdir(exist_ok=True)
    with ExitStack() as stack:
        original = {file: stack.enter_context(safe_open(host / file, framework="pt", device="cpu"))
                    for file in sorted(set(index.values()))}
        source = stack.enter_context(safe_open(donor, framework="pt", device="cpu"))
        if set(index) != set(source.keys()) or len(index) != 355 or not designed.issubset(index):
            raise ValueError("Model tensor-name alignment failed")
        for name, file in index.items():
            left, right = original[file].get_slice(name), source.get_slice(name)
            if left.get_shape() != right.get_shape() or left.get_dtype() != "BF16" or right.get_dtype() != "BF16":
                raise ValueError(f"BF16 tensor coordinate mismatch {name}")
        replacements = {}
        for layer in LAYERS:
            names = tuple(key(layer, suffix) for suffix in BRANCH)
            think = [original[index[n]].get_tensor(n) for n in names]
            anchor = [source.get_tensor(n) for n in names]
            before = predicted_rms(*think, nodes, coefficients)
            donor_rms = predicted_rms(*anchor, nodes, coefficients)
            ratio = (before/donor_rms).clamp(0.5, 2)
            graft = (anchor[2].float() * ratio[:, None]).bfloat16().contiguous()
            replacements.update(zip(names, (anchor[0], anchor[1], graft), strict=True))
            actual = predicted_rms(anchor[0], anchor[1], graft, nodes, coefficients)
            evidence[str(layer)] = {
                "row_scale_p05_p50_p95": ratio.quantile(torch.tensor([.05, .5, .95])).tolist(),
                "clipped_rows": int(((ratio == .5) | (ratio == 2)).sum()),
                "proxy_mean_abs_log_ratio_before": float((donor_rms/before).log().abs().mean()),
                "proxy_mean_abs_log_ratio_after_bf16": float((actual/before).log().abs().mean()),
            }
        unchanged, moved, numel = [], [], 0
        for file, reader in original.items():
            names = sorted(reader.keys())
            if designed.intersection(names):
                packed = {name: replacements[name] if name in replacements else reader.get_tensor(name) for name in names}
                save_file(packed, DEST / file, metadata={"format": "pt"})
            else:
                copy_same_disk(host / file, DEST / file)
            with safe_open(DEST / file, framework="pt", device="cpu") as stored:
                if set(stored.keys()) != set(names):
                    raise ValueError("Physical shard keys changed")
                for name in names:
                    current = stored.get_tensor(name)
                    reference = replacements[name] if name in replacements else reader.get_tensor(name)
                    if not current.equal(reference):
                        raise ValueError(f"Physical BF16 readback mismatch for {name}")
                    numel += current.numel()
                    (moved if name in designed else unchanged).append(name)
            manifest[file] = sha(DEST / file)
        if numel != plan["parameters"] or len(moved) != 36 or not {
                "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}.issubset(unchanged):
            raise ValueError("Graft topology or I/O integrity check failed")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                 "special_tokens_map.json", "chat_template.jinja", "merges.txt", "vocab.json", index_file):
        shutil.copy2(host/name, DEST/name)
        manifest[name] = sha(DEST / name)
    result = {
        "protocol_sha256": sha(LOCK), "source_weights_verified": checked, "path": str(DEST),
        "parameters": numel, "elapsed_seconds": monotonic()-start, "files": manifest,
        "physical_weight_shards_bytes": sum((DEST / file).stat().st_size for file in original),
        "bitwise_think_unchanged_tensors": unchanged, "actual_replaced": moved,
        "layer_weight_proxy": evidence,
    }
    write_json(receipt, result)
    print("Saved verified physical graft", numel, "unchanged", len(unchanged), "seconds", result["elapsed_seconds"], flush=True)
    return result


@torch.inference_mode()
def score_domain(plan, built, domain, gpu):
    with (panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, digest in built["files"].items():
            verify(DEST / name, digest)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        p = panel.freeze()
        if domain == "code":
            q = closed.freeze(p)
            p = p | {"rows": {"code": q["rows"]}, "caps": {"code": q["cap"]}}
        model = panel.common.load_model(DEST, device)
        if sum(w.numel() for w in model.parameters()) != plan["parameters"]:
            raise ValueError("Standalone BF16 model count differs")
        tokenizer = Tokenizer.from_file(str(DEST / "tokenizer.json"))
        for row in p["rows"][domain]:
            if tokenizer.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Native prompt input mismatch: {row['id']}")
        started = monotonic()
        rows = panel.generate(model, tokenizer, p, LABEL, domain, "shared")
        raw = WORK / f"{LABEL}_{domain}.json"
        write_json(raw, {"protocol_sha256": sha(LOCK), "model_receipt_sha256": sha(REPORT / "construction.json"),
                         "role": LABEL, "domain": domain, "gpu": gpu, "rows": rows})
        print(domain, "strict", sum(r["strict"] for r in rows), "correct", sum(r["correct"] for r in rows),
              "eos", sum(r["finish"] == "eos" for r in rows), "seconds", monotonic()-started, flush=True)


def summarize(plan):
    rng = np.random.default_rng(panel.SEED)
    result = {}
    strict_draws, summaries = [], []
    for domain in DOMAIN:
        files = {role: Path(spec[domain]) for role, spec in plan["baseline_raw"].items()}
        files[LABEL] = WORK / f"{LABEL}_{domain}.json"
        if not files[LABEL].is_file():
            return
        loaded = {role: panel.read(path) for role, path in files.items()}
        verify(LOCK, loaded[LABEL]["protocol_sha256"])
        verify(REPORT / "construction.json", loaded[LABEL]["model_receipt_sha256"])
        ids = [r["id"] for r in loaded[LABEL]["rows"]]
        if len(ids) != 16 or len(set(ids)) != 16:
            raise ValueError("Wrong candidate coverage")
        rows = {}
        for role, loaded_info in loaded.items():
            if role != LABEL:
                previous_lock = students.LOCK if role == "anchor" else panel.LOCK if domain == "math" else closed.LOCK
                verify(previous_lock, loaded_info["protocol_sha256"])
            raw = {r["id"]: r for r in loaded_info["rows"]}
            if set(raw) != set(ids) or len(raw) != len(loaded_info["rows"]):
                raise ValueError(f"Mismatched same-question alignment {role}/{domain}")
            rows[role] = [raw[item] for item in ids]
        strict = {role: np.array([r["strict"] for r in case], bool) for role, case in rows.items()}
        sample = rng.integers(0, 16, size=(10000, 16))
        t = strict[LABEL]
        primary = "anchor" if domain == "math" else "think"
        comparison = {}
        for role, ref in strict.items():
            if role == LABEL:
                continue
            delta = t.astype(float) - ref
            comparison[role] = {"paired_delta_pp": 100*float(delta.mean()),
                                "paired_ci95_pp": (100*np.quantile(delta[sample].mean(1), [.025, .975])).tolist(),
                                "source_only_strict": [item for item,a,b in zip(ids, ref, t, strict=True) if a and not b],
                                "graft_only_strict": [item for item,a,b in zip(ids, ref, t, strict=True) if not a and b],
                                "shared_strict": int((ref&t).sum())}
        result[domain] = {"source_raw_sha256": {str(p): sha(p) for p in files.values()}, "paired": comparison,
                          "per_model": {role: {"strict": int(strict[role].sum()),
                                              "raw_correct": sum(x["correct"] for x in samples),
                                              "natural_eos": sum(x["finish"] == "eos" for x in samples),
                                              "median_generated_tokens": float(np.median([len(x["tokens"]) for x in samples]))}
                                        for role,samples in rows.items()}}
        strict_draws.append((t.astype(float)-strict[primary])[sample].mean(1))
        summaries.append(t.mean())
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "panels": result,
               "graft_equal_macro_pct": 100*float(np.mean(summaries)),
               "primary_source_equal_macro_pct": 100*(14+11)/32,
               "vs_primary_source_macro_ci95_pp": (100*np.quantile(np.mean(strict_draws, axis=0), [.025,.975])).tolist()})
    print("Finished paired dense graft", {d: v["per_model"][LABEL] for d,v in result.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "math", "code", "report"))
    parser.add_argument("--gpu", type=int, choices=(1, 3))
    options = parser.parse_args()
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    if options.stage == "build":
        with (WORK / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = freeze()
            print("Frozen late-middle anchored FFN graft", sha(LOCK), flush=True)
            build(plan)
    elif options.stage == "report":
        summarize(freeze())
    elif options.gpu is None:
        parser.error("Select the authorized GPU for scoring")
    else:
        plan = freeze()
        built = panel.read(REPORT / "construction.json")
        score_domain(plan, built, options.stage, options.gpu)


if __name__ == "__main__":
    main()
