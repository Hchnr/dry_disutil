"""Transfer a 7B vocabulary mask to 32B and fit a first-branch, row-dependent embedding metric."""

import argparse
import fcntl
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_metric as shared
import score_olmo32b_ffn as loader
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_sharded_olmo_qk import load_sharded
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.qwen_vocab_subspace import SubspaceInput

base = shared.release
PARENT = base.DEFAULT_PACKAGE
REPORT = base.LANGUAGE / "vocab_branch_metric"
OUT = base.ROOT / "quartet_ffn_protection/vocab_branch_metric"
OLD = Path("reports/query_compact/olmo3_vocab_tail_sides/plan.json")
OLD_TOKENIZER = Path("data/models/olmo-base/tokenizer.json")
PREFIX = "model.embed_tokens."
RANK, RERANK, CHUNK = 384, 8, 256
ROLES = ("shared_metric", "row_tangent")


class FoldedInput(SubspaceInput):
    def __init__(self, exact, basis, coefficients, layout, parents, gain):
        super().__init__(exact, basis, coefficients, layout)
        self.register_buffer("parents", parents, persistent=False)
        self.gain = gain

    def forward(self, input_ids):
        rows = self.logical_rows[input_ids.flatten()]
        boundary = len(self.weight)
        output = F.embedding(rows.clamp_max(boundary - 1), self.weight)
        positions = (rows >= boundary).nonzero().flatten()
        tail_rows = rows[positions] - boundary
        residual = F.linear(self.coefficients[tail_rows], self.basis.T)
        ancestor = F.embedding(self.parents[tail_rows], self.weight).float()
        restored = residual.float() + ancestor * self.gain[tail_rows, None].float()
        output.index_copy_(0, positions, restored.to(output.dtype))
        return output.view(*input_ids.shape, self.weight.shape[-1])


def fresh_cohort(tokenizer, raw):
    from eval_olmo_vocab_tail_sides import host, old_c4_hosts_and_texts

    hosts, texts, pins = old_c4_hosts_and_texts()
    for prior in sorted(shared.REPORT.parent.glob("*/plan.json")):
        previous = len(hosts), len(texts)
        for block in base.read(prior).values():
            records = block.get("records", []) if isinstance(block, dict) else []
            for row in records:
                if isinstance(row, dict) and row.get("host"):
                    hosts.add(row["host"])
                    if mark := row.get("text_sha256") or row.get("source_text_sha256"):
                        texts.add(mark)
        if (len(hosts), len(texts)) != previous:
            pins[str(prior)] = shared.sha256(prior)
    excluded = len(hosts)
    with gzip.open(raw, "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    ordered = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"drydistill/olmo32b/vocab-metric/{i}".encode()).digest())
    records = []
    for i in ordered:
        row = rows[i]
        domain = host(row)
        digest = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or digest in texts:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:1536]
        if len(ids) >= 1024:
            records.append({"host": domain, "text_sha256": digest, "id": f"olmo32b-vocab-metric-{i:06d}", "ids": ids})
            hosts.add(domain)
            texts.add(digest)
        if len(records) == 96:
            return {"records": records, "excluded_hosts": excluded}, pins
    raise ValueError("Not enough new C4 hosts remained for the frozen independent corpus")


def freeze():
    from eval_olmo_vocab_tail_sides import RAW

    path = REPORT / "protocol.json"
    if path.is_file():
        plan = base.read(path)
        for name, expected in plan["source_sha256"].items():
            if shared.sha256(Path(name)) != expected:
                raise ValueError(f"Frozen source changed: {name}")
        return plan
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    if tokenizer.get_vocab() != Tokenizer.from_file(str(OLD_TOKENIZER)).get_vocab():
        raise ValueError("A cross-size vocabulary mask requires exact token-to-ID equality")
    devs = base.read(shared.REPORT / "protocol.json")
    old = base.read(OLD)
    fresh, historical = fresh_cohort(tokenizer, RAW)
    cfg = base.read(PARENT / "config.json")
    vocabulary, hidden, tail = cfg["vocab_size"], cfg["hidden_size"], len(old["selected_ids"])
    removed = tail * hidden - RANK * (tail + hidden) - tail
    files = (Path(__file__), OLD, OLD_TOKENIZER, RAW, shared.REPORT / "protocol.json", Path(loader.__file__),
             PARENT / "standalone.json", PARENT / "config.json", PARENT / "tokenizer.json")
    plan = {"source_sha256": historical | {str(f): shared.sha256(f) for f in files}, "fresh": fresh,
            "mask": old["selected_ids"], "vocab_size": vocabulary, "hidden_size": hidden,
            "parameters": devs["parent_parameters"] - removed, "parent_parameters": devs["parent_parameters"],
            "removed_from_parent": removed, "rank": RANK, "construction_new_data_tokens": 0,
            "mask_inherited_calibration_tokens": 4096,
            "readout_metric": "I + 0.5 times trace-normalized gain-weighted compact Q/K Gram plus trace-normalized "
                              "first-token V/O Gram. The grouped O maps for queries sharing a V head are summed. "
                              "Both arms have the same exact parent rows, BF16 parent gains and shared rank-384 "
                              "basis. Only the latter arm refits per-row coefficients after applying the V/O "
                              "post-attention normalization's directional Jacobian to the same original row. "
                              "The layer's row-independent radial scalar is held fixed by the common trace scale.",
            "gate": "Both frozen 32B development sets and fresh C4 at <=+2% paired upper bound against complete "
                    "teacher open the three frozen 32B independent holdouts. Fresh was frozen independently of fit."}
    shared.save(path, plan)
    print("Frozen 32B vocabulary cohort", len(fresh["records"]), "hosts; removed parameters", removed, flush=True)
    return plan


def trace_unit(matrix):
    return matrix / matrix.diagonal().mean()


def first_metric(shards, cfg, projections, device):
    def array(name):
        return shards.weight("model.layers.0." + name + ".weight").to(device=device, dtype=torch.float32)

    qk = []
    for side in ("q", "k"):
        gain, weight = array(f"self_attn.{side}_norm"), array(f"self_attn.{side}_proj")
        span = projections[side][0]
        if span is not None:
            gain = gain[span["keep"]]
            weight = weight[:len(gain)]
        effect = gain[:, None] * weight
        qk.append(effect.T @ effect)
    hidden, heads, groups = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    value, output = array("self_attn.v_proj"), array("self_attn.o_proj")
    grouped_output = output.view(hidden, groups, heads // groups, value.shape[0] // groups).sum(dim=2)
    vo_map = grouped_output.reshape(hidden, -1) @ value
    gain_squared = array("post_attention_layernorm").square()
    vo_gram = vo_map.T @ (vo_map * gain_squared[:, None])
    scale = vo_gram.diagonal().mean().reciprocal()
    metric = 0.5 * trace_unit(qk[0] + qk[1]) + vo_gram * scale
    metric.diagonal().add_(1.0)
    return (metric + metric.T) * 0.5, vo_map, gain_squared, scale


def select_ancestors(residual, dictionary):
    lengths = dictionary.square().sum(-1).clamp_min(1e-20)
    normalized = (dictionary / lengths.sqrt()[:, None]).to(torch.bfloat16)
    parents, gains = [], []
    for values in residual.split(CHUNK):
        choices = (values.to(torch.bfloat16) @ normalized.T).topk(RERANK, dim=1).indices
        dot = (dictionary[choices] * values[:, None]).sum(-1)
        norm = lengths[choices]
        gain = (dot / norm).clamp(0, 1).to(torch.bfloat16).float()
        pick = (gain * (2 * dot - norm * gain)).argmax(dim=1, keepdim=True)
        parents.append(choices.gather(1, pick).flatten())
        gains.append(gain.gather(1, pick).flatten())
    return torch.cat(parents), torch.cat(gains).to(torch.bfloat16)


def tangent_coefficients(rows, targets, basis, metric, vo_map, gain_squared, scale, epsilon):
    """Apply two directional RMS terms and solve each coefficient system by a rank-2 update."""
    mb = metric @ basis.T
    system = torch.linalg.cholesky(basis @ mb)
    first, second, audit = [], [], []
    for original, target in zip(rows.split(CHUNK), targets.split(CHUNK), strict=True):
        projected = original @ vo_map.T
        unit = projected / (projected.square().sum(-1, keepdim=True) + projected.shape[-1] * epsilon).sqrt()
        a = unit @ vo_map
        gain_unit = unit * gain_squared
        z = scale * (gain_unit @ vo_map - 0.5 * (unit * gain_unit).sum(-1, keepdim=True) * a)
        raw_rhs = target @ mb
        pa, pz = a @ basis.T, z @ basis.T
        lhs = torch.stack((pa, pz), dim=-1)
        rhs = lhs.flip(-1)
        fit_rhs = raw_rhs - (target * a).sum(-1, keepdim=True) * pz - (target * z).sum(-1, keepdim=True) * pa
        plain = torch.cholesky_solve(raw_rhs.T, system).T
        solution = torch.cholesky_solve(fit_rhs.T, system).T
        directions = torch.cholesky_solve(lhs, system)
        identity = torch.eye(2, device=rows.device, dtype=rows.dtype)
        update = torch.linalg.solve(identity - rhs.mT @ directions, rhs.mT @ solution.unsqueeze(-1))
        corrected = solution + (directions @ update).squeeze(-1)
        first.append(plain)
        second.append(corrected)
        errors = torch.stack((target - plain.to(torch.bfloat16).float() @ basis,
                              target - corrected.to(torch.bfloat16).float() @ basis))
        static = ((errors @ metric) * errors).sum(dim=(1, 2))
        local = static - 2 * ((errors * a).sum(-1) * (errors * z).sum(-1)).sum(-1)
        audit.append(torch.stack((static, local)))
    return torch.cat(first), torch.cat(second), torch.stack(audit).sum(0)


def link(source, destination):
    if destination.exists():
        if not destination.samefile(source):
            raise ValueError(f"Changed checkpoint link: {destination}")
    else:
        os.link(source, destination)


def publish(plan, exact, residual_basis, coefficients, layout, parent_rows, gain):
    index_path = PARENT / "model.safetensors.index.json"
    index = base.read(index_path)["weight_map"]
    dense_shard = index.pop(PREFIX + "weight")
    other_first = OUT / dense_shard
    original_manifest = base.read(PARENT / "standalone.json")
    with safe_open(PARENT / dense_shard, framework="pt", device="cpu") as src:
        original_first = {name: src.get_tensor(name) for name, shard in index.items() if shard == dense_shard}
        save_file(original_first, other_first, metadata={"format": "pt"})
        base.verify_shard(other_first, original_first, original_first)
    del original_first
    common = OUT / "embedding_common.safetensors"
    save_file({PREFIX + "weight": exact, PREFIX + "basis": residual_basis, PREFIX + "gain": gain}, common)
    metadata = OUT / "embedding_indices.safetensors"
    save_file({"layout": layout, "parents": parent_rows}, metadata)
    receipt = {}
    for role, coef in zip(ROLES, coefficients, strict=True):
        folder = OUT / role
        folder.mkdir(parents=True, exist_ok=True)
        for name in base.STATIC_FILES + ("source.json",):
            if (PARENT / name).is_file():
                link(PARENT / name, folder / name)
        for name in set(index.values()):
            link(other_first if name == dense_shard else PARENT / name, folder / name)
        link(common, folder / common.name)
        link(metadata, folder / metadata.name)
        factor = folder / "embedding_coefficients.safetensors"
        save_file({PREFIX + "coefficients": coef}, factor)
        description = {"metadata": {"total_size": 2 * plan["parameters"]}, "weight_map": index | {
            PREFIX + "weight": common.name, PREFIX + "basis": common.name, PREFIX + "gain": common.name,
            PREFIX + "coefficients": factor.name}}
        shared.save(folder / index_path.name, description)
        overlay = base.read(PARENT / "overlay.json")
        overlay["sha256"][dense_shard] = shared.sha256(other_first)
        shared.save(folder / "overlay.json", overlay)
        changed = (index_path.name, "overlay.json", other_first.name, common.name, metadata.name, factor.name)
        rest = {name: mark for name, mark in original_manifest["shard_sha256"].items() if name != dense_shard}
        receipt[role] = {"folder": str(folder), "files": rest | {name: shared.sha256(folder / name) for name in changed},
                         "parameters": plan["parameters"], "physical_int_indices_bytes": layout.numel() * 4 + parent_rows.numel() * 4}
        base.verify_shard(factor, (PREFIX + "coefficients",), {PREFIX + "coefficients": coef})
    base.verify_shard(common, (PREFIX + "weight", PREFIX + "basis", PREFIX + "gain"),
                      {PREFIX + "weight": exact, PREFIX + "basis": residual_basis, PREFIX + "gain": gain})
    return receipt


@torch.inference_mode()
def build(plan, device):
    begin = monotonic()
    cfg = base.read(PARENT / "config.json")
    compacts = base.read(PARENT / "overlay.json")["projections"]
    with loader.TensorShards(PARENT, loader.source_index(PARENT)) as shards:
        exact_weight = shards.weight(PREFIX + "weight").to(device)
        metric, vo_map, gain_squared, scale = first_metric(shards, cfg, compacts, device)
    omitted = torch.tensor(plan["mask"], device=device, dtype=torch.long).sort().values
    keep_mask = torch.ones(plan["vocab_size"], device=device, dtype=torch.bool)
    keep_mask[omitted] = False
    kept = keep_mask.nonzero().flatten()
    if omitted.unique().numel() != omitted.numel() or kept.numel() + omitted.numel() != len(exact_weight):
        raise ValueError("The inherited token mask is not a partition of the complete vocabulary")
    exact = exact_weight[kept]
    original = exact_weight[omitted].float()
    l = torch.linalg.cholesky(metric)
    weighted = original @ l
    _, eig = torch.linalg.eigh(weighted.T @ weighted)
    directions = eig[:, -RANK:].contiguous()
    source_basis = torch.linalg.solve_triangular(l.T, directions, upper=True).T.contiguous().to(torch.bfloat16)
    dictionary = exact.float() @ l
    dictionary -= (dictionary @ directions) @ directions.T
    residual = weighted - (weighted @ directions) @ directions.T
    parents, gain = select_ancestors(residual, dictionary)
    targets = original - exact[parents].float() * gain[:, None].float()
    first, second, results = tangent_coefficients(original, targets, source_basis.float(), metric,
                                                  vo_map, gain_squared, scale, cfg["rms_norm_eps"])
    if not (first.isfinite().all() and second.isfinite().all()):
        raise ValueError("Unstable fit on the row-dependent metric")
    layout = torch.empty(len(exact_weight), dtype=torch.int32, device=device)
    layout[kept] = torch.arange(len(kept), dtype=torch.int32, device=device)
    layout[omitted] = torch.arange(len(kept), len(exact_weight), dtype=torch.int32, device=device)
    print("Fitted both BF16 coefficient sets; static and row-directional errors", results.tolist(), flush=True)
    receipt = publish(plan, exact.cpu(), source_basis.cpu(), [c.to(torch.bfloat16).cpu() for c in (first, second)],
                      layout.cpu(), parents.to(torch.int32).cpu(), gain.cpu())
    shared.save(REPORT / "construction.json", {"roles": receipt, "metric_squared_errors": results.tolist(),
                                               "coefficient_change_fraction": float((first.to(torch.bfloat16) !=
                                                                                      second.to(torch.bfloat16)).float().mean()),
                                               "seconds": monotonic() - begin, "protocol_sha256": shared.sha256(REPORT / "protocol.json")})


def load_artifact(role, devices, proof, plan):
    folder = Path(proof["folder"])
    index = loader.source_index(folder)
    verified_by_native_loader = base.read(folder / "overlay.json")["sha256"]
    for name, checksum in proof["files"].items():
        actual = verified_by_native_loader.get(name)
        if (actual if actual is not None else shared.sha256(folder / name)) != checksum:
            raise ValueError(f"Changed independent checkpoint shard: {name}")
    primary = str(devices[0])
    ints = load_file(folder / "embedding_indices.safetensors", device=primary)
    rows, parents = ints["layout"], ints["parents"]
    if (rows.sort().values.tolist() != list(range(plan["vocab_size"])) or parents.min().item() < 0
            or parents.max().item() >= plan["vocab_size"] - len(plan["mask"])):
        raise ValueError("Invalid logical row or exact ancestor indices")
    source = loader.AutoModelForCausalLM.from_config

    def make(config, **kwargs):
        obj = source(config, **kwargs)
        shapes = []
        for key in ("weight", "basis", "coefficients", "gain"):
            full_key = PREFIX + key
            with safe_open(folder / index[full_key], framework="pt", device="cpu") as saved:
                shapes.append(saved.get_slice(full_key).get_shape())
        parameters = [nn.Parameter(torch.empty(shape, dtype=torch.bfloat16, device="meta"), requires_grad=False)
                      for shape in shapes]
        exact, basis, coefficients, gain = parameters
        obj.set_input_embeddings(FoldedInput(exact, basis, coefficients, rows.long(), parents, gain))
        return obj

    with patch.object(loader.AutoModelForCausalLM, "from_config", side_effect=make):
        model = loader.load_variable_sharded(folder, list(map(str, devices)), 32, folder)
    if sum(p.numel() for p in model.parameters()) != proof["parameters"]:
        raise ValueError(f"{role} actual installed parameter count differs from the published index")
    return model


def fresh_results(model, plan, role):
    records = plan["fresh"]["records"]
    seq = [s for row in records for s in wiki_windows(row["id"], row["ids"], 2048)]
    report = REPORT / role / "fresh_c4.jsonl"
    report.parent.mkdir(parents=True, exist_ok=True)
    prepared = list(batches(seq, shared.PROTOCOL["tokens_per_batch"]))
    scores = score_task(model, prepared, shared.PROTOCOL["logits_chunk"], True)
    if {row["id"]: row["tokens"] for row in scores} != {row["id"]: len(row["ids"]) - 1 for row in records}:
        raise ValueError("Independent C4 scores do not match the predeclared document and token inventory")
    shared.save(report, scores, lines=True)
    print(role, "fresh C4 documents", len(scores), flush=True)


@torch.inference_mode()
def generation_check(model, plan):
    from transformers import GenerationConfig

    dev = model.get_input_embeddings().weight.device
    example = [1, 2, *plan["mask"][:3], 42]
    ids = torch.tensor([example], device=dev)
    cfg = GenerationConfig(max_new_tokens=4, eos_token_id=None, pad_token_id=0, do_sample=False, use_cache=True)
    generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
    manual = ids
    for _ in range(4):
        logits = model(input_ids=manual, use_cache=False).logits[:, -1]
        manual = torch.cat((manual, logits.argmax(-1, keepdim=True)), dim=1)
    return {"inputs": example, "native": generated[0, len(example):].tolist(),
            "repeated_without_cache": manual[0, len(example):].tolist(), "complete_id_count": logits.shape[-1]}


@torch.inference_mode()
def score(plan, role, devices):
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    original = base.read(shared.REPORT / "protocol.json")
    if role == "teacher":
        model = load_sharded(base.SOURCE, list(map(str, devices)), 32)
    elif role == "parent":
        model = base.load_standalone(PARENT, list(map(str, devices)), 32)
    else:
        receipt = base.read(REPORT / "construction.json")
        if receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("Physical artifacts belong to a different plan")
        model = load_artifact(role, devices, receipt["roles"][role], plan)
    with shared.olmo_layer_rope(model):
        if role in ROLES:
            parity = generation_check(model, plan)
            if parity["native"] != parity["repeated_without_cache"] or parity["complete_id_count"] != plan["vocab_size"]:
                raise ValueError("The independent package changed its native generation path")
            (REPORT / role).mkdir(exist_ok=True)
            shared.save(REPORT / role / "generation.json", parity)
        with patch.object(shared, "REPORT", REPORT):
            if role in ROLES:
                dev = shared.evaluate(model, tokenizer, original, role, "development")
                shared.save(REPORT / role / "development.json", dev)
            fresh_results(model, plan, role)
            teacher = REPORT / "teacher" / "fresh_c4.jsonl"
            if role in ROLES and teacher.exists() and teacher.stat().st_size:
                fresh = shared.compare(teacher, REPORT / role / "fresh_c4.jsonl")
                if all(row["passes_2pct"] for row in dev.values()) and fresh["paired_ratio_95ci"][1] <= 1.02:
                    hold = shared.evaluate(model, tokenizer, original, role, "holdout")
                    shared.save(REPORT / role / "holdout.json", hold)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "score"))
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    parser.add_argument("--role", choices=(*ROLES, "teacher", "parent"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (f"{args.role or args.stage}.lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze()
        if args.stage != "freeze":
            torch.cuda.set_device(args.devices[0])
            torch.set_float32_matmul_precision("highest")
            if args.stage == "build":
                with torch.inference_mode():
                    build(plan, torch.device(args.devices[0]))
            elif args.role is not None:
                score(plan, args.role, args.devices)
            else:
                parser.error("score requires --role")
