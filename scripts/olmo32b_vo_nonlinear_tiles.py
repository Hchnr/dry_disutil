"""Compare native worst-domain short probes with a weight-only equal-budget V/O control."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import olmo32b_rank192_archived_fit as ranked
from drydistill.value_compact import CompactOutput, CompactValues
from olmo32b_group_value_metric import fixed_sign, normalized_fold

prior = ranked.prior
base, shared, first, anchors = ranked.base, ranked.shared, ranked.first, ranked.anchors
PARENT = ranked.OUT / ranked.ROLES[1]
PARENT_REPORT = ranked.REPORT / ranked.ROLES[1]
REPORT = ranked.REPORT.with_name("vo_nonlinear_tiles")
OUT = ranked.OUT.with_name(REPORT.name)
MANIFEST = ranked.MANIFEST
ROLES = ("native_worst_domain", "spectral_equal_budget")
GROUPS, QUERIES, HIDDEN, HEAD, WIDTH, BANDS = 8, 5, 5120, 128, 120, 6
PREFIX, SCORED, RIDGE = 128, 64, 1e-4
REMOVED = BANDS * GROUPS * (HEAD - WIDTH) * (1 + QUERIES) * HIDDEN
TARGET = ranked.TARGET - REMOVED
ARCHIVE = Path("reports/query_compact")
PG_ARCHIVE = ARCHIVE / "32b_quartet_ffn_protection/group_value_metric/pg19_training_context_fit_120/protocol.json"
C4_ARCHIVE = (ARCHIVE / "qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/"
              "paired_state_wordstart_readout/wordstart_internal_mixing/corpus_transfer/protocol.json")
load_anchored = anchors.load


def freeze(devices):
    report = ranked.REPORT / "outcome.json"
    manifest = base.read(PARENT / MANIFEST)
    cfg = base.read(PARENT / "config.json")
    requirement = {"selected": ranked.ROLES[1], "independent_pass": True, "original_utility": "pass", "finished": True}
    if (base.read(report) != requirement or manifest["physical_parameters"] != ranked.TARGET or
            (cfg["num_key_value_heads"], cfg["num_attention_heads"], cfg["hidden_size"],
             cfg.get("attention_bias", False)) != (GROUPS, GROUPS * QUERIES, HIDDEN, False)):
        raise ValueError("The qualified BF16 parent or native GQA geometry changed")
    local = [i for i, kind in enumerate(cfg["layer_types"]) if kind == "sliding_attention"]
    if len(local) != 48:
        raise ValueError("Expected 48 sliding-attention layers")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    pg = [{"id": row["id"], "source_sha256": row["source_sha256"], "source_offset": 256,
           "ids": row["ids"][256:256 + PREFIX + 1]} for row in base.read(PG_ARCHIVE)["training"]["books"]]
    c4_archive = base.read(C4_ARCHIVE)
    c4 = [{"id": row["id"], "source_sha256": row["original_source_sha256"], "host": row["canonical_host"],
           "source_offset": 0, "ids": tokenizer.encode(row["text"], add_special_tokens=False).ids[:PREFIX + 1]}
          for row in c4_archive["train"]["c4_matched"][:2]]
    if (len(pg) != 2 or len(c4) != 2 or any(not row["id"].startswith("official-c4-en-train-00000/") for row in c4)
            or len({row["host"] for row in c4}) != 2 or len({row["source_sha256"] for row in pg + c4}) != 4
            or any(len(row["ids"]) != PREFIX + 1 for row in pg + c4)):
        raise ValueError("Invalid archived train input identities or sizes")
    paths = [Path(__file__), Path(ranked.__file__), Path(prior.previous.exporter.__file__),
             Path(prior.evaluator.__file__), Path(anchors.__file__), Path("scripts/olmo32b_group_value_metric.py"),
             Path("src/drydistill/value_compact.py"), PG_ARCHIVE, C4_ARCHIVE, report,
             ranked.REPORT / "protocol.json", ranked.REPORT / "physical_axis_audit.json",
             PARENT_REPORT / "original_utility/quality_gate_decisions.json",
             PARENT / MANIFEST, PARENT / first.INDEX, PARENT / "overlay.json", PARENT / "tokenizer.json",
             shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json"]
    protocol = {
        "devices": [str(d) for d in devices], "parent": str(PARENT), "role_precedence": list(ROLES),
        "source_sha256": {str(path): shared.sha256(path) for path in paths},
        "ranges": [local[i:i+8] for i in range(0, len(local), 8)],
        "parent_parameters": ranked.TARGET, "candidate_parameters": TARGET, "saved_parameters": REMOVED,
        "output_rank": 192, "groups": GROUPS, "queries_per_group": QUERIES, "physical_v_o_head_width": WIDTH,
        "native_padded_attention_value_width": HEAD, "archive": {"pg19_train": pg, "c4_train": c4},
        "archived_c4_source_revision": c4_archive["source_revision"],
        "scored_target_positions_per_prefix": SCORED, "forwarded_tokens_per_prefix": PREFIX,
        "unique_archive_input_positions": (len(pg) + len(c4)) * PREFIX,
        "new_train_corpus_scans": 0, "dense_teacher_calibration_forwards": 0,
        "maximum_replayed_model_input_positions": (2 * BANDS + 2) * (len(pg) + len(c4)) * PREFIX,
        "weight_rule": "For each sliding layer, form C=V V^T and G=sum over five O_j^T diag(post_attention_norm_gain^2) O_j. "
                       "Use trace ridge 1e-4 and the bottom 8/(sum all) operator eigenvalue ratio (eigenvalue mass aggregated "
                       "over 8 groups) to nominate 2 layers per fixed depth band. Both arms use the same independently "
                       "balanced, rounded BF16 V and O matrices with their top 120 spectral axes.",
        "native_rule": "The weight-only arm takes the best spectral layer per band. The native arm starts with the parent "
                       "and visits six frozen bands in increasing depth. Try both nominees with prior native choices "
                       "installed and choose the smaller worst-domain mean of max(0, delta mean gold NLL) + full-vocabulary "
                       "KL(parent || candidate), each measured per document over final 64 targets. Ties use the smaller "
                       "worst-domain KL, then lower layer index. Score the weight-only accumulation once. No new data scans.",
        "qualification": "For both physical packages replay original native parity and all three unchanged developer "
                         "language gates. First eligible by role precedence alone receives original independent language "
                         "panels and, if all pass, original 60 Wiki plus 5,934 utility samples.",
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != protocol:
            raise ValueError("Frozen native probe inputs or scoring changed")
    else:
        shared.save(lock, protocol)
    return protocol


def projections(attn, device):
    return (CompactValues(HIDDEN, [WIDTH] * GROUPS, HEAD, device=device, dtype=torch.bfloat16),
            CompactOutput(HIDDEN, [WIDTH] * (GROUPS * QUERIES), HEAD, device=device, dtype=torch.bfloat16))


def install(attn, weights, stack):
    for attr, new, weight in zip(("v_proj", "o_proj"), projections(attn, "meta"), weights, strict=True):
        device = getattr(attn, attr).weight.device
        new.weight = torch.nn.Parameter(weight.to(device), requires_grad=False)
        new.keep = new.keep.to(device)
        stack.enter_context(patch.object(attn, attr, new.eval()))


def load_compact(folder, devices):
    widths = base.read(Path(folder) / MANIFEST).get("value_group_widths", {})
    factory = first.work.loader.AutoModelForCausalLM.from_config

    def make(config, **kwargs):
        model = factory(config, **kwargs)
        for i, group_widths in widths.items():
            if group_widths != [WIDTH] * GROUPS or config.layer_types[int(i)] != "sliding_attention":
                raise ValueError("Invalid compact V/O metadata")
            attn = model.model.layers[int(i)].self_attn
            attn.v_proj, attn.o_proj = projections(attn, "meta")
        return model

    with patch.object(first.work.loader.AutoModelForCausalLM, "from_config", side_effect=make):
        model = load_anchored(folder, devices)
    for i in widths:
        attn = model.model.layers[int(i)].self_attn
        for proj in (attn.v_proj, attn.o_proj):
            proj.keep = proj.keep.to(proj.weight.device)
    return model


def geometry(layer, materialize=False):
    attn = layer.self_attn
    v = attn.v_proj.weight.reshape(GROUPS, HEAD, HIDDEN).float()
    o = attn.o_proj.weight.reshape(HIDDEN, GROUPS, QUERIES, HEAD).permute(1, 2, 0, 3).float()
    gain = layer.post_attention_layernorm.weight.float()
    weighted = o * gain[None, None, :, None]
    v_gram = v @ v.mT
    o_gram = (weighted.mT @ weighted).sum(1)
    values, vectors = torch.linalg.eigh(v_gram)
    roots = (values.clamp_min(0) + RIDGE * values.mean(-1, keepdim=True).clamp_min(1e-12)).sqrt()
    root = (vectors * roots.unsqueeze(-2)) @ vectors.mT
    product = root @ o_gram @ root
    vals, vecs = torch.linalg.eigh((product + product.mT) * 0.5)
    power = vals.clamp_min(0)
    if not materialize:
        return float(power[:, :HEAD - WIDTH].sum() / power.sum().clamp_min(1e-20))
    inverse = (vectors / roots.unsqueeze(-2)) @ vectors.mT
    keep = fixed_sign(vecs[..., -WIDTH:])
    v_small, o_small = normalized_fold(keep.mT @ inverse, root @ keep, v, o)
    v_small = v_small.reshape(GROUPS * WIDTH, HIDDEN).to("cpu", torch.bfloat16).contiguous()
    o_small = o_small.permute(2, 0, 1, 3).reshape(HIDDEN, GROUPS * QUERIES * WIDTH).to("cpu", torch.bfloat16).contiguous()
    if not (v_small.isfinite().all() and o_small.isfinite().all()):
        raise ValueError("Invalid folded BF16 factors")
    return v_small, o_small


def logs(model, archive):
    device = model.get_input_embeddings().weight.device
    result = {}
    for bucket, rows in archive.items():
        tokens = torch.tensor([row["ids"] for row in rows], device=device)
        gold = tokens[:, -SCORED:].unsqueeze(-1)
        state = model.model(input_ids=tokens[:, :-1].contiguous(), use_cache=False).last_hidden_state[:, -SCORED:]
        logits = model.lm_head(state).float().log_softmax(-1)
        result[bucket] = (logits, -logits.gather(-1, gold).squeeze(-1).mean(-1, dtype=torch.float64))
    return result


def comparison(current, parent, archive):
    per_doc, by_domain = {}, {}
    for domain, (p, p_nll) in parent.items():
        q, q_nll = current[domain]
        delta = q_nll - p_nll
        kl = (p.exp() * (p - q)).sum(-1, dtype=torch.float64).mean(-1).clamp_min(0)
        objective = delta.clamp_min(0) + kl
        by_domain[domain] = {"objective_nats": float(objective.mean()), "mean_delta_nll_nats": float(delta.mean()),
                             "mean_kl_nats": float(kl.mean())}
        per_doc[domain] = [{"id": row["id"], "delta_nll_nats": d, "kl_nats": k}
                           for row, d, k in zip(archive[domain], delta.tolist(), kl.tolist(), strict=True)]
    return {"worst_objective_nats": max(v["objective_nats"] for v in by_domain.values()),
            "worst_kl_nats": max(v["mean_kl_nats"] for v in by_domain.values()),
            "domains": by_domain, "documents": per_doc}


def names(layer):
    return tuple(f"model.layers.{layer}.self_attn.{attr}.weight" for attr in ("v_proj", "o_proj"))


def export(model, role, layers, matrices):
    exporter = prior.previous.exporter
    weights = {key: w for layer in layers for key, w in zip(names(layer), matrices[layer], strict=True)}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    stage = OUT / ".value_staging"
    dest = OUT / role
    metadata = {str(layer): [WIDTH] * GROUPS for layer in layers}
    if not dest.exists():
        with patch.multiple(exporter, PARENT=PARENT, OUT=stage, ROLE=role):
            exporter.export({"parameters": TARGET}, weights, widths)
        artifact = stage / role
        manifest = base.read(artifact / MANIFEST)
        shared.save(artifact / MANIFEST, manifest | {"value_group_widths": metadata})
        artifact.rename(dest)
    manifest = base.read(dest / MANIFEST)
    index = base.read(dest / first.INDEX)["weight_map"]
    if manifest["value_group_widths"] != metadata or manifest["physical_parameters"] != TARGET:
        raise ValueError("A physical candidate changed")
    for key, value in weights.items():
        with safe_open(dest / index[key], framework="pt", device="cpu") as shard:
            if not value.view(torch.int16).equal(shard.get_tensor(key).view(torch.int16)):
                raise ValueError("Saved BF16 factors differ from the probed materialization")
    return {"manifest_sha256": shared.sha256(dest / MANIFEST), "layers": layers, "changed_tensors": sorted(weights),
            "rewritten_shards": sorted({index[k] for k in weights})}


def build(model, plan):
    start = perf_counter()
    layers = model.model.layers
    archive = plan["archive"]
    risks = {i: geometry(layers[i]) for band in plan["ranges"] for i in band}
    nominees = [sorted(band, key=lambda i: (risks[i], i))[:2] for band in plan["ranges"]]
    matrices = {i: geometry(layers[i], True) for band in nominees for i in band}
    print("Nominees and weights-only choices", nominees, flush=True)
    parent = logs(model, archive)
    native, rounds = [], []
    with ExitStack() as selected:
        for band in nominees:
            records = {}
            for i in band:
                with ExitStack() as probe:
                    install(layers[i].self_attn, matrices[i], probe)
                    records[i] = comparison(logs(model, archive), parent, archive)
            layer = min(band, key=lambda i: (records[i]["worst_objective_nats"], records[i]["worst_kl_nats"], i))
            install(layers[layer].self_attn, matrices[layer], selected)
            rounds.append({"prior_layers": native.copy(), "picked": layer, "probes": records})
            native.append(layer)
            print("Native choice", layer, {i: score["worst_objective_nats"] for i, score in records.items()}, flush=True)
    spectral = [band[0] for band in nominees]
    with ExitStack() as control:
        for layer in spectral:
            install(layers[layer].self_attn, matrices[layer], control)
        control_fit = comparison(logs(model, archive), parent, archive)
    selection = {"parent_nll_nats": {d: x[1].tolist() for d, x in parent.items()},
                 "weight_tail_fractions": risks, "band_nominees_weight_order": nominees, "native_rounds": rounds,
                 "calibration_totals": {ROLES[0]: rounds[-1]["probes"][native[-1]], ROLES[1]: control_fit},
                 "new_train_corpus_scans": 0, "unique_archived_train_prefixes": 4,
                 "actual_fit_replayed_positions": 7168}
    shared.save(REPORT / "probe_choice.json", selection)
    result = {role: export(model, role, kept, matrices) for role, kept in zip(ROLES, (native, spectral), strict=True)}
    shared.save(REPORT / "construction.json", {
        "roles": result, "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "probe_choice_sha256": shared.sha256(REPORT / "probe_choice.json"),
        "seconds_excluding_parent_load": perf_counter() - start,
    })


@contextmanager
def installed(model, role, receipt):
    folder = OUT / role
    index = base.read(folder / first.INDEX)["weight_map"]
    with ExitStack() as state:
        handles = {name: state.enter_context(safe_open(folder / name, framework="pt", device="cpu"))
                   for name in receipt["rewritten_shards"]}
        for i in receipt["layers"]:
            weights = [handles[index[key]].get_tensor(key) for key in names(i)]
            install(model.model.layers[i].self_attn, weights, state)
        if sum(p.numel() for p in model.parameters()) != TARGET:
            raise ValueError("Native physical model did not match the V/O budget")
        yield


def paired(scoring, selected, held):
    def get_pair(folder):
        result = {role: shared.compare(PARENT_REPORT / folder, REPORT / role / folder) for role in ROLES}
        result["native_vs_spectral"] = shared.compare(REPORT / ROLES[1] / folder, REPORT / ROLES[0] / folder)
        return result

    development = {task: get_pair(Path("development") / f"{task}.jsonl" if task != "fresh_c4" else Path("fresh_c4.jsonl"))
                   for task in (*shared.TASKS, "fresh_c4")}
    independent = {}
    if held:
        for task in scoring["holdout_settings"]:
            rel = Path("holdout") / f"{task}.jsonl"
            independent[task] = shared.compare(PARENT_REPORT / rel, REPORT / selected / rel)
    shared.save(REPORT / "paired_language.json", {"development": development, "independent": independent})


@torch.inference_mode()
def run(plan, devices):
    outcome = REPORT / "outcome.json"
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    scoring = base.read(shared.REPORT / "protocol.json")
    model = load_anchored(PARENT, devices)
    path = REPORT / "construction.json"
    held = {}
    with shared.olmo_layer_rope(model):
        if not path.exists():
            build(model, plan)
        record = base.read(path)
        if (record["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or
                record["probe_choice_sha256"] != shared.sha256(REPORT / "probe_choice.json") or
                any(entry["manifest_sha256"] != shared.sha256(OUT / role / MANIFEST)
                    for role, entry in record["roles"].items())):
            raise ValueError("The pre-development construction changed")
        for role in ROLES:
            if not (REPORT / role / "admission.json").exists():
                with installed(model, role, record["roles"][role]), patch.object(prior.evaluator, "REPORT", REPORT):
                    prior.evaluator.native_development(model, role, tokenizer, scoring)
        selected = next((role for role in ROLES if base.read(REPORT / role / "admission.json")["admitted"]), None)
        selection = {"selected": selected, "role_precedence": list(ROLES),
                     "admission_sha256": {role: shared.sha256(REPORT / role / "admission.json") for role in ROLES}}
        destination = REPORT / "selection.json"
        if destination.exists() and base.read(destination) != selection:
            raise ValueError("Selection after admission changed")
        if not destination.exists():
            shared.save(destination, selection)
        if selected:
            where = REPORT / selected / "holdout.json"
            if not where.exists():
                with installed(model, selected, record["roles"][selected]), patch.object(shared, "REPORT", REPORT):
                    shared.save(where, shared.evaluate(model, tokenizer, scoring, selected, "holdout"))
            held = base.read(where)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    paired(scoring, selected, held)
    passed = len(held) == 3 and all(v["passes_2pct"] for v in held.values())
    status = None
    if passed:
        with patch.object(anchors, "load", load_compact), patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([selected], devices)
        result = REPORT / selected / "original_utility/quality_gate_decisions.json"
        status = base.read(result)[selected]["qualification"]
    shared.save(outcome, {"selected": selected, "independent_pass": passed, "original_utility": status, "finished": True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    args = cli.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    with ExitStack() as leases:
        session = leases.enter_context((REPORT / "run.lock").open("a"))
        fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = freeze(devices)
        print("Frozen native V/O", shared.sha256(REPORT / "protocol.json"), flush=True)
        if args.stage == "run":
            for d in devices:
                lease = leases.enter_context((base.ROOT.parent / f"cuda{d.index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(frozen, devices)
