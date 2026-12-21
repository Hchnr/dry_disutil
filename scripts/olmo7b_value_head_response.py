"""Freeze and write a smaller V/O bank from native attended-head responses."""

import argparse
import csv
from contextlib import ExitStack, contextmanager
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

import eval_olmo_paired_parent_real_attention as original
import olmo32b_peak_gain_train_windows as archive
from drydistill import olmo_vocab_tail as native
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab


REPORT = original.REPORT.with_name("value_head_response_fold")
WORK = original.WORK.with_name(REPORT.name)
ROLE = "rank384_value_head_response"
PARENT = original.WORK / original.NAME
OUT = WORK / ROLE
SOURCE_PARAMS, TEACHER_PARAMS = 6_849_500_672, 7_298_011_136
HIDDEN, HEADS, SIZE = 4096, 32, 128
DEPTHS = (3, 7, 11, 15, 19, 23, 26, 28, 30, 31)
PACKET, HEAD_CAP, DONORS, GROUPS = 80, 4, 12, (8, 4)
DOMAINS = "pg19_train", "c4_train"
FIT_GATES = (0.00035, 0.0035, 0.00020)
CHECK_GATES = (0.00025, 0.0025, 0.00015)
SALT = "olmo7b-value-head-response-fold-v1"
MAPPING = "compact_value_keep"
read, digest = original.source.read, original.source.digest


class SlimValue(nn.Linear):
    """Compute fewer value coordinates and restore native SDPA layout with zeros."""

    def __init__(self, keep):
        super().__init__(HIDDEN, len(keep), bias=False, device="meta", dtype=torch.bfloat16)
        self.register_buffer("keep", torch.tensor(keep, dtype=torch.long), persistent=False)

    def forward(self, x):
        active = F.linear(x, self.weight)
        return active.new_zeros((*active.shape[:-1], HIDDEN)).index_copy_(-1, self.keep, active)


class SlimAnswer(nn.Linear):
    """Contract only the corresponding live attention output features."""

    def __init__(self, keep):
        super().__init__(len(keep), HIDDEN, bias=False, device="meta", dtype=torch.bfloat16)
        self.register_buffer("keep", torch.tensor(keep, dtype=torch.long), persistent=False)

    def forward(self, x):
        return F.linear(x.index_select(-1, self.keep), self.weight)


def load_candidate(folder, device):
    mapping = read(Path(folder) / "mapping.json")
    layouts = mapping[MAPPING]
    previous = native.install_compact_projections

    def install(model, plans):
        previous(model, plans)
        for depth, keep in layouts.items():
            layer = model.model.layers[int(depth)].self_attn
            if len(keep) != HIDDEN - PACKET or keep != sorted(set(keep)):
                raise ValueError("Unexpected native kept V/O coordinates")
            layer.v_proj, layer.o_proj = SlimValue(keep), SlimAnswer(keep)

    with patch.object(native, "install_compact_projections", side_effect=install):
        model = load_paired_parent_vocab(folder, device)
    if sum(v.numel() for v in model.parameters()) != mapping["effective_parameters"]:
        raise ValueError("Native loader installed a different physical budget")
    return model


def data_order(row):
    return hashlib.sha256(f"{SALT}/{row['id']}".encode()).hexdigest()


def freeze():
    path = REPORT / "protocol.json"
    past = archive.REPORT / "training_windows.json"
    parent_plan = read(original.LOCK)
    quality = read(original.REPORT / "quality.json")
    extended = read(original.REPORT / "extended/decision.json")
    utility = list(csv.DictReader((original.REPORT / "original_utility/quality_gate.csv").open()))
    config = read(PARENT / "config.json")
    hashes = read(original.RECEIPT)["model"]["sha256"]
    if (not quality["primary_superiority"] or not extended["pg19_teacher_upper_at_most_two_percent"] or
            not extended["all_six_bpb_upper_at_most_two_percent"] or any(x["decision"] != "pass" for x in utility) or
            read(original.RECEIPT)["model"]["parameters"] != SOURCE_PARAMS or
            (config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"]) != (HIDDEN, HEADS, HEADS)):
        raise ValueError("Expected the fully qualified same-tokenizer MHA parent")
    if digest(PARENT / "tokenizer.json") != digest(archive.PARENT / "tokenizer.json"):
        raise ValueError("TRAIN arrays must share the exact OLMo tokenizer")
    eval_hosts = {r["host"] for key in ("fresh_c4", "previous_c4") for r in parent_plan[key]["records"] if "host" in r}
    evaluation_provenance = Path("data/query_c4_host_holdout/provenance.json")
    eval_hosts |= {r["canonical_hostname"] for r in read(evaluation_provenance)}
    partition = read(past)["windows"]
    windows = {part: [r for domain in DOMAINS for r in sorted((v for v in offered if v["domain"] == domain and
                         v.get("host") not in eval_hosts and len(v["ids"]) == 257), key=data_order)[:12]]
               for part, offered in partition.items()}
    if any(len(v) != 24 for v in windows.values()) or {r["source_sha256"] for r in windows["fit"]} & {
            r["source_sha256"] for r in windows["check"]}:
        raise ValueError("Need two distinct frozen official TRAIN pools with 12 books and 12 hosts each")
    refs = (Path(__file__), Path(native.__file__), past, original.RECEIPT, original.LOCK,
            original.REPORT / "quality.json", original.REPORT / "extended/decision.json",
            original.REPORT / "extended/protocol.json", original.REPORT / "original_utility/quality_gate.csv",
            original.REPORT / "original_utility/protocol.json", evaluation_provenance)
    lock = {"source_sha256": {str(p): digest(p) for p in refs}, "parent_physical_files": hashes, "parent_parameters": SOURCE_PARAMS,
            "windows": windows, "depths_zero_based": list(DEPTHS), "layer_packet_dimensions": PACKET,
            "per_head_cap": HEAD_CAP, "donors_per_affected_head": DONORS, "group_doses": list(GROUPS),
            "new_dense_teacher_forwards": 0, "new_training_corpus_scan": 0, "fit_archive_bounds": list(FIT_GATES),
            "fresh_archive_bounds": list(CHECK_GATES),
            "rule": "Capture actual BF16 attended value streams entering O. Score per-document peak and mean relative "
                    "contribution with the post-attention gain-weighted O column norm, median-balancing both domains. "
                    "For each packet compare direct coordinate deletion and native attended-feature donor ridge, folded "
                    "only into matching O columns with a per-column 10% maximum Frobenius step. Capture one true model "
                    "trajectory for each individual arm on FIT, then test actual combined models for the best 4/8 layer "
                    "sets. Freeze exactly one passing whole-model FIT candidate before any CHECK forward.",
            "official_gate": "All three native original C4 teacher upper bounds <=2%, followed by original PG19 "
                             "and six native Wiki-40B bounds <=2% and the original full utility gate."}
    if path.exists() and read(path) != lock:
        raise ValueError("Native V/O protocol changed")
    if not path.exists():
        save(path, lock)
    return lock


def install(model, weights, layouts, choices, scope):
    for layer, variant in choices.items():
        attention = model.model.layers[layer].self_attn
        v, o = SlimValue(layouts[layer]), SlimAnswer(layouts[layer])
        for new, old, w in zip((v, o), (attention.v_proj, attention.o_proj), weights[layer][variant], strict=True):
            new.weight = nn.Parameter(w, requires_grad=False)
            new.keep = new.keep.to(old.weight.device)
        scope.enter_context(patch.multiple(attention, v_proj=v.eval(), o_proj=o.eval()))


@contextmanager
def replaced(model, weights, layouts, choices):
    with ExitStack() as scope:
        install(model, weights, layouts, choices, scope)
        yield


def language(model, window):
    home = model.get_input_embeddings().weight.device
    ids = torch.tensor([window["ids"]], device=home)
    n = ids.shape[-1] - 1
    logits = model(input_ids=ids[:, :-1].contiguous(), use_cache=False).logits[:, n // 2:].float()
    targets = ids[:, n // 2 + 1:].unsqueeze(-1)
    return logits.log_softmax(-1), targets


def baseline(model, windows, capture):
    rows, observations = {}, {k: {} for k in DEPTHS}
    running = None

    def record(depth, arguments, output):
        values = arguments[0][0, arguments[0].shape[1] // 2:].detach().reshape(-1, HEADS, SIZE)
        actual = output[0, output.shape[1] // 2:].detach()
        observations[depth][running["id"]] = (running["domain"], values, actual)

    with ExitStack() as scope:
        if capture:
            for depth in DEPTHS:
                projection = model.model.layers[depth].self_attn.o_proj
                scope.callback(projection.register_forward_hook(lambda _, args, out, d=depth: record(d, args, out)).remove)
        for running in windows:
            gold, targets = language(model, running)
            rows[running["id"]] = (gold, gold.exp(), gold.gather(-1, targets))
    return rows, observations


def packet(layer, observations):
    attn = layer.self_attn
    gamma = layer.post_attention_layernorm.weight.detach().float()
    v, o = attn.v_proj.weight.detach(), attn.o_proj.weight.detach()
    norm = (o.float() * gamma[:, None]).square().sum(0).reshape(HEADS, SIZE)
    docs = {d: [] for d in DOMAINS}
    scaled = []
    for domain, head_values, output in observations.values():
        y = output.float() * gamma
        scaled_values = head_values.float() * y.square().sum(-1).clamp_min(1e-8).rsqrt()[:, None, None]
        power = scaled_values.square()
        docs[domain].append((power.mean(0) + power.amax(0)) * norm)
        scaled.append(scaled_values)
    worst = [torch.stack(docs[d]).amax(0) for d in DOMAINS]
    score = torch.stack([x / x.median().clamp_min(1e-12) for x in worst]).amax(0)
    eligible = (score.argsort(dim=-1, stable=True)[:, :HEAD_CAP] + torch.arange(HEADS, device=v.device)[:, None] * SIZE).flatten()
    chosen = eligible[score.flatten()[eligible].argsort(stable=True)[:PACKET]].sort().values
    universe = torch.arange(HIDDEN, device=chosen.device)
    keep = universe[~torch.isin(universe, chosen)]
    direct = o[:, keep].contiguous()
    new = direct.clone()
    features = torch.cat(scaled, dim=0)
    evidence = []
    for head in range(HEADS):
        idx = chosen[chosen.div(SIZE, rounding_mode="floor")==head] % SIZE
        if not idx.numel():
            continue
        source = features[:, head]
        replacement = torch.arange(SIZE, device=v.device)
        available = replacement[~torch.isin(replacement, idx)]
        active, removed = source[:, available], source[:, idx]
        correlation = ((active.T @ removed).square() / (active.square().sum(0)[:, None].clamp_min(1e-12) *
                        removed.square().sum(0)[None].clamp_min(1e-12))).mean(-1)
        selectors = correlation.argsort(descending=True, stable=True)[:DONORS]
        donors = active[:, selectors]
        system = donors.T @ donors
        system.diagonal().add_(0.05 * system.diagonal().mean().clamp_min(1e-8))
        weights = torch.linalg.solve(system, donors.T @ removed)
        live = available[selectors] + head * SIZE
        offsets = torch.searchsorted(keep, live)
        correction = o[:, idx + head * SIZE].float() @ weights.T
        scale = (0.1 * direct[:, offsets].float().norm(dim=0) / correction.norm(dim=0).clamp_min(1e-8)).clamp_max(1)
        new[:, offsets] = (direct[:, offsets].float() + correction * scale).bfloat16()
        evidence.append({"head": head, "removed": idx.tolist(), "donors": (live-head * SIZE).tolist(),
                         "max_relative_bf16_correction": float(((new[:, offsets].float()-direct[:, offsets].float()).norm(dim=0) /
                                                               direct[:, offsets].float().norm(dim=0)).max())})
    values = v[keep].contiguous()
    return keep.tolist(), {"direct": (values, direct), "ridge_fold": (values, new)}, evidence


def measure(model, windows, parent, packets, layouts, choices):
    docs = {}
    with replaced(model, packets, layouts, choices):
        for row in windows:
            key = row["id"]
            gold, targets = language(model, row)
            old, probability, prior = parent[key]
            docs[key] = {"domain": row["domain"], "tokens": targets.numel(),
                         "nll_delta_nats": float((prior-gold.gather(-1, targets)).double().mean()),
                         "kl_nats": float((probability*(old-gold)).sum(-1, dtype=torch.float64).mean())}
    return docs


def summaries(metrics, gates):
    value = {}
    for role, docs in metrics.items():
        districts = {}
        for dom in DOMAINS:
            items = [d for d in docs.values() if d["domain"] == dom]
            raw = torch.tensor([v["nll_delta_nats"] for v in items], dtype=torch.float64)
            districts[dom] = {"mean_nll": float(raw.mean()), "worst_document_nll": float(raw.max()),
                              "mean_kl": sum(x["kl_nats"] for x in items) / len(items),
                              "risk_se": float(raw.mean()+raw.std()/len(items)**0.5)}
        passes = all(r["mean_nll"] <= gates[0] and r["worst_document_nll"] <= gates[1] and r["mean_kl"] <= gates[2]
                     for r in districts.values())
        value[role] = {"domains": districts, "passed": passes, "documents": docs}
    return value


def priority(value):
    pg, c4 = (value["domains"][k] for k in DOMAINS)
    return (not value["passed"], max(pg["risk_se"], c4["risk_se"]), max(pg["worst_document_nll"], c4["worst_document_nll"]),
            pg["mean_kl"] + c4["mean_kl"])


@torch.inference_mode()
def choose(plan, device):
    model = load_paired_parent_vocab(PARENT, device)
    fit, check = (plan["windows"][key] for key in ("fit", "check"))
    shapes, packets, profile, independent, measures = {}, {}, {}, {}, {}
    with olmo_layer_rope(model):
        reference, snapshots = baseline(model, fit, True)
        for depth in DEPTHS:
            shapes[depth], packets[depth], profile[depth] = packet(model.model.layers[depth], snapshots.pop(depth))
            scores = {variant: measure(model, fit, reference, packets, shapes, {depth: variant}) for variant in ("direct", "ridge_fold")}
            measures[depth] = summaries(scores, FIT_GATES)
            mode = min(measures[depth], key=lambda v: (priority(measures[depth][v]), v != "direct"))
            independent[depth] = (mode, measures[depth][mode])
            print("Native singleton", depth, mode, independent[depth][1]["domains"], flush=True)
        ranked = sorted(DEPTHS, key=lambda d: (priority(independent[d][1]), d))
        combos = {str(n): {d: independent[d][0] for d in ranked[:n]} for n in GROUPS}
        native_multi = summaries({k: measure(model, fit, reference, packets, shapes, combo) for k, combo in combos.items()}, FIT_GATES)
        eligible = [k for k, v in native_multi.items() if v["passed"]]
        winner = max(eligible, key=int, default=None)
        locked = {"protocol_sha256": digest(REPORT / "protocol.json"), "winner": winner,
                  "choices": None if winner is None else {str(k): v for k, v in combos[winner].items()},
                  "keep": {str(k): v for k, v in shapes.items()}, "native_single_layer": {str(k): v for k, v in measures.items()},
                  "native_joint_fit": native_multi, "ridge_profiles": {str(k): v for k, v in profile.items()}}
        save(REPORT / "fit_selection.json", locked)
        print("Frozen native joint V/O FIT", winner, {k: t["domains"] for k, t in native_multi.items()}, flush=True)
        if winner is None:
            save(REPORT / "outcome.json", {"fit_selected": False, "train_archive_pass": False, "finished": True})
            return None
        del reference, snapshots
        ref_check, _ = baseline(model, check, False)
        selected = combos[winner]
        scores = summaries({"candidate": measure(model, check, ref_check, packets, shapes, selected)}, CHECK_GATES)["candidate"]
    save(REPORT / "archive_check.json", scores | {"fit_selection_sha256": digest(REPORT / "fit_selection.json")})
    print("Fresh native V/O TRAIN gate", scores["passed"], scores["domains"], flush=True)
    tensors = {}
    for d, variant in selected.items():
        for attr, w in zip(("v_proj", "o_proj"), packets[d][variant], strict=True):
            tensors[f"model.layers.{d}.self_attn.{attr}.weight"] = w.cpu().contiguous()
    del model, packets, ref_check
    gc.collect()
    torch.cuda.empty_cache()
    return locked, tensors


def export(locked, tensors):
    folder = OUT
    if folder.exists():
        raise FileExistsError("Need a fresh physical directory for the frozen arm")
    partial = folder.with_name(folder.name + ".partial")
    partial.mkdir(exist_ok=False)
    original = load_file(PARENT / "model.safetensors")
    result = original | tensors
    subset = {k: locked["keep"][k] for k in locked["choices"]}
    save_file(result, partial / "model.safetensors")
    receipt = read(PARENT / "mapping.json")
    count = sum(v.numel() for v in result.values())
    saved = len(subset) * PACKET * 2 * HIDDEN
    if receipt["effective_parameters"] - saved != SOURCE_PARAMS - saved:
        raise ValueError("Unexpected qualified parent physical budget")
    save(partial / "mapping.json", receipt | {"parameters": count, "effective_parameters": SOURCE_PARAMS-saved, MAPPING: subset})
    for path in PARENT.iterdir():
        if path.is_file() and path.name not in ("mapping.json", "model.safetensors"):
            (partial / path.name).hardlink_to(path)
    partial.rename(folder)
    write = {"path": str(folder), "parameters": SOURCE_PARAMS-saved, "parameters_removed": saved,
             "rewritten_tensors": sorted(tensors), "layers": locked["choices"],
             "protocol_sha256": digest(REPORT / "protocol.json"), "archive_check_sha256": digest(REPORT / "archive_check.json"),
             "sha256": {p.name: digest(p) for p in folder.iterdir() if p.is_file()}}
    save(REPORT / "construction.json", write)
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as reader:
        if any(not torch.equal(reader.get_tensor(k).view(torch.int16), v.view(torch.int16)) for k, v in result.items()):
            raise ValueError("Reopened BF16 physical weights differ")
        for depth, keep in subset.items():
            dest = f"model.layers.{depth}.self_attn.v_proj.weight"
            if not torch.equal(original[dest][keep].view(torch.int16), reader.get_tensor(dest).view(torch.int16)):
                raise ValueError("Surviving V coordinate weights changed")
    save(REPORT / "physical_audit.json", {"parameters": SOURCE_PARAMS-saved, "physically_removed_parameters": saved,
            "reduced_value_coordinates": len(subset) * PACKET, "retained_source_value_bits_equal": True,
            "other_body_tensors_bit_equal": len(original)-len(tensors), "checkpoint_sha256": digest(REPORT / "construction.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=4)
    opt = parser.parse_args()
    device = torch.device("cuda", opt.device)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    with ExitStack() as scope:
        for path in (WORK / "run.lock", archive.base.ROOT.parent / f"cuda{opt.device}.lease"):
            lock = scope.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = freeze()
        for n, h in protocol["parent_physical_files"].items():
            original.source.verify(PARENT / n, h)
        if (REPORT / "outcome.json").exists() or (REPORT / "physical_audit.json").exists():
            return
        solution = choose(protocol, device)
        if solution is not None:
            export(*solution)
            checked = read(REPORT / "archive_check.json")
            if not checked["passed"]:
                save(REPORT / "outcome.json", {"fit_selected": True, "train_archive_pass": False, "finished": True})


if __name__ == "__main__":
    main()
