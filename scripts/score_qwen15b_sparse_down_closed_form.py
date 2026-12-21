"""Refit retained Qwen BF16 down weights at a frozen sparse-tile budget."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import gzip
from hashlib import sha256 as digest
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import score_qwen15b_sparse_down_tiles as sparse
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value

REPORT = sparse.REPORT.with_name("qwen15b_rank128_sparse_down_closed_form")
WORK = sparse.WORK.with_name(REPORT.name)
ARM = "sparse_down_closed_form"
TARGET = WORK / ARM
DEVICE = "cuda:1"
RIDGE = 0.10
FIT_TAIL = 64
ROW_BATCH = 96
VALUES, READOUT = sparse.VALUES, sparse.READOUT
read = sparse.read
C4 = (
    Path("/tmp/dry_disutil_20261218/qwen15b_anchor_ffn/c4_validation_shard04.gz"),
    Path("/tmp/dry_disutil_20261218/qwen15b_fold_ffn/c4_validation_shard05.gz"),
)


def prior_registry(fit):
    from urllib.parse import urlsplit

    ids, fingerprints, hosts, words = set(), set(), set(), set()
    used_paths = []
    for parent in sorted(sparse.REPORT.parent.glob("qwen15b*")):
        if parent == REPORT:
            continue
        for path in sorted((*parent.rglob("protocol.json"), *parent.rglob("plan.json"))):
            previous = len(ids), len(fingerprints), len(hosts), len(words)
            stack = [read(path)]
            while stack:
                row = stack.pop()
                if isinstance(row, list):
                    stack.extend(x for x in row if isinstance(x, (list, dict)))
                    continue
                if not isinstance(row, dict):
                    continue
                identifier = row.get("id")
                if isinstance(identifier, str):
                    ids.add(identifier)
                for key in ("normalized_prefix_sha256", "source_text_sha256", "text_sha256"):
                    if isinstance(row.get(key), str):
                        fingerprints.add(row[key])
                host = row.get("host")
                if not host and isinstance(row.get("url"), str):
                    host = urlsplit(row["url"]).hostname
                if isinstance(host, str):
                    hosts.add(host.lower().removeprefix("www."))
                for key in ("input_ids", "ids"):
                    tokens = row.get(key)
                    if isinstance(tokens, list) and tokens and isinstance(tokens[0], int):
                        words.update(VALUES.shingles(tokens))
                stack.extend(x for x in row.values() if isinstance(x, (dict, list)))
            if previous != (len(ids), len(fingerprints), len(hosts), len(words)):
                used_paths.append(path)
    for groups in fit.values():
        for docs in groups.values():
            for x in docs:
                words.update(VALUES.shingles(x))
    return (ids, fingerprints, hosts, words), used_paths


def new_cohort(tokenizer, registered):
    from urllib.parse import urlsplit

    (ids, texts, hosts, shingles), prior = prior_registry(registered)
    history_counts = {"ids": len(ids), "hashes": len(texts), "hosts": len(hosts), "shingles": len(shingles)}
    sources = {**VALUES.SOURCES, "web": C4}
    fresh = {}
    for domain, paths in sources.items():
        fresh[domain] = []
        for shard, path in enumerate(paths):
            if path.suffix == ".gz":
                with gzip.open(path, "rt", encoding="utf8") as file:
                    rows = [json.loads(line) | {"id": f"c4-val-{shard + 4}-{i:06d}"} for i, line in enumerate(file)]
            else:
                with path.open() as file:
                    rows = [json.loads(line) for line in file]
            quota = 12 if domain == "web" else 4 - len(fresh[domain])
            salt = f"qwen15b/sparse-closed-form/blind/{domain}/{path.name}/"
            count = 0
            for row in sorted(rows, key=lambda r: digest((salt + r["id"]).encode()).digest()):
                if count == quota:
                    break
                text = row["text"]
                ident = row["id"]
                marks = {digest(text.encode()).hexdigest(), digest(text.strip().encode()).hexdigest(),
                         digest(VALUES.text_key(text).encode()).hexdigest()}
                site = row.get("host") or urlsplit(row.get("url", "")).hostname
                if site:
                    site = site.lower().removeprefix("www.")
                if ident in ids or marks & texts or site in hosts:
                    continue
                token_ids = tokenizer.encode(text, add_special_tokens=False).ids[:256]
                sh = VALUES.shingles(token_ids)
                if len(token_ids) < 256 or sh & shingles:
                    continue
                fresh[domain].append({"id": ident, "host": site, "input_ids": token_ids,
                                      "source_text_sha256": digest(text.strip().encode()).hexdigest(),
                                      "normalized_prefix_sha256": digest(VALUES.text_key(text).encode()).hexdigest(),
                                      "source": str(path)})
                ids.add(ident)
                if site:
                    hosts.add(site)
                texts.update(marks)
                shingles.update(sh)
                count += 1
            if domain == "web" and count != quota:
                raise ValueError(f"Unseen C4 availability {path}: {count}/{quota}")
        needed = 24 if domain == "web" else 4
        if len(fresh[domain]) != needed:
            raise ValueError(f"Independent domain {domain} has {len(fresh[domain])}/{needed} documents")
    return fresh, history_counts, [*prior, *(p for paths in sources.values() for p in paths)]


def freeze():
    _, registered, _, counts = sparse.DEPTH.prior.calibration.inputs()
    receipt = REPORT / "plan.json"
    if receipt.exists():
        protocol = read(receipt)
        for path, mark in protocol["source_sha256"].items():
            if sha256(Path(path)) != mark:
                raise ValueError(f"Locked input changed: {path}")
        return protocol, registered
    previous = read(sparse.REPORT / "plan.json")
    original = read(sparse.REPORT / "construction.json")
    if previous["parameters"] != original["parameters"] or counts["fit"] != 3584:
        raise ValueError("Unchanged prior control and registered FIT required")
    if any([{"input_ids": ids} for ids in by_role["fit"]] != previous["data"]["fit"][domain]
           for domain, by_role in registered.items()):
        raise ValueError("Registered FIT input IDs differ from fixed mask receipt")
    source = Path(previous["start"]["path"])
    fresh, excluded, refs = new_cohort(Tokenizer.from_file(str(source / "tokenizer.json")), registered)
    paths = {Path(__file__), Path(sparse.__file__), Path(READOUT.__file__),
             Path(sparse.DEPTH.prior.calibration.__file__), sparse.REPORT / "plan.json",
             sparse.REPORT / "construction.json", sparse.REPORT / "fit_schedule.json",
             Path(original["path"]) / sparse.INDICES,
             sparse.OLD.EXCHANGE.REPORT / "construction.json", *refs}
    protocol = {
        **{k: previous[k] for k in ("start", "teacher", "teacher_parameters", "parameters",
                                   "equal_attention35_BF16_payload_budget")},
        "data": {"fit": previous["data"]["fit"], "blind": fresh},
        "original_sparse_control": original,
        "source_sha256": {str(p): sha256(p) for p in sorted(paths)},
        "previous_qwen_registry": excluded,
        "fit_unique_input_tokens": counts["fit"], "fit_positions_within_each_paired_state": counts["fit"] - 10 * FIT_TAIL,
        "fit_tail_diagnostic_positions_per_state": 10 * FIT_TAIL,
        "same_fixed_removed_tiles": sparse.REMOVED, "ridge_over_mean_kernel_diag": RIDGE,
        "method": "Capture real SwiGLU inputs on the qualified parent and the physically sparse old endpoint. "
                  "Domain-balanced and document-balanced first segments, with both states weighted equally. "
                  "Per output row minimize residual of the weight contributions removed by the fixed tiles, "
                  "plus isotropic ridge on the retained coordinates. Invert the common regularized dual "
                  "Gram with Cholesky, enforce the row's physically missing coordinates in a finite "
                  "Woodbury downdate. Round one fitted delta into the same saved BF16 entries, no rows "
                  "or tiles reselected. Last 64 positions of each captured sequence are local diagnostics.",
        "gates": "Fresh seven-domain blind and original short probe both retain per-domain NLL 0.005, "
                 "macro 0.002 and full 151936-way KL 0.003. Only a pass opens original downstream qualification.",
    }
    save(receipt, protocol)
    return protocol, registered


@torch.inference_mode()
def capture(model, registered):
    activations = {i: {} for i in sparse.LAYERS}
    name = None
    with ExitStack() as stack:
        def record(i):
            def hook(_, inputs):
                activations[i][name] = inputs[0][0].detach().contiguous()
            return hook

        for i in sparse.LAYERS:
            stack.enter_context(model.model.layers[i].mlp.down_proj.register_forward_pre_hook(record(i)))
        for domain, roles in registered.items():
            for j, ids in enumerate(roles["fit"]):
                name = domain, j
                model.model(input_ids=torch.tensor([ids], device=DEVICE), use_cache=False)
    return activations


def missing_columns(weight, tiles):
    nrows, width = weight.shape
    within = torch.arange(sparse.TILE, device=tiles.device)
    physical = (tiles[:, None] * sparse.TILE + within).flatten()
    row, column = physical // width, physical % width
    step = torch.bincount(row, minlength=nrows)
    largest = int(step.max())
    positions = torch.arange(len(physical), device=tiles.device) - (step.cumsum(0) - step)[row]
    local = torch.full((nrows, largest), -1, dtype=torch.long, device=tiles.device)
    local[row, positions] = column
    return local.clamp_min(0), local.ge(0)


def fit_design(activations):
    clips = []
    for states in activations:
        domain_sizes = Counter(d for d, _ in states)
        for (domain, document), x in states.items():
            train = x[:-FIT_TAIL].float()
            scale = (len(train) * domain_sizes[domain] * len(domain_sizes) * len(activations)) ** -0.5
            clips.append(train * scale)
    return torch.cat(clips)


@torch.inference_mode()
def reconstruct(weight, tiles, states):
    zeros, _ = sparse.materialize(weight, tiles)
    x = fit_design(states)
    missing = weight.float() - zeros.float()
    target = x @ missing.T
    gram = x @ x.T
    lam = gram.diagonal().mean() * RIDGE
    gram.diagonal().add_(lam)
    chol = torch.linalg.cholesky(gram)
    u = torch.linalg.solve_triangular(chol, x, upper=False)
    v = torch.linalg.solve_triangular(chol, target, upper=False).T.contiguous()
    indices, valid = missing_columns(weight, tiles)
    identity = torch.eye(indices.shape[1], device=indices.device)
    pred = []
    minimum = 1.0
    for row_start in range(0, weight.shape[0], ROW_BATCH):
        cols = indices[row_start:row_start + ROW_BATCH]
        mask = valid[row_start:row_start + ROW_BATCH]
        vr = v[row_start:row_start + ROW_BATCH, :, None]
        ur = u[:, cols].permute(1, 0, 2).contiguous()
        ur *= mask[:, None, :]
        inner = ur.mT @ vr
        small_chol = torch.linalg.cholesky(identity - ur.mT @ ur)
        minimum = min(minimum, float(small_chol.diagonal(dim1=-2, dim2=-1).min()))
        adjust = ur @ torch.cholesky_solve(inner, small_chol)
        pred.append((vr + adjust).squeeze(-1))
    delta = torch.cat(pred) @ u
    row, offsets = torch.where(valid)
    delta[row, indices[row, offsets]] = 0
    repaired = (zeros.float() + delta).to(torch.bfloat16)
    repaired[row, indices[row, offsets]] = 0
    if not torch.isfinite(repaired).all():
        raise ValueError("Nonfinite BF16 closed-form repair")
    _, packed = sparse.materialize(repaired, tiles)
    errors = {}
    for s, records in zip(("qualified_state", "sparse_state"), states, strict=True):
        for (domain, document), h in records.items():
            actual = F.linear(h, weight).float()
            prior = F.linear(h, zeros).float() - actual
            new = F.linear(h, repaired).float() - actual
            errors[f"{s}/{domain}/{document}"] = {
                "fit_mse": [float(z[:-FIT_TAIL].square().mean()) for z in (prior, new)],
                "tail64_mse": [float(z[-FIT_TAIL:].square().mean()) for z in (prior, new)],
            }
    witness = {
        "ridge": float(lam), "downdate_minimum_cholesky_diagonal": minimum,
        "coefficient_relative_rms": float((repaired.float() - zeros.float()).norm() / weight.float().norm()),
        "changed_surviving_coefficients": int((repaired != zeros).sum()),
        "max_deleted_absolute": float(repaired[row, indices[row, offsets]].abs().max()),
        "per_training_context": errors,
    }
    return repaired, packed, witness


def native(device):
    with patch.object(sparse, "REPORT", REPORT):
        return sparse.native(device)


@torch.inference_mode()
def run(plan, registered):
    started = monotonic()
    parent = load_qwen_rank128_compact_value(plan["start"]["path"], DEVICE, sparse.SOURCE.STATE)
    old_sparse = sparse.native(DEVICE)
    parent_states, sparse_states = capture(parent, registered), capture(old_sparse, registered)
    print("Finished both actual FIT-state passes", monotonic() - started, flush=True)
    tile_path = Path(plan["original_sparse_control"]["path"]) / sparse.INDICES
    fixed = {int(key): tensor.long() for key, tensor in load_file(tile_path, device=DEVICE).items()}
    dense, packed, stats = {}, {}, {}
    for i in sparse.LAYERS:
        target = parent.model.layers[i].mlp.down_proj.weight
        dense[i], packed[i], stats[str(i + 1)] = reconstruct(target, fixed[i], (parent_states[i], sparse_states[i]))
        print("Closed-form output", i + 1, stats[str(i + 1)]["coefficient_relative_rms"],
              stats[str(i + 1)]["downdate_minimum_cholesky_diagonal"], flush=True)
    del parent_states, sparse_states
    save(REPORT / "fit_schedule.json", {"plan_sha256": sha256(REPORT / "plan.json"), "layers": stats,
                                       "construction_without_save_seconds": monotonic() - started})
    with patch.multiple(sparse, REPORT=REPORT, TARGET=TARGET):
        sparse.export(plan, fixed, packed)
    student = native(DEVICE)
    for i, W in dense.items():
        layer = student.model.layers[i].mlp
        if not layer.down_proj.materialize().view(torch.int16).equal(W.view(torch.int16)):
            raise ValueError("Stored BF16 repair differs from same-shape witness")
        parent.model.layers[i].mlp.down_proj.weight = nn.Parameter(W, requires_grad=False)
    ids = torch.tensor([registered["web"]["fit"][0][:64]], device=DEVICE)
    a, b = parent(input_ids=ids, use_cache=True), student(input_ids=ids, use_cache=True)
    if (not a.logits.view(torch.int16).equal(b.logits.view(torch.int16))
            or not all(x.view(torch.int16).equal(y.view(torch.int16))
                       for m,n in zip(a.past_key_values.layers,b.past_key_values.layers,strict=True)
                       for x,y in ((m.keys,n.keys),(m.values,n.values)))
            or b.logits.shape[-1] != 151936):
        raise ValueError("Native reloaded logits or KV differ from dense BF16 repaired witness")
    greedy = student.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False)
    if greedy.shape != (1,72):
        raise ValueError("Native fixed package did not generate eight greedy steps")
    receipt = read(REPORT / "construction.json")
    if receipt["parameters"] != plan["original_sparse_control"]["parameters"]:
        raise ValueError("Matched physical parameter budget changed")
    if sha256(TARGET / sparse.INDICES) != sha256(tile_path):
        stored = load_file(TARGET / sparse.INDICES)
        if not all(x.equal(stored[str(i)].long().to(DEVICE)) for i, x in fixed.items()):
            raise ValueError("The exported removal geometry changed")
    save(REPORT / "generation_probe.json", {"full_logits_bitwise": True, "kv_bitwise": True,
                                            "greedy_tail_ids": greedy[0, -8:].tolist(),
                                            "actual_logit_shape": list(b.logits.shape),
                                            "parameters": receipt["parameters"]})
    del parent, dense, packed, a, b
    score(plan, registered, student, old_sparse)


@torch.inference_mode()
def score(plan, registered, student=None, old_sparse=None):
    if student is None:
        student = native(DEVICE)
    if old_sparse is None:
        old_sparse = sparse.native(DEVICE)
    teacher = sparse.OLD.EXCHANGE.QUALIFIED.native(DEVICE)
    anchor = load_qwen_rank128_compact_value(plan["start"]["path"], DEVICE, sparse.SOURCE.STATE)
    models = {"qualified_3p1762": anchor, "prior_sparse_same_mask": old_sparse, "repaired_same_mask": student}
    panels = {"new_blind": VALUES.sequence_inputs(plan["data"]["blind"]),
              "original_probe": {(domain, j + 1): ids for domain, roles in registered.items()
                                 for j, ids in enumerate(roles["probe"])}}
    outcome = {}
    for panel, inputs in panels.items():
        ref = READOUT.run_reference(teacher, inputs, DEVICE)
        raw = {role: READOUT.measure(net, role, DEVICE, inputs, ref) for role, net in models.items()}
        del ref
        domains = VALUES.by_domain(inputs, raw)
        gate = {role: VALUES.verdict({d: {"constrained": r[role]} for d,r in domains.items()}) for role in models}
        raw_path = REPORT / f"{panel}_per_position.csv"
        sparse.SOURCE.DEPTH.prior.csv_save(raw_path, [x for rows in raw.values() for x in rows])
        outcome[panel] = {"native_probe_each_domain": domains, "gates": gate, "raw_sha256": sha256(raw_path)}
        print("Real held-out full-softmax", panel, gate, flush=True)
    correct = all(rows["gates"]["repaired_same_mask"]["passed"] for rows in outcome.values())
    save(REPORT / "static_rank_transfer.json", {"native_probes": outcome, "admitted_for_natural_qualification": correct,
                                                "admitted_for_export": correct,
                                                "native_reloaded_physical_parameters": plan["parameters"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "score", "fresh", "utility"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    with (REPORT / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, registered = freeze()
        if args.action == "run":
            run(plan, registered)
        elif args.action == "score":
            score(plan, registered)
        elif args.action != "freeze":
            with patch.multiple(sparse.SOURCE, REPORT=REPORT, WORK=WORK,
                                OUT=REPORT / "fresh_capacity_screen", STRICT=REPORT / "strict_prior_natural",
                                ARM=ARM, native=native, DEV=DEVICE):
                sparse.SOURCE.continue_gate(args.action)


if __name__ == "__main__":
    main()
