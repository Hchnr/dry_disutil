"""Prospectively confirm the same final-FFN mask with a direct, uncompensated cut."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

import olmo32b_last_ffn_archive_fold as folded
from olmo32b_rank128_c4_low_data import REPORT as LOWER, SOURCE as C4_SOURCE
from audit_olmo32b_rank_role_exchange import exact

base, shared, first, anchors, prior = folded.base, folded.shared, folded.first, folded.anchors, folded.prior
packed, archive = folded.packed, folded.archive
PARENT, PARENT_REPORT, MANIFEST = folded.PARENT, folded.PARENT_REPORT, folded.MANIFEST
REPORT = folded.REPORT.with_name("last_ffn_archive_direct64")
OUT = folded.OUT.with_name(REPORT.name)
ROLE = "rank128_last_ffn_direct64"
TARGET, DEPTH, DROP = folded.TARGET, folded.DEPTH, folded.DROP
C4_COUNT = 8
SALT = "olmo32b-last-ffn-direct64-independent-c4-train-v1"
NLL_LIMIT, DOC_LIMIT, KL_LIMIT = 0.0001, 0.001, 0.00003


def freeze(devices):
    source = folded.REPORT / "archive_check.json"
    folded_lock = folded.REPORT / "protocol.json"
    old = base.read(folded_lock)
    witness = base.read(source)
    outcome = base.read(folded.REPORT / "outcome.json")
    if (outcome != {"archive_check_pass": False, "selected": None, "independent_pass": False,
                    "original_utility": None, "finished": True} or
            witness["protocol_sha256"] != shared.sha256(folded_lock) or
            len(witness["drop"]) != DROP):
        raise ValueError("This sequential candidate requires the independently rejected matched folded arm")
    for domain in witness["per_domain"].values():
        if (domain["direct"]["native_full_vocab_kl_nats"] >= domain["folded"]["native_full_vocab_kl_nats"] or
                domain["direct"]["native_gold_nll_delta_nats"] > 0):
            raise ValueError("The previous matched direct-cut data did not support this independent probe")
    actual = LOWER / "natural_fit_windows.json"
    used = base.read(actual)
    already = {document["document"] for document in used}
    old_ids = {doc["id"] for windows in old["windows"].values() for doc in windows if doc["domain"] == "c4_train"}
    old_hosts = {doc["host"] for windows in old["windows"].values() for doc in windows if doc["domain"] == "c4_train"}
    already |= old_ids
    hosts = old_hosts | {doc["host"] for doc in used}
    hashes = {doc["normalized_document_sha256"] for doc in used}
    data = []
    key = lambda w: hashlib.sha256(f"{SALT}/{w['document']}/{w['position']}".encode()).digest()
    for row in sorted(base.read(C4_SOURCE), key=key):
        if (row["document"] in already or row["host"] in hosts or
                row["normalized_document_sha256"] in hashes or len(row["ids"]) != 64):
            continue
        if not row["document"].startswith("official-c4-en-train-00000/"):
            raise ValueError("Expected archived C4 train rows")
        data.append({"domain": "c4_train", "id": row["document"], "host": row["host"],
                     "source_sha256": row["normalized_document_sha256"], "offset": row["position"] - 64,
                     "ids": [*row["ids"], row["target"]]})
        already.add(row["document"])
        hosts.add(row["host"])
        hashes.add(row["normalized_document_sha256"])
        if len(data) == C4_COUNT:
            break
    pg = base.read(archive.PG_ARCHIVE)["training"]["books"]
    for row in pg:
        offset = 512
        ids = row["ids"][offset:offset+folded.PREFIX+1]
        if len(ids) != folded.PREFIX+1:
            raise ValueError("The independent PG train offset lacks a full prefix")
        data.append({"domain": "pg19_train", "id": row["id"], "offset": offset,
                     "source_sha256": row["source_sha256"], "ids": ids})
    if len(data) != C4_COUNT+2:
        raise ValueError("Insufficient independent prior archive windows")
    routes = [Path(__file__), Path(folded.__file__), Path(packed.__file__),
              folded.REPORT / "outcome.json", folded_lock, source, actual,
              C4_SOURCE, archive.PG_ARCHIVE, PARENT / MANIFEST, PARENT / first.INDEX, PARENT / "overlay.json"]
    plan = {"sources_sha256": {str(p): shared.sha256(p) for p in routes},
            "devices": list(map(str, devices)), "parent": str(PARENT), "drop": witness["drop"],
            "physical_parameters": TARGET, "saved_parameters": folded.SAVE, "new_corpus_scans": 0,
            "windows": data, "total_model_input_positions": sum(len(r["ids"])-1 for r in data),
            "selection": "Exactly the previous direct-control mask. The folded arm remains closed. "
                         "Select eight untouched official C4 train archive prefixes from distinct documents and hosts "
                         "excluded from current parent natural-input fit and prior compensation windows, using only fixed "
                         "hash order. PG reuses the two training books at held, non-overlapping offset 512. "
                         "No further fitting, channel selection or dose search.",
            "gate": "Compare against frozen exact-packed parent on prospective train windows. Require each domain "
                    "mean gold NLL drift <= 0.0001 nat, each document drift <= 0.001 nat and each domain mean "
                    "full-vocab KL <=0.00003 nat. Only then run original three developer panels once and proceed "
                    "to three original independent windows plus original utility if admitted."}
    path = REPORT / "protocol.json"
    if path.exists():
        if base.read(path) != plan:
            raise ValueError("The independent direct-cut protocol changed")
    else:
        shared.save(path, plan)
    return plan


def assess(model, records, changes):
    layer = model.model.layers[DEPTH]
    norm = model.model.norm
    primary = model.get_input_embeddings().weight.device
    result = {}
    for key, row in records.items():
        x = row["incoming"]
        original = norm((x + layer.post_feedforward_layernorm(row["down"])).to(primary))
        if not exact(original, row["state"]):
            raise ValueError("Original native terminal boundary cannot be reproduced exactly")
        h = layer.mlp.act_fn(F.linear(x, changes["gate_proj"])) * F.linear(x, changes["up_proj"])
        thinned = F.linear(h, changes["down_proj"])
        changed = norm((x + layer.post_feedforward_layernorm(thinned)).to(primary))
        p = model.lm_head(original).float().log_softmax(-1)
        q = model.lm_head(changed).float().log_softmax(-1)
        actual = q.gather(-1, row["target"][..., None])
        prior_prob = p.gather(-1, row["target"][..., None])
        result[key] = {"domain": row["domain"], "nll_delta_nats": float((prior_prob - actual).double().mean()),
                       "full_vocab_kl_nats": float((p.exp() * (p - q)).sum(-1, dtype=torch.float64).mean().clamp_min(0)),
                       "hidden_mse": float((original.float() - changed.float()).square().mean())}
    domains = {}
    for domain in ("pg19_train", "c4_train"):
        members = [v for v in result.values() if v["domain"] == domain]
        domains[domain] = {"windows": len(members), "mean_nll_delta_nats": sum(v["nll_delta_nats"] for v in members) / len(members),
                           "max_document_nll_delta_nats": max(v["nll_delta_nats"] for v in members),
                           "mean_full_vocab_kl_nats": sum(v["full_vocab_kl_nats"] for v in members) / len(members),
                           "mean_hidden_mse": sum(v["hidden_mse"] for v in members) / len(members)}
    good = all(d["mean_nll_delta_nats"] <= NLL_LIMIT and d["max_document_nll_delta_nats"] <= DOC_LIMIT and
               d["mean_full_vocab_kl_nats"] <= KL_LIMIT for d in domains.values())
    return {"predevelopment_archive_pass": good, "exact_parent_terminal_boundary_replay": True,
            "domains": domains, "per_document": result, "drop": base.read(REPORT/"protocol.json")["drop"],
            "surviving_donors_in_original_coordinates": []}


def build(plan, devices):
    model = packed.load_packed(PARENT, devices)
    mlp = model.model.layers[DEPTH].mlp
    indices = torch.arange(mlp.intermediate_size, device=mlp.gate_proj.weight.device)
    keep = indices[~torch.isin(indices, torch.tensor(plan["drop"], device=indices.device))]
    changes = {"gate_proj": mlp.gate_proj.weight[keep].detach().contiguous(),
               "up_proj": mlp.up_proj.weight[keep].detach().contiguous(),
               "down_proj": mlp.down_proj.weight[:, keep].detach().contiguous()}
    by_domain = {domain: [row for row in plan["windows"] if row["domain"] == domain]
                 for domain in ("pg19_train", "c4_train")}
    with shared.olmo_layer_rope(model):
        records = folded.capture(model, by_domain["pg19_train"])
        with patch.object(folded, "PREFIX", 64):
            records.update(folded.capture(model, by_domain["c4_train"]))
        measured = assess(model, records, changes)
        del records
    shared.save(REPORT / "archive_check.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), **measured})
    weights = {f"model.layers.{DEPTH}.mlp.{name}.weight": W.cpu().contiguous() for name, W in changes.items()}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    widths[DEPTH] -= DROP
    del model, mlp, changes
    gc.collect()
    torch.cuda.empty_cache()
    path = OUT / ROLE
    if not path.exists():
        with patch.multiple(prior.previous.exporter, PARENT=PARENT, OUT=OUT, ROLE=ROLE):
            record = prior.previous.exporter.export({"parameters": TARGET}, weights, widths)
    else:
        index = base.read(path / first.INDEX)["weight_map"]
        record = {"manifest_sha256": shared.sha256(path / MANIFEST), "changed_tensors": sorted(weights),
                  "rewritten_shards": sorted({index[k] for k in weights})}
    record["archive_check_sha256"] = shared.sha256(REPORT / "archive_check.json")
    shared.save(REPORT / "construction.json", record)
    print("Independently frozen direct FFN archive gate", measured["predevelopment_archive_pass"], measured["domains"], flush=True)


@torch.inference_mode()
def run(plan, devices):
    if (REPORT / "outcome.json").exists() and base.read(REPORT / "outcome.json")["finished"]:
        return
    if not (REPORT / "construction.json").exists():
        build(plan, devices)
    check = base.read(REPORT / "archive_check.json")
    if check["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
        raise ValueError("The new archive confirmation no longer matches its lock")
    # Reuse the strict cold loader, original gate order, paired scoring, and physical
    # audit. The direct role has an empty donor set, so the audit checks every live down column.
    with patch.multiple(folded, REPORT=REPORT, OUT=OUT, ROLE=ROLE):
        folded.run(plan, devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    stage = parser.parse_args().stage
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = freeze(devices)
    print("Frozen independent direct FFN", shared.sha256(REPORT / "protocol.json"), TARGET, flush=True)
    if stage == "run":
        with ExitStack() as scope:
            for d in devices:
                fd = scope.enter_context((base.ROOT.parent / f"cuda{d.index}.lease").open("r+"))
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)
