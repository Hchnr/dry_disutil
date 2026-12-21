"""Transfer the two frozen 7B logical parent IDs and refit only their 32B factors."""

import argparse
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_vocab_joint_anchors as joint
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F

base, shared, work = joint.base, joint.shared, joint.work
REPORT = work.REPORT / "transfer_7b_joint_anchors"
OUT = work.OUT / "transfer_7b_joint_anchors"
ROLE = "transferred_7b"
DONOR = Path("/tmp/dry_disutil_20261218/olmo3_vocab_paired_parent/rank384_paired")
DONOR_PUBLICATION = Path("reports/query_compact/olmo3_vocab_paired_parent/construction.json")
DONOR_FILES = ("mapping.json", "embedding_parent.safetensors", "embedding_second_parent.safetensors")
INDEX = "embedding_indices.safetensors"


def donor_rows(mask, vocab_size, target_layout):
    small_layout = torch.tensor(base.read(DONOR / DONOR_FILES[0])["logical_rows"], dtype=torch.long)
    inverse = small_layout.argsort()
    exact = vocab_size - len(mask)
    if len(small_layout) != vocab_size or not small_layout.sort().values.equal(torch.arange(vocab_size)):
        raise ValueError("Donor map must be a permutation of the shared logical vocabulary")
    if not inverse[exact:].equal(torch.tensor(sorted(mask))) or not target_layout.argsort()[exact:].equal(inverse[exact:]):
        raise ValueError("The ordered tail axis does not match in 7B and 32B")
    donor_physical = torch.stack([load_file(DONOR / name)["parents"].long() for name in DONOR_FILES[1:]], dim=1)
    if donor_physical.shape != (len(mask), 2) or donor_physical.min() < 0 or donor_physical.max() >= exact:
        raise ValueError("Donor parents must both index the exact block")
    logical = inverse[donor_physical]
    mapped = target_layout.long()[logical]
    if mapped.min() < 0 or mapped.max() >= exact or (mapped[:, 0] == mapped[:, 1]).any():
        raise ValueError("Both distinct donor parents must remain exact in the receiver")
    return logical, mapped


def lock():
    destination = REPORT / "protocol.json"
    if destination.exists():
        protocol = base.read(destination)
        for path, digest in protocol["source_sha256"].items():
            if shared.sha256(Path(path)) != digest:
                raise ValueError(f"Changed frozen transfer source {path}")
        return protocol
    original = joint.REPORT / "protocol.json"
    plan = base.read(original)
    original_build = joint.REPORT / "construction.json"
    if base.read(original_build)["protocol_sha256"] != shared.sha256(original):
        raise ValueError("Published same-budget 32B control uses another protocol")
    donor_publication = base.read(DONOR_PUBLICATION)
    for name in DONOR_FILES:
        if shared.sha256(DONOR / name) != donor_publication["sha256"][name]:
            raise ValueError(f"The 7B publication no longer matches {name}")
    tokenizer_inputs = (DONOR / "tokenizer.json", joint.BODY / "tokenizer.json")
    if Tokenizer.from_file(str(tokenizer_inputs[0])).get_vocab() != Tokenizer.from_file(str(tokenizer_inputs[1])).get_vocab():
        raise ValueError("Token bytes and logical IDs differ between the models")
    manifest = base.read(joint.BODY / joint.MANIFEST)
    target_index = joint.BODY / INDEX
    if shared.sha256(target_index) != manifest["files"][INDEX]:
        raise ValueError("Receiver row layout differs from the 32B reference")
    _, mapped = donor_rows(plan["mask"], plan["vocab_size"], load_file(target_index)["layout"])
    independent = joint.REPORT / joint.ROLE
    baseline_fresh = {"teacher": joint.REPORT / "teacher/fresh_c4.jsonl",
                      "shared_metric": joint.REPORT / "shared_metric/fresh_c4.jsonl",
                      "independent_32b": independent / "fresh_c4.jsonl"}
    dev_references = {"independent_32b": independent / "development",
                      "shared_metric": work.REPORT / "shared_metric/development"}
    paths = [Path(__file__), Path(joint.__file__), Path(work.__file__), Path(shared.__file__),
             Path(work.loader.__file__), Path("scripts/open_olmo32b_vocab_branch.py"),
             work.REPORT / "protocol.json", shared.REPORT / "protocol.json", original, original_build,
             DONOR_PUBLICATION, joint.BODY / joint.MANIFEST, joint.OUT / joint.MANIFEST, target_index, joint.OUT / INDEX,
             *tokenizer_inputs, *(DONOR / name for name in DONOR_FILES), *baseline_fresh.values()]
    for path in dev_references.values():
        paths.extend(path / f"{name}.jsonl" for name in shared.TASKS)
    if (len(mapped), plan["rank"], plan["parameters"], len(plan["fresh"]["records"])) != (21248, 381, 30830920960, 96):
        raise ValueError("Unexpected locked tail, rank, physical count or fresh cohort")
    protocol = {
        "source_sha256": {str(p): shared.sha256(p) for p in paths},
        "mask": plan["mask"], "vocab_size": plan["vocab_size"], "rank": plan["rank"],
        "parameters": plan["parameters"],
        "net_bytes_saved_weights_and_indices": plan["net_bytes_saved_weights_and_indices"],
        "old_fit_tokens": plan["old_fit_tokens"], "new_fit_tokens": 0,
        "fresh": plan["fresh"], "dev_references": {k: str(v) for k, v in dev_references.items()},
        "fresh_references": {k: str(v) for k, v in baseline_fresh.items()},
        "devices": ["cuda:1", "cuda:6"],
        "method": "Transfer both ordered exact logical row IDs for every tail row from the published 7B pair. "
                  "Use the unchanged receiver-first-layer metric and strongest 381 BF16 rays. Project the target "
                  "and both rows orthogonally to the ray span in that metric, jointly solve BF16-rounded bounded "
                  "gains with the original analytic algorithm, then refit 32B residual coefficients. "
                  "Do not search for any parents or use any text or forward pass in construction.",
        "gates": plan["gates"],
        "cohort_use": "Identical to the published independent-map 32B comparison, as prospective corroboration "
                      "of the one transferred candidate. The 96 additional C4 documents are host-disjoint "
                      "in the source protocol and already observed on the reference arms.",
    }
    shared.save(destination, protocol)
    return protocol


@torch.inference_mode()
def construct(plan, device):
    started = monotonic()
    manifest = base.read(joint.BODY / joint.MANIFEST)
    names = ("embedding_common.safetensors", INDEX, "embedding_coefficients.safetensors")
    for name in names:
        if shared.sha256(joint.BODY / name) != manifest["files"][name]:
            raise ValueError(f"Frozen 32B input tensor changed {name}")
    common, ints, old_coefficients = (load_file(joint.BODY / name, device=str(device)) for name in names)
    logical, mapped = donor_rows(plan["mask"], plan["vocab_size"], ints["layout"].cpu())
    primary, secondary = mapped.to(device).unbind(1)
    exact, previous_basis, old_gain = (common[work.PREFIX + name] for name in ("weight", "basis", "gain"))
    basis = previous_basis[joint.DROP:].contiguous()
    config = base.read(work.PARENT / "config.json")
    overlay = base.read(work.PARENT / "overlay.json")
    with work.loader.TensorShards(work.PARENT, work.loader.source_index(work.PARENT)) as shards:
        target_rows = shards.weight(work.PREFIX + "weight")[sorted(plan["mask"])].to(device=device, dtype=torch.float32)
        metric, *_ = work.first_metric(shards, config, overlay["projections"], device)
    root = torch.linalg.cholesky(metric)
    target, exact_rows, weighted_basis = target_rows @ root, exact.float() @ root, basis.float() @ root
    q, _ = torch.linalg.qr(weighted_basis.T)
    only_residual = lambda rows: rows - (rows @ q) @ q.T
    ortho_target, ortho_exact = only_residual(target), only_residual(exact_rows)
    first, second = ortho_exact[primary], ortho_exact[secondary]
    a2 = first.square().sum(-1).clamp_min(1e-20)
    b2 = second.square().sum(-1).clamp_min(1e-20)
    pair, _ = joint.bounded_gains((first * ortho_target).sum(-1), (second * ortho_target).sum(-1),
                                  a2, b2, (first * second).sum(-1))
    a, b = pair.to(torch.bfloat16).unbind(-1)
    if not torch.isfinite(pair).all() or not torch.all((pair >= 0) & (pair <= 1)):
        raise ValueError("Native gain range or finiteness failed")
    residual = target - a[:, None].float() * exact_rows[primary] - b[:, None].float() * exact_rows[secondary]
    chol = torch.linalg.cholesky(weighted_basis @ weighted_basis.T)
    coefficients = torch.cholesky_solve((residual @ weighted_basis.T).T, chol).T.to(torch.bfloat16).contiguous()
    previous = F.linear(old_coefficients[work.PREFIX + "coefficients"], previous_basis.T).float()
    previous += old_gain[:, None].float() * exact[ints["parents"].long()].float()
    approximate = F.linear(coefficients, basis.T).float()
    approximate += a[:, None].float() * exact[primary].float()
    approximate += b[:, None].float() * exact[secondary].float()
    before = ((target_rows - previous.to(torch.bfloat16).float()) @ root).square().sum(-1)
    after = ((target_rows - approximate.to(torch.bfloat16).float()) @ root).square().sum(-1)

    with patch.multiple(joint, OUT=OUT, ROLE=ROLE):
        assets = joint.export(plan, manifest, {
            names[0]: common | {work.PREFIX + "basis": basis, work.PREFIX + "gain": a.contiguous()},
            names[1]: {"layout": ints["layout"], "parents": primary.to(torch.int32), "second": secondary.to(torch.int32)},
            names[2]: {work.PREFIX + "coefficients": torch.cat((coefficients, b[:, None]), dim=-1)},
        })

    from safetensors import safe_open

    output_manifest = base.read(OUT / joint.MANIFEST)
    same_budget_manifest = base.read(joint.OUT / joint.MANIFEST)
    index_manifest = base.read(OUT / "model.safetensors.index.json")
    with safe_open(OUT / names[2], framework="pt", device="cpu") as factor_file:
        shape = factor_file.get_slice(work.PREFIX + "coefficients").get_shape()
    if (shape != [len(mapped), plan["rank"] + 1]
            or output_manifest["physical_parameters"] != same_budget_manifest["physical_parameters"]
            or index_manifest["metadata"]["total_size"] != 2 * plan["parameters"]):
        raise ValueError("Wrong factor shape or matched parameter count")
    reread = load_file(OUT / INDEX)
    layout_inverse = reread["layout"].argsort()
    if not torch.stack([layout_inverse[reread[key].long()] for key in ("parents", "second")], dim=1).equal(logical):
        raise ValueError("Exported physical map did not retain both donor logical IDs")
    original = base.read(joint.REPORT / "construction.json")
    result = {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "physical": assets, "folder": str(OUT),
        "parameters": plan["parameters"], "basis_rank": len(basis), "coefficient_shape": shape,
        "tensor_file_byte_delta_vs_independent": assets["tensor_file_bytes_new"] - original["physical"]["tensor_file_bytes_new"],
        "actual_verified_ordered_donor_id_pairs": len(logical), "nonzero_first": int(a.ne(0).sum()),
        "nonzero_second": int(b.ne(0).sum()), "rows_improved_vs_one_anchor": int((after < before).sum()),
        "static_weighted_before": float(before.sum()), "static_weighted_after": float(after.sum()),
        "static_independent_same_budget": original["static_weighted_after"],
        "construction_seconds": monotonic() - started,
    }
    shared.save(REPORT / "construction.json", result)
    print(result, flush=True)


@torch.inference_mode()
def evaluate(plan):
    construction = base.read(REPORT / "construction.json")
    if (construction["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
            or construction["physical"]["manifest_sha256"] != shared.sha256(OUT / joint.MANIFEST)):
        raise ValueError("Native bundle does not match frozen construction")
    original = base.read(shared.REPORT / "protocol.json")
    tokenizer = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    started = monotonic()
    with patch.object(joint, "ROLE", ROLE):
        model = joint.load_joint(OUT, plan["devices"]).eval()
    load_seconds = monotonic() - started
    installed = sum(x.numel() for x in model.parameters())
    if installed != plan["parameters"] or any(x.dtype != torch.bfloat16 for x in model.parameters()):
        raise ValueError("Native installed weights differ from the physical BF16 budget")
    with shared.olmo_layer_rope(model), patch.object(work, "REPORT", REPORT), patch.object(shared, "REPORT", REPORT):
        parity = work.generation_check(model, plan)
        if parity["native"] != parity["repeated_without_cache"] or parity["complete_id_count"] != plan["vocab_size"]:
            raise ValueError("Native cache or complete vocabulary check failed")
        shared.save(REPORT / "generation.json", parity | {
            "installed_parameters": installed, "load_seconds": load_seconds, "devices": plan["devices"],
            "input_implementation": type(model.get_input_embeddings()).__name__,
        })
        dev = shared.evaluate(model, tokenizer, original, ROLE, "development")
        shared.save(REPORT / ROLE / "development.json", dev)
        work.fresh_results(model, plan, ROLE)
        output = REPORT / ROLE / "fresh_c4.jsonl"
        fresh = {k: shared.compare(Path(path), output) for k, path in plan["fresh_references"].items()}
        paired = {
            panel: {k: shared.compare(Path(folder) / f"{panel}.jsonl", REPORT / ROLE / "development" / f"{panel}.jsonl")
                    for k, folder in plan["dev_references"].items()}
            for panel in dev
        }
        passed = all(row["passes_2pct"] for row in dev.values()) and fresh["teacher"]["paired_ratio_95ci"][1] <= 1.02
        result = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "development_vs_teacher": dev,
                  "matched_development": paired, "fresh_c4": fresh, "original_holdout_admits": passed,
                  "scoring_seconds_before_original_holdout": monotonic() - started}
        shared.save(REPORT / "screening.json", result)
        print(result, flush=True)
        if passed:
            hold = shared.evaluate(model, tokenizer, original, ROLE, "holdout")
            shared.save(REPORT / ROLE / "holdout.json", hold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "score", "run"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "run.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = lock()
        if args.stage != "freeze":
            torch.cuda.set_device(plan["devices"][0])
            torch.set_float32_matmul_precision("highest")
        if args.stage in ("build", "run"):
            construct(plan, torch.device(plan["devices"][0]))
            torch.cuda.empty_cache()
        if args.stage in ("score", "run"):
            evaluate(plan)


if __name__ == "__main__":
    main()
