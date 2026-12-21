"""Compare per-row logit bounds to the same readout update with a single global coefficient."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill import independent
from scripts import audit_pythia_readout_step as geometry
from scripts import eval_pythia_fisher_readout as fisher
from scripts import recover_pythia_fisher_convergence as recovery
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = recovery.REPORT / "bounded_rows"
LOCK = REPORT / "protocol.json"
WORK = fisher.WORK / "bounded_rows"


def freeze():
    if LOCK.exists():
        p = read_json(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    old = read_json(recovery.LOCK)
    fit_artifact = recovery.REPORT / "construction.json"
    receipt = read_json(fit_artifact)
    verify(recovery.LOCK, receipt["protocol_sha256"])
    first = old["teachers"][0]
    tokenizer_file = Path("data/models") / first / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    old_synth = fisher.previous.freeze()["tests"]
    old_match = fisher.previous.context.freeze()["evaluation"]
    tasks = {"pg19": fisher.FIT["pg19"], "c4": fisher.previous.context.CORPORA["c4"]}
    tests = {}
    for d, corpus in tasks.items():
        occupied = old["fit"][d] + old["tests"][d] + old_synth[d] + old_match[d]
        excluded = {row["id"] for row in occupied}
        tests[d] = fisher.documents(corpus, tokenizer, f"dry/fisher/row-bound/{d}", excluded)[:16]
        if len(tests[d]) != 16:
            raise ValueError(f"Missing prospective {d} documents")
    windows = {tuple(row["ids"][i:i+32]) for rows in old["fit"].values() for row in rows
               for i in range(len(row["ids"])-31)}
    if any(tuple(row["ids"][i:i+32]) in windows for rows in tests.values() for row in rows
           for i in range(len(row["ids"])-31)):
        raise ValueError("Exact 32-token fitting overlap")
    sources = (Path(__file__), Path(geometry.__file__), recovery.LOCK, fit_artifact, tokenizer_file,
               *tasks.values())
    p = {"sources": {str(f): sha(f) for f in sources}, "teachers": old["teachers"], "tests": tests,
         "max_row_logit_shift": .5, "physical_parameters": old["physical_parameters"],
         "scope": "Take the fixed recovered Fisher direction, with no new fitting. Project each updated row "
                  "along its original direction so the full domain-independent logit shift bound using the "
                  "frozen final LayerNorm is at most 0.5. Compare with the same update direction and support "
                  "using a single global coefficient matching post-write Frobenius dose. Test on new documents. "
                  "The row-bound candidate must beat both teachers and the matched global control in both domains "
                  "for all paired PPL 95% upper bounds."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def run():
    p = freeze()
    result = REPORT / "scores.json"
    if result.exists():
        verify(LOCK, read_json(result)["protocol_sha256"])
        return
    for source in p["teachers"]:
        verify(Path("data/models") / source / "pytorch_model.bin", independent.FINAL_SHA256[source])
    a, b = [independent.load_model(Path("data/models") / name) for name in p["teachers"]]
    origin = a.embed_out.weight.detach().clone()
    final_norm = a.gpt_neox.final_layer_norm
    saved = recovery.REPORT / "construction.json"
    receipt = read_json(saved)
    path = fisher.WORK / "converged" / fisher.PRIMARY
    verify(path / "model.safetensors", receipt["models"][fisher.PRIMARY])
    unclipped = independent.load_model(path)
    indices = torch.tensor(receipt["updated_token_ids"])
    update = unclipped.embed_out.weight[indices] - origin[indices]
    del unclipped
    bound = geometry.shift_bound(update, final_norm)
    scales = (p["max_row_logit_shift"] / bound.clamp_min(1e-15)).clamp_max(1).float()
    x, x_audit = fisher.previous.fix_update(origin[indices], update * scales[:, None])
    y, y_audit = fisher.previous.fix_update(origin[indices], update, x_audit["physical_dose"])
    edits = {"row_bound": x, "matched_global": y}
    audit = {"row_bound": x_audit, "matched_global": y_audit}
    for role, rows in edits.items():
        d = geometry.shift_bound(rows - origin[indices], final_norm)
        audit[role]["row_bound"] = geometry.stats(d)
        if role == "row_bound" and float(d.max()) > p["max_row_logit_shift"] + 1e-6:
            raise ValueError("The rounded row-bound update exceeds its frozen cap")
        a.embed_out.weight.index_copy_(0, indices, rows)
        target = WORK / role
        a.save_pretrained(target, safe_serialization=True)
        audit[role]["weights_sha256"] = sha(target / "model.safetensors")
    write_json(REPORT / "construction.json", {"protocol_sha256": sha(LOCK), "source_sha256": sha(saved),
                                              "clipped_rows": int((scales < 1).sum()), "audit": audit})
    print("Bounded and globally matched physical candidates sealed", audit, flush=True)
    a.embed_out.weight.copy_(origin)
    compare = {"anchor": fisher.previous.score(p, a), "donor": fisher.previous.score(p, b)}
    del a, b
    keep = torch.ones(len(origin), dtype=torch.bool)
    keep[indices] = False
    for role, item in audit.items():
        path = WORK / role
        verify(path / "model.safetensors", item["weights_sha256"])
        net = independent.load_model(path)
        if (sum(t.numel() for t in net.parameters()) != p["physical_parameters"]
                or not torch.equal(net.embed_out.weight[keep], origin[keep])
                or not torch.equal(net.embed_out.weight[indices], edits[role])):
            raise ValueError(f"The physical readout differs for {role}")
        compare[role] = fisher.previous.score(p, net)
        del net
    raw = REPORT / "per_document.json"
    write_json(raw, compare)
    outcome = {d: {ref: fisher.statistics.paired(compare["row_bound"][d], compare[ref][d])
                   for ref in ("anchor", "donor", "matched_global")} for d in p["tests"]}
    qualified = all(item["paired_95_percent"][1] < 0 for group in outcome.values() for item in group.values())
    write_json(result, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "comparisons": outcome,
                        "qualified": qualified})
    print(outcome, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    if parser.parse_args().stage == "freeze":
        freeze()
        print(sha(LOCK), flush=True)
    else:
        run()
