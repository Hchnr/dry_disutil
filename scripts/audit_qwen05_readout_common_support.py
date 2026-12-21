"""Check whether matched Qwen vocabulary reconstruction gains survive a common support."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import audit_qwen05_visible_support_gap as common
from scripts import eval_qwen05_readout_metric_residual as study
from scripts.ifeval_run import sha, verify

REPORT = study.ROOT / "matched_segmentation_and_support"
MODES = ("own_tokens", "forced_tokens_full_support", "forced_tokens_visible_support")


def run(gpu):
    device = f"cuda:{gpu}"
    with study.parent.lease(gpu), torch.inference_mode():
        torch.set_num_threads(6)
        origin = study.base.read(study.LOCK)
        construction = study.ROOT / "construction.json"
        all_models = study.base.read(construction)["models"]
        earlier = study.ROOT / "per_document.json"
        source = study.base.read(earlier)["roles"]
        native = origin["models"]["native49k"]
        path = Path(native["path"])
        for name, wanted in native["graphs_sha256"].items():
            verify(path / name, wanted)
        mapping = list(map(int, study.old.load_visible_qwen(path)[0].student_to_graph_ids))
        if mapping[native["boundary_id"]] != 151643 or len(mapping) != len(set(mapping)):
            raise ValueError("Expected a one-to-one source token map and equivalent beginning of text")
        REPORT.mkdir(exist_ok=True)
        lock = REPORT / "protocol.json"
        plan = {"roles": [study.CONTROL, study.CANDIDATE], "models": all_models,
                "control_sha256": {str(p): sha(p) for p in
                                   (study.LOCK, construction, earlier, Path(__file__), Path(common.__file__))},
                "device": device, "physical_to_logical_ids": mapping,
                "modes": list(MODES),
                "method": "Rerun the already-scored ends of the exact matched-weight geometry trial, then "
                          "force both to the same source IDs obtained from native49k segmentation. Score "
                          "their actual BF16 full logits and condition the same logits on exactly the same "
                          "native49k support. No updates, search, candidate selection or new test data. "
                          "These are diagnostic interventions, not a deployable restriction."}
        if lock.exists() and study.base.read(lock) != plan:
            raise ValueError("Changed frozen common-readout experiment")
        if not lock.exists():
            study.base.seal(lock, plan)
        prepared = study.rate.encodings(origin)
        allowed = torch.tensor(mapping, device=device)
        results = {}
        for role in plan["roles"]:
            model = study.ascii_cal.load_ascii(Path(all_models[role]["path"]), device)
            results[role] = {}
            for domain, records in prepared.items():
                output = []
                for record, historical in zip(records, source[role][domain], strict=True):
                    row = record["native49k"]
                    native, _ = common.score(model, record["teacher"], device, 151643)
                    if record["id"] != historical["id"] or abs(native - historical["nll"]) > 1e-6:
                        raise ValueError("The existing original-tokenization outcome did not replay")
                    shifted, conditioned = common.score(model, [mapping[i] for i in row], device, 151643,
                                                        allowed, torch.tensor(row, device=device))
                    output.append({"id": record["id"], "bytes": record["bytes"], "own_tokens": native,
                                   "forced_tokens_full_support": shifted, "forced_tokens_visible_support": conditioned})
                results[role][domain] = output
                print("Paired readout geometry", role, domain, len(output), flush=True)
            del model
    rng = np.random.default_rng(295061)
    summary = {}
    for domain, left in results[study.CANDIDATE].items():
        right = results[study.CONTROL][domain]
        assert [r["id"] for r in left] == [r["id"] for r in right]
        byte_nats = np.array([r["bytes"] for r in left]) * np.log(2)
        draws = rng.integers(len(left), size=(10000, len(left)))
        denominator = byte_nats[draws].sum(axis=1)
        contrasts = {}
        for mode in MODES:
            a = np.array([r[mode] for r in left])
            b = np.array([r[mode] for r in right])
            change = a - b
            interval = np.quantile(change[draws].sum(axis=1) / denominator, (0.025, 0.975)).tolist()
            contrasts[mode] = {"covariance_bpb": float(a.sum() / byte_nats.sum()),
                               "identity_bpb": float(b.sum() / byte_nats.sum()),
                               "difference_bpb": float(change.sum() / byte_nats.sum()), "paired_ci95": interval}
        summary[domain] = contrasts
    study.base.seal(REPORT / "per_document.json", results)
    study.base.seal(REPORT / "result.json", {"protocol_sha256": sha(REPORT / "protocol.json"),
                     "raw_sha256": sha(REPORT / "per_document.json"), "domains": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
