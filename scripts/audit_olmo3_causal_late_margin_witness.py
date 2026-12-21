"""Revisit qualified development witnesses with unassisted native generation."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import olmo3_causal_late_margin_fit as fit
from scripts import olmo3_causal_late_margin_probe as probe
from scripts.ifeval_run import sha, verify, write_json


@torch.inference_mode()
def run(role, device):
    p = probe.freeze()
    receipt = probe.REPORT / "construction.json"
    construction = probe.fit_read(receipt)
    if not construction["artifact_ready"]:
        raise ValueError("No edited model passed the frozen gate")
    metadata = probe.fit_read(probe.REPORT / f"{role}.json")
    verify(fit.LOCK, metadata["fit_protocol_sha256"])
    spec = metadata["model"]
    net = fit.load(spec, device)
    tokenizer = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    qualified = {w["id"] for w in construction["qualified_teacher_witnesses"]}
    items = {q["case"]["id"]: q for q in fit.read_witnesses(p)}
    scores, private = [], {}
    for key in sorted(qualified):
        q = items[key]
        output = probe.sample(net, tokenizer, q, p, q["domain"], 0)
        offset, n = q["pivot"], q["n"]
        prefix = output["tokens"][:offset] == q["common"]
        entry = {"id": key, "domain": q["domain"], "strict": output["strict"], "raw": output["correct"],
                 "finish": output["finish"], "shared_prefix": prefix,
                 "native_first_teacher_action": prefix and output["tokens"][offset:offset + 1] == q["teacher_tokens"][:1],
                 "native_full_causal_actions": prefix and output["tokens"][offset:offset + n] == q["teacher_tokens"][:n]}
        scores.append(entry)
        private[key] = output
        print(role, entry, flush=True)
    out = probe.WORK / f"{role}_unforced_development.json"
    probe.safety.reserved.write_private(out, {"rows": private})
    write_json(probe.REPORT / f"{role}_unforced_development.json",
               {"pins": {str(f): sha(f) for f in (Path(__file__), fit.LOCK, probe.LOCK, receipt)},
                "artifact": spec, "raw_sha256": sha(out), "cases": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=fit.ARMS)
    parser.add_argument("--device", default="cuda:0")
    opts = parser.parse_args()
    run(opts.role, opts.device)
