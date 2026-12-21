"""Check saved readout rows under the stock native model entry point."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_premature_rate_train as premature
from scripts import fit_olmo31_causal_entry_readout as fit
from scripts import probe_olmo31_premature_answer_readout as replay
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer


@torch.inference_mode()
def run(role, device):
    p = fit.checked()
    saved = fit.read(fit.FIT)
    verify(fit.LOCK, saved["protocol_sha256"])
    verify(fit.CAPTURE, saved["capture_sha256"])
    receipt = fit.REPORT / f"{role}.json"
    spec = fit.read(receipt)
    path = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(path / name, digest)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model = replay.old.older.load_model(path, device)
    if sum(w.numel() for w in model.parameters()) != replay.independent.PARAMETERS:
        raise ValueError("The physical checkpoint has a different parameter count")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    orig = {r["id"]: r for r in fit.read(fit.CAPTURE)["records"]}
    predictions = {r["id"]: r for r in saved["readouts"][role]["predicted_first"]}
    starts, math = {}, []
    targets = [r for case in p["targets"] for r in (case, case | {"shadow": True})]
    with decoder_layer_rope():
        d, _ = native.graph_decoder(model, p)
        preflight = d.verify(p["targets"][0]["prompt"][:48])
        if not all(preflight["top1"]):
            raise ValueError("Native decode parity failed")
        groups = [targets]
        for name in ("guard_fit", "guard_diagnostic"):
            rows = p[name]
            groups.extend(rows[i:i + 8] for i in range(0, len(rows), 8))
        for group in groups:
            logits = d.prefill([r["prompt"] for r in group], list(range(len(group)))).cpu()
            for case, row in zip(group, logits, strict=True):
                if case.get("shadow"):
                    continue
                uid = case["id"]
                starts[uid] = {"old": orig[uid]["top"], "native": int(row.argmax()),
                               "readout_prediction": predictions[uid]["after"],
                               "okay_minus_answer": float(row[fit.IDS[0]].float() - row[fit.IDS[1]].float())}
        witness = WitnessTokenizer(tok)
        queue = [(c, c["prompt"], 1 if c.get("shadow") else 1024) for c in targets]
        for case, text, n, finish in d.generate(queue, p["stops"], witness, lambda *_: False):
            if case.get("shadow"):
                continue
            tokens = list(witness.ids)
            if n != len(tokens) or text != tok.decode(tokens, skip_special_tokens=False):
                raise ValueError("The generated row did not match its ID witness")
            row = premature.score(case, tok, tokens, finish)
            if tokens[0] != starts[case["id"]]["native"]:
                raise ValueError("First token changed between native replay and generation")
            math.append(row)
            print(role, case["id"], n, finish, row["answer"], flush=True)
    if len(starts) != len(orig) or len(math) != len(p["targets"]):
        raise ValueError("Native verification missed a frozen input")
    write_json(fit.REPORT / f"native_{role}.json", {
        "protocol_sha256": sha(fit.LOCK), "physical_receipt_sha256": sha(receipt),
        "fit_sha256": sha(fit.FIT), "source_sha256": sha(Path(__file__)), "starts": starts,
        "preflight": preflight, "known_causal": math, "strict_at_1024": sum(r["strict"] for r in math),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("candidate", "mean_control"))
    parser.add_argument("device")
    args = parser.parse_args()
    run(args.role, args.device)
