"""Benchmark a host-delivered decode path on the real full-ID Qwen checkpoint."""

import argparse
import os
from array import array
from bisect import bisect_right
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F

from scripts import eval_qwen05_vocab_moment_bias as moment
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

REPORT = moment.ROOT / "streamed_full_vocab"
ROLES = ("full_default", "full_lookup", "native49k_a", "native49k_b")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
STEPS, REPEATS = 24, 2


class LastDeliveredEmbedding:
    """Look up one exact input row from the token already handed to the caller."""

    def __init__(self, module):
        self.module = module
        self.logical = array("I", module.logical.detach().to(device="cpu").tolist())
        self.ends = [stop for _, _, stop in module.bins]

    def __call__(self, delivered):
        module = self.module
        slot = self.logical[delivered]
        if slot < moment.EXACT:
            return module.weight[slot:slot + 1].unsqueeze(0)
        row = slot - moment.EXACT
        code, start, _ = module.bins[bisect_right(self.ends, row)]
        coefficients, basis = module.factors(code)
        residual = F.linear(coefficients[row - start:row - start + 1], basis[:coefficients.size(1)].T)
        parent = F.embedding(module.parents[row:row + 1], module.weight)
        return torch.addcmul(residual, parent, module.scales[row:row + 1, None]).unsqueeze(0)


def protocol(device):
    source = moment.base.read(moment.LOCK)
    plan = dict(source)
    plan["docs"] = {domain: docs[:2] for domain, docs in source["docs"].items()}
    construction = moment.base.read(moment.ROOT / "construction.json")
    encoded = moment.rate.encodings(plan)
    report = {"sources": {str(p): sha(p) for p in (Path(__file__), moment.LOCK, moment.ROOT / "construction.json")},
              "shape": "B1, common UTF-8 prefix, decode and deliver 24 tokens each. Fixed length across arms.",
              "device": str(device), "hardware": torch.cuda.get_device_name(device), "roles": list(ROLES),
              "orders": [list(row) for row in ORDERS], "repeats": REPEATS, "steps": STEPS,
              "deterministic_algorithms": True, "cublas_workspace_config": ":4096:8",
              "initial_protocol_sha256": sha(REPORT / "nondeterministic_protocol.json"),
              "prompts": encoded,
              "qualification": "Require identical full-vocabulary BF16 logits and emitted IDs at every step "
                               "in all six inputs before measuring. Caches must reach the same used length. "
                               "Compare host-delivered median request/first-token/step time. Native49k A/A "
                               "repeat is the reference for shared-device timing variability."}
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists() and moment.base.read(path) != report:
        raise ValueError("Frozen native full vocabulary timing protocol changed")
    if not path.exists():
        moment.base.seal(path, report)
    return source, construction, encoded


def deliver(model, ids, lookup=None, capture=False):
    torch.cuda.synchronize(ids.device)
    start = perf_counter_ns()
    rows, emitted, durations = [], [], []
    clock = start
    result = model(ids, use_cache=True, logits_to_keep=1)
    for step in range(STEPS):
        logit = result.logits[0, -1]
        next_id = logit.argmax().reshape(1, 1)
        token = int(next_id.item())
        now = perf_counter_ns()
        durations.append((now - clock) / 1e6)
        clock = now
        emitted.append(token)
        if capture:
            rows.append(logit.cpu().clone())
        if step + 1 < STEPS:
            inputs = {"input_ids": next_id} if lookup is None else {"inputs_embeds": lookup(token)}
            result = model(**inputs, past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
    return {"request_ms": sum(durations), "first_ms": durations[0], "step_ms": float(np.mean(durations[1:])),
            "delivered": emitted, "cache": int(result.past_key_values.get_seq_length())}, rows


def stats(rows):
    comparison = (("full_lookup", "full_default"), ("full_lookup", "native49k_a"), ("native49k_b", "native49k_a"))
    data = {}
    rng = np.random.default_rng(20261219)
    for name in ("request_ms", "first_ms", "step_ms"):
        data[name] = {}
        for left, right in comparison:
            for domain in ("all", "ar", "zh", "c4"):
                strata = {}
                for row in rows:
                    if domain == "all" or row["domain"] == domain:
                        strata.setdefault(row["prompt"], []).append(row[left][name] / row[right][name] - 1)
                sampled = [rng.choice(a, (10000, len(a))) for a in strata.values()]
                bootstrap = np.median(np.concatenate(sampled, axis=1), axis=1) * 100
                median = np.median([x for values in strata.values() for x in values]) * 100
                data[name][f"{domain}_{left}_vs_{right}"] = {"median_pct": float(median),
                                                             "ci95_pct": np.quantile(bootstrap, (.025, .975)).tolist()}
    return data


@torch.inference_mode()
def run(gpu):
    device = torch.device(f"cuda:{gpu}")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Use the frozen deterministic cuBLAS workspace :4096:8")
    torch.use_deterministic_algorithms(True)
    with moment.parent.lease(gpu):
        torch.set_num_threads(6)
        source, construction, prompts = protocol(device)
        receipt = construction["models"]["moment_bias"]
        full = moment.load_moment_model(receipt["path"], device)
        ref = source["models"]["native49k"]
        ref_path = Path(ref["path"])
        verify(ref_path / "model.safetensors", ref["model_sha256"])
        native = load_checkpoint(ref_path, str(device))
        lookup = LastDeliveredEmbedding(full.get_input_embeddings())
        proofs, results = [], []
        for domain, entries in prompts.items():
            for row in entries:
                a = torch.tensor([[151643, *row["teacher"]]], device=device)
                b = torch.tensor([[ref["boundary_id"], *row["native49k"]]], device=device)
                raw, x = deliver(full, a, capture=True)
                duplicate, repeat = deliver(full, a, capture=True)
                routed, y = deliver(full, a, lookup, capture=True)
                if duplicate["delivered"] != raw["delivered"] or any(not u.view(torch.int16).equal(v.view(torch.int16))
                        for u, v in zip(x, repeat, strict=True)):
                    raise ValueError("Unmodified default decoding has no stable bitwise reference in this configuration")
                if raw["delivered"] != routed["delivered"] or raw["cache"] != routed["cache"]:
                    raise ValueError("Host-routed decode changed actual token trajectory or cache length")
                bits = sum(u.numel() for u in x)
                if any(u.dtype != torch.bfloat16 or not u.view(torch.int16).equal(v.view(torch.int16))
                       for u, v in zip(x, y, strict=True)):
                    raise ValueError("Host-routed decode changed full-vocabulary BF16 logits")
                native_ids, _ = deliver(native, b)
                proofs.append({"domain": domain, "prompt": row["id"], "bytes": row["bytes"],
                               "full_prompt_tokens": a.size(1), "native49k_prompt_tokens": b.size(1),
                               "bitwise_bf16_logits": bits, "delivered": raw["delivered"], "cache": raw["cache"]})
                for _ in range(REPEATS):
                    for order in ORDERS:
                        values = {"prompt": row["id"], "domain": domain, "order": list(order)}
                        for arm in order:
                            model, ids, fast = (full, a, lookup if arm == 1 else None) if arm < 2 else (native, b, None)
                            reply, _ = deliver(model, ids, fast)
                            if reply["delivered"] != (raw if arm < 2 else native_ids)["delivered"]:
                                raise ValueError("Timing run changed the calibrated emitted tokens")
                            values[ROLES[arm]] = reply
                        results.append(values)
                print("Native routed Qwen streamed", domain, row["id"], len(results), flush=True)
        summary = {"proofs": proofs, "roles": list(ROLES), "pairs": stats(results),
                   "protocol_sha256": sha(REPORT / "protocol.json"),
                   "additional_host_index_bytes": len(lookup.logical) * lookup.logical.itemsize}
        moment.base.seal(REPORT / "rounds.json", results)
        moment.base.seal(REPORT / "result.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
