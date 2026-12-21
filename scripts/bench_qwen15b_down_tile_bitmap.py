"""Audit a compact index for the same physical Qwen BF16 down-tile model."""

from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import score_qwen15b_sparse_down_closed_form as exp
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_down_tile_rank_bitmap import BitmapBF16Down, load_ffn_down_tiles_bitmap

DEVICE = exp.DEVICE
STEPS = 8
ROUNDS = 8
PREFIX = 128


def compare_cache(a, b):
    return sum(all(x.view(torch.int16).equal(y.view(torch.int16)) for x,y in ((m.keys,n.keys),(m.values,n.values)))
               for m,n in zip(a.layers,b.layers,strict=True))


def request(model, prompt, forced=None, audit=False):
    out = model(input_ids=prompt, use_cache=True, logits_to_keep=0 if audit else 1)
    first = out.logits
    steps, ids = [], []
    for i in range(STEPS):
        logits = out.logits[:, -1:]
        token = logits.argmax(dim=-1)
        if audit:
            steps.append(logits)
        ids.append(token)
        if i + 1 < STEPS:
            next_ids = token if forced is None else forced[i]
            out = model(input_ids=next_ids, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    result = torch.cat(ids, dim=-1)
    return (first, torch.cat(steps, dim=1), result, out.past_key_values) if audit else result


def timed(model, prompt, expected):
    torch.cuda.synchronize(DEVICE)
    start = perf_counter_ns()
    ids = request(model, prompt)
    ids = ids.cpu()
    torch.cuda.synchronize(DEVICE)
    elapsed = (perf_counter_ns() - start) / 1e6
    if not ids.equal(expected):
        raise ValueError("Timed request changed greedy IDs")
    return elapsed


@torch.inference_mode()
def run():
    plan = exp.read(exp.REPORT / "plan.json")
    built = exp.read(exp.REPORT / "construction.json")
    route_file = Path("src/drydistill/qwen_down_tile_rank_bitmap.py")
    frozen = {
        "source_sha256": {str(p): sha256(p) for p in (
            Path(__file__), route_file, exp.REPORT / "plan.json", exp.REPORT / "construction.json",
            exp.REPORT / "static_rank_transfer.json", Path(built["path"]) / exp.sparse.INDICES,
        )},
        "workloads": {
            "C4_B1": [plan["data"]["blind"]["web"][0]],
            "ZH_AR_B2": [plan["data"]["blind"][d][0] for d in ("zh", "ar")],
        },
        "prefix": PREFIX, "predicted_steps": STEPS, "balanced_pairs": ROUNDS,
        "device": DEVICE,
        "scope": "Same-weight BF16 parity and controlled request-latency diagnostic for index representation only. "
                 "Both routes unpack the same temporary dense matrix for the same native GEMM and use the original vocabulary.",
    }
    lock = exp.REPORT / "bitmap_protocol.json"
    if lock.exists() and exp.read(lock) != frozen:
        raise ValueError("Changed bitmap runtime diagnostic")
    save(lock, frozen)
    old = exp.native(DEVICE)
    new = load_ffn_down_tiles_bitmap(built["path"], DEVICE, exp.sparse.SOURCE.STATE)
    samples = []
    old_bytes, new_bytes = 0, 0
    for layer in exp.sparse.LAYERS:
        x = old.model.layers[layer].mlp.down_proj
        y = new.model.layers[layer].mlp.down_proj
        if not isinstance(y, BitmapBF16Down) or not x.weight.view(torch.int16).equal(y.weight.view(torch.int16)):
            raise ValueError("The two runtime arms did not read the same physical model")
        if not x.materialize().view(torch.int16).equal(y.materialize().view(torch.int16)):
            raise ValueError(f"Different BF16 down weights after bitmap decode at layer {layer+1}")
        old_bytes += x.packed_index.nbytes
        new_bytes += y.removed_bitmap.nbytes + y.removed_prefix.nbytes
    params = {k: sum(x.numel() for x in m.parameters()) for k,m in (("old",old),("bitmap",new))}
    if params != {"old": built["parameters"], "bitmap": built["parameters"]}:
        raise ValueError("A runtime map allocated model parameters")
    for case, docs in frozen["workloads"].items():
        plan_ids = torch.tensor([x["input_ids"][:PREFIX + STEPS] for x in docs], device=DEVICE)
        prefix = plan_ids[:, :PREFIX].contiguous()
        forced = plan_ids[:, PREFIX:].T.contiguous().unsqueeze(-1)
        proofs = {}
        for label, suffix in (("real_forced", forced), ("free_greedy", None)):
            a, b = request(old, prefix, suffix, True), request(new, prefix, suffix, True)
            proof = {"full_prefix_logits_bitwise": a[0].view(torch.int16).equal(b[0].view(torch.int16)),
                     "all_8_next_token_logits_bitwise": a[1].view(torch.int16).equal(b[1].view(torch.int16)),
                     "ids_bitwise": a[2].equal(b[2]), "bitwise_valid_cache_layers": compare_cache(a[3],b[3]),
                     "prefix_logits_shape": list(a[0].shape), "predicted_ids": a[2].tolist()}
            if (not all(proof[k] for k in ("full_prefix_logits_bitwise", "all_8_next_token_logits_bitwise", "ids_bitwise"))
                    or proof["bitwise_valid_cache_layers"] != 28 or a[0].shape[-1] != 151936):
                raise ValueError(f"Exact native parity failed on {case} {label}")
            if suffix is None:
                expected = a[2].cpu()
            proofs[label] = proof
            del a,b
        measurements = []
        for i in range(ROUNDS + 2):
            models = (("old", old), ("bitmap", new))
            order = models if i % 2 == 0 else models[::-1]
            real = {k: timed(m,prefix,expected) for k,m in order}
            if i >= 2:
                measurements.append({"order": [k for k,_ in order], **real})
        rat = np.asarray([100 * (x["bitmap"] / x["old"] - 1) for x in measurements])
        bootstrap = np.random.default_rng(821).choice(rat, (10000, len(rat)))
        samples.append({"workload": case, "proofs": proofs, "rounds_ms": measurements,
                        "wall_ms_median": {k: median(row[k] for row in measurements) for k in ("old","bitmap")},
                        "paired_wall_pct_median": float(np.median(rat)),
                        "paired_wall_pct_bootstrap95": np.quantile(np.median(bootstrap,axis=1),(.025,.975)).tolist()})
        print(case,samples[-1]["wall_ms_median"],samples[-1]["paired_wall_pct_bootstrap95"],flush=True)
    save(exp.REPORT / "bitmap_runtime.json", {"protocol_sha256": sha256(lock), "parameter_count": params,
                                             "derived_index_bytes": {"old":old_bytes,"bitmap":new_bytes},
                                             "layers_reconstructed_bitwise": len(exp.sparse.LAYERS),
                                             "workloads": samples})


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
