"""Export the global, shared-factor control at the same explicit-gain budget."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import audit_olmo31_global_high_band_ranks as audit
from scripts import export_olmo31_shared_qk_residual as local
from scripts.ifeval_run import sha, verify

REPORT, WORK = audit.REPORT / "shared_physical", local.WORK.parent / "global_shared_qk"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "checkpoint.json"
ROLE = "global_shared_gain_weighted_rows"
READ, WRITE = audit.READ, audit.WRITE


def freeze():
    previous = READ(local.LOCK)
    receipts = READ(local.RECEIPT)
    verify(local.LOCK, receipts["protocol_sha256"])
    spectrum = READ(audit.RESULT)
    verify(audit.LOCK, spectrum["protocol_sha256"])
    pick = spectrum["solutions"]["balanced_explicit_gain"]["shared"]
    if pick["all_parameters"] > spectrum["budget"] or pick["ideal_upper_pct"] - pick["ideal_gain_recovered_pct"] > 1e-3:
        raise ValueError("The shared explicit-gain spectrum exceeds its storage or optimality interval")
    plan = previous | {
        "pins": {str(p): sha(p) for p in (Path(__file__), local.LOCK, local.RECEIPT, audit.LOCK,
                                          audit.RESULT, Path(local.__file__), Path(audit.__file__))},
        "role": ROLE, "allocation": pick, "scope": (
            "Keep the exact layer-local shared-factor checkpoint geometry, originating compact Q/K "
            "denominator and 64-channel-per-layer FFN cuts. Freeze the globally allocated shared basis "
            "with explicit gain storage and a rank floor of 64. Zero samples, fits or model forwards."
        ),
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    return plan


def factors(plan, cfg, state):
    hidden, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    half = hidden // heads // 2
    band = torch.arange(hidden).remainder(half) < half // 4
    ordered = READ(audit.RESULT)["layers"]
    tensors = {}
    for row, rank in zip(ordered, plan["allocation"]["ranks"], strict=True):
        i = row["layer"]
        side_rows, side_gains = {}, {}
        for side, name in local.lag.SIDES.items():
            mask = band.clone()
            mask[cfg[name][i]["keep"]] = False
            ids = mask.nonzero(as_tuple=True)[0]
            key = f"model.layers.{i}.self_attn.{side}"
            side_rows[side] = state[key + "_proj.weight"][ids].float()
            side_gains[side] = state[key + "_norm.weight"][ids]
            tensors[f"{i}.{side}.rows"] = ids
            tensors[f"{i}.{side}.gains"] = side_gains[side]
        raw, gains = torch.cat(list(side_rows.values())), torch.cat(list(side_gains.values()))
        expected = row["blocks"]["shared"]
        if len(raw) != expected["omitted_rows"] or hidden + len(raw) != expected["unit_cost"]:
            raise ValueError(f"The shared set of omitted rows changed at layer {i}")
        values, vectors, _ = audit.spectrum(raw, gains)
        np.testing.assert_allclose(values, expected["full_squared_singular_values"], atol=1e-10, rtol=1e-9)
        weighted = raw.double() * gains.double()[:, None]
        left = torch.from_numpy(vectors[:, :rank])
        basis = ((weighted.T @ left) / torch.from_numpy(values[:rank]).clamp_min(1e-30).sqrt()).float()
        tensors[f"{i}.basis"] = basis.T.bfloat16().contiguous()
        for side, inputs in side_rows.items():
            tensors[f"{i}.{side}.coefficients"] = (inputs @ basis).bfloat16().contiguous()
        print("factorized shared", i, rank, flush=True)
    count = sum(t.numel() for name, t in tensors.items() if not name.endswith(".rows"))
    if count != plan["allocation"]["all_parameters"]:
        raise ValueError("Shared BF16 factors differ from the explicit global allocation")
    return tensors, count


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "export"))
    cli.add_argument("--threads", type=int, default=10)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    contract = freeze()
    if args.stage == "export":
        with patch.multiple(local, WORK=WORK, REPORT=REPORT, LOCK=LOCK, RECEIPT=RECEIPT, ROLE=ROLE, factors=factors):
            local.export(contract)
        got = READ(RECEIPT)["models"][ROLE]["shards"][local.MODEL]
        expected = READ(local.RECEIPT)["models"][local.ROLE]["shards"][local.MODEL]
        if got != expected:
            raise ValueError("The shared global candidate changed the layer-local base shard")
    else:
        print(LOCK, sha(LOCK), flush=True)
