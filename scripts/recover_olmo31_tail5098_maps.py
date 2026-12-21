"""Recover the exact Base tail5098 masks from pinned BF16 weight snapshots."""

import argparse
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

from scripts.ifeval_run import sha, verify, write_json

ROOT = Path("reports/delta_geometry")
MARGIN = (
    ROOT
    / "olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport"
    / "program_math_margin_transport"
    / "larger_transfer"
)
REPORT = MARGIN / "tail5098_math31_transplant"
WORK = Path("/tmp/dry_disutil_20261218") / REPORT.relative_to(ROOT)
MASK = REPORT / "canonical_masks.json"
QUALITY = Path("reports/query_compact/quality_gate_protocol.json")
ORIGINAL = Path("scripts/query_layered_ffn_frontier.py")
PROJECTOR = Path("scripts/query_plane_frontier.py")
PROJECTOR_RUNTIME = Path("src/drydistill/query_compact.py")
BASE_ROLE = "moment_ffn510"
MODEL = "model.safetensors"
LAYERS, FFN, WIDTH = 32, 11008, 4096
COUNT, DENSE = 6_925_971_456, 7_298_011_136
SIDES = ("compact_query", "compact_key")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def exact(left, right):
    return left.shape == right.shape and torch.equal(left.view(torch.int16), right.view(torch.int16))


def recover_keep(full, thin):
    full_rows = full[:, :32].contiguous().view(torch.int16).numpy()
    thin_rows = thin[:, :32].contiguous().view(torch.int16).numpy()
    lookup = {prefix.tobytes(): i for i, prefix in enumerate(full_rows)}
    if len(lookup) != len(full):
        raise ValueError("A prefix collision prevents unique canonical FFN row recovery")
    indices = [lookup[prefix.tobytes()] for prefix in thin_rows]
    if indices != sorted(set(indices)) or not exact(full[indices], thin):
        raise ValueError("The compact FFN is not a bit-exact increasing subset")
    return indices


def recover():
    quality = read(QUALITY)
    small = Path(quality["model_paths"][BASE_ROLE])
    small_pins = quality["frozen_files"][BASE_ROLE]
    for name in ("config.json", "mapping.json", "tokenizer.json"):
        verify(small / name, small_pins[name]["sha256"])
    small_map, small_cfg = read(small / "mapping.json"), read(small / "config.json")
    large = Path(small_map["source"])
    for name in ("config.json", "mapping.json"):
        verify(large / name, small_map["source_hashes"][name])
    large_map, large_cfg = read(large / "mapping.json"), read(large / "config.json")
    if (
        small_map["parameters"] != COUNT
        or small_map["original_parameters"] != DENSE
        or small_map["mode"] != "transport"
        or small_cfg["intermediate_sizes"] != small_map["ffn_widths"]
        or len(small_cfg["intermediate_sizes"]) != LAYERS
        or large_map["rms_rank"] != 9
        or large_map["seed"] != 20261218
        or sha(large / "tokenizer.json") != small_pins["tokenizer.json"]["sha256"]
        or any(small_cfg[s] != large_cfg[s] for s in SIDES)
    ):
        raise ValueError("Unexpected Q/K mask, narrower Base artifact or tokenizer")
    frozen = {
        str(QUALITY): sha(QUALITY),
        str(Path(__file__)): sha(Path(__file__)),
        str(ORIGINAL): sha(ORIGINAL),
        str(PROJECTOR): sha(PROJECTOR),
        str(PROJECTOR_RUNTIME): sha(PROJECTOR_RUNTIME),
        str(small / MODEL): small_pins[MODEL]["sha256"],
        str(large / MODEL): large_map["model_sha256"],
    }
    for path in (
        small / "config.json",
        small / "mapping.json",
        small / "tokenizer.json",
        large / "config.json",
        large / "mapping.json",
        large / "tokenizer.json",
    ):
        frozen[str(path)] = sha(path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        digests = [pool.submit(verify, p, frozen[str(p)]) for p in (small / MODEL, large / MODEL)]
        for result in digests:
            result.result()

    dropped, verified = [], 0
    with (
        safe_open(large / MODEL, framework="pt", device="cpu") as ancestor,
        safe_open(small / MODEL, framework="pt", device="cpu") as tail,
    ):
        for i, width in enumerate(small_cfg["intermediate_sizes"]):
            prefix = f"model.layers.{i}.mlp."
            names = {side: prefix + side + "_proj.weight" for side in ("gate", "up", "down")}
            if width == FFN:
                keep = list(range(FFN))
                if not exact(ancestor.get_tensor(names["gate"]), tail.get_tensor(names["gate"])):
                    raise ValueError(f"The originally unchanged FFN gate moved on layer {i}")
            else:
                keep = recover_keep(ancestor.get_tensor(names["gate"]), tail.get_tensor(names["gate"]))
            if len(keep) != width:
                raise ValueError(f"Recovered FFN has the wrong frozen width on layer {i}")
            for side in ("up", "down"):
                full = ancestor.get_tensor(names[side])
                index = torch.tensor(keep)
                thin = full.index_select(int(side == "down"), index) if width != FFN else full
                if not exact(thin, tail.get_tensor(names[side])):
                    raise ValueError(f"FFN {side} is not a bit-exact subset on layer {i}")
            for side in ("q", "k"):
                for kind in ("proj", "norm"):
                    name = f"model.layers.{i}.self_attn.{side}_{kind}.weight"
                    if not exact(ancestor.get_tensor(name), tail.get_tensor(name)):
                        raise ValueError(f"Q/K topology source weights differ on layer {i}")
            retained = set(keep)
            dropped.append([j for j in range(FFN) if j not in retained])
            verified += 7
    qk_rows = {}
    for side in SIDES:
        for entry in small_cfg[side]:
            keep = entry["keep"]
            if (
                entry["rank"] != 9
                or entry["diagonal"] is not True
                or keep != sorted(set(keep))
                or not 0 < len(keep) < WIDTH - entry["rank"]
                or keep[0] < 0
                or keep[-1] >= WIDTH
            ):
                raise ValueError(f"Invalid canonical Q/K map for {side}")
        if len(small_cfg[side]) != LAYERS:
            raise ValueError("Expected one Q/K map per layer")
        qk_rows[side] = sum(WIDTH - len(entry["keep"]) - entry["rank"] for entry in small_cfg[side])
    ff_cut = sum(map(len, dropped))
    if (qk_rows, ff_cut) != ({"compact_query": 44317, "compact_key": 44977}, 512):
        raise ValueError("Recovered canonical masks do not match the exact physical budget")
    if (sum(qk_rows.values()) + 3 * ff_cut) * WIDTH != DENSE - COUNT:
        raise ValueError("Canonical masks do not yield the recorded scalar count")
    return {
        "pins": frozen,
        "tokenizer_sha256": small_pins["tokenizer.json"]["sha256"],
        "base_tail": str(small),
        "base_qk_only": str(large),
        "seed": large_map["seed"],
        "flattened_qk_rows_net_removed": qk_rows,
        "ffn_removed_by_layer": dropped,
        "ffn_channels_removed": ff_cut,
        "base_qk_ffn_tensors_compared_bitwise": verified,
        "ffn_fold": None,
        "parameters": COUNT,
        "construction_tokens": 0,
        "forward_calls": 0,
        "backward_calls": 0,
    }


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "mask.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if MASK.exists():
            return read(MASK)
        record = recover()
        write_json(MASK, record)
        return record


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    found = freeze()
    print(
        MASK,
        sha(MASK),
        found["base_qk_ffn_tensors_compared_bitwise"],
        found["ffn_channels_removed"],
        flush=True,
    )
