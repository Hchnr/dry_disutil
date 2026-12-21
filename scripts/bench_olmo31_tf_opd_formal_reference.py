"""Score the frozen ten-trajectory TF-OPD reference under the exact project full suite."""

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from scripts import eval_olmo31_topology_formal as formal
from scripts import prepare_olmo31_reciprocal_formal as local
from scripts.ifeval_run import sha, verify, write_json
from scripts.tf_opd_code31_reference import CACHE as REFERENCE_ART

ROOT = Path("reports/delta_geometry/tf_opd_code31_reference")
REPORT = ROOT / "formal_reference"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "checkpoint.json"
ROLE = "tf_opd_formal"
MODEL = local.ART / ROLE
RUN = local.RAW / "external_reference"


def export():
    orig = REFERENCE_ART / "tf_opd"
    proof = local.read(ROOT / "tf_opd.json")
    files = proof["shards"] | proof["extra_files"]
    for name, checksum in files.items():
        verify(orig / name, checksum)
    path = MODEL / "model.safetensors"
    if RECEIPT.exists():
        receipt = local.read(RECEIPT)
        verify(path, receipt["weights_sha256"])
        return receipt
    epoch = monotonic()
    index = local.read(orig / "model.safetensors.index.json")["weight_map"]
    tensors = {}
    for name in proof["shards"]:
        with safe_open(orig / name, framework="pt") as f:
            shard_keys = f.keys()
            if any(index[key] != name or key in tensors for key in shard_keys):
                raise ValueError("Unaccounted duplicate or misplaced parameter in TF-OPD source")
            tensors.update({k: f.get_tensor(k) for k in shard_keys})
    if (
        tensors.keys() != index.keys() or any(t.dtype != torch.bfloat16 for t in tensors.values())
        or sum(t.numel() for t in tensors.values()) != proof["total_parameters"]
    ):
        raise ValueError("Inconsistent BF16 parameter inventory")
    MODEL.mkdir(parents=True, exist_ok=True)
    for name in proof["extra_files"]:
        if name != "model.safetensors.index.json":
            copyfile(orig / name, MODEL / name)
    temporary = MODEL / "packing.partial"
    save_file(tensors, temporary, metadata={"format": "pt"})
    temporary.replace(path)
    with safe_open(path, framework="pt") as exported:
        if set(exported.keys()) != tensors.keys() or any(
            not torch.equal(exported.get_tensor(k), tensor) for k, tensor in tensors.items()
        ):
            raise ValueError("The exact consolidated checkpoint does not preserve all source tensors")
    receipt = {
        "source_receipt_sha256": sha(ROOT / "tf_opd.json"), "source_shards": proof["shards"],
        "weights_sha256": sha(path), "config_sha256": proof["extra_files"]["config.json"],
        "tokenizer_sha256": proof["extra_files"]["tokenizer.json"],
        "source_tensor_count": len(tensors), "parameters": proof["total_parameters"],
        "seconds_packing_and_audit": monotonic() - epoch, "path": str(MODEL),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(RECEIPT, receipt)
    print("packed fixed TF-OPD reference", receipt, flush=True)
    return receipt


def freeze():
    fixed = local.freeze()
    receipt = export()
    if fixed["parameters"] != receipt["parameters"]:
        raise ValueError("Comparison checkpoint sizes differ")
    source = MODEL / "tokenizer.json"
    verify(source, receipt["tokenizer_sha256"])
    tok = Tokenizer.from_file(str(source))
    _, marker, cases = formal.prompt_batches(fixed["settings"], fixed["expected_ids"])
    if marker != fixed["prompt_sha256"] or any(ids != tok.encode(s, add_special_tokens=False).ids for _, ids, _, s in cases):
        raise ValueError("The comparison changed official prompt tokenization")
    paths = (Path(__file__), Path(formal.__file__), local.LOCK, RECEIPT, ROOT / "tf_opd.json", ROOT / "scores.json")
    content = {
        **{k: fixed[k] for k in ("controls", "parameters", "settings", "expected_ids", "prompt_sha256", "bootstrap")},
        "candidates": {ROLE: {
            "receipt_sha256": sha(RECEIPT), "weights_sha256": receipt["weights_sha256"],
            "config_sha256": receipt["config_sha256"],
        }},
        "sources": {str(p): sha(p) for p in paths}, "official_prompt_count": len(cases),
        "scope": "Supplemental equally sized reference using the local ten-trajectory TF-OPD construction, not "
                 "the full published trajectory budget. Fix before any local full specialty results are read. "
                 "Same prompts, original BF16 architecture, generation and scoring. The earlier TF-OPD "
                 "development qualification remains unchanged.",
    }
    if LOCK.exists() and local.read(LOCK) != content:
        raise ValueError("The supplemental official comparison changed after its freeze")
    if not LOCK.exists():
        write_json(LOCK, content)
    return content


def run(device):
    content = freeze()
    with patch.multiple(formal, RUN=RUN, LOCK=LOCK, freeze=lambda: content), patch.object(formal.transfer, "ART", MODEL.parent):
        formal.run(ROLE, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:1")
    in_args = parser.parse_args()
    if in_args.action == "freeze":
        freeze()
    else:
        run(in_args.device)
