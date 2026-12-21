"""Copy the qualified Q/K artifact as ordinary files and prove an offline native cold load."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer

from drydistill.width_search import load_variable
from scripts import olmo31_math_forward_exact_qk as run
from scripts.ifeval_run import sha, verify, write_json


TARGET = run.WORK / "standalone_math_forward_native_exact_qk"
PROMPT = "2 + 2 ="


def prepare(plan, audit):
    origin = Path(audit["checkpoint"])
    verify(origin / "model.safetensors", audit["model_sha256"])
    files = tuple(sorted((set(plan["source_metadata"]) - {"model.safetensors.index.json"}) |
                         {"config.json", "mapping.json", "model.safetensors"}))
    if set(files) != {p.name for p in origin.iterdir()}:
        raise ValueError("Unexpected frozen checkpoint directory contents")
    mapping = run.READ(origin / "mapping.json") | {"checkpoint": "."}
    if not TARGET.exists():
        partial = TARGET.with_name(TARGET.name + ".partial")
        partial.mkdir()
        for name in files:
            if name != "mapping.json":
                shutil.copyfile(origin / name, partial / name)
        write_json(partial / "mapping.json", mapping)
        partial.rename(TARGET)
    inventory = {}
    for name in files:
        source, copy = origin / name, TARGET / name
        if not copy.is_file() or copy.is_symlink() or copy.stat().st_nlink != 1 or copy.samefile(source):
            raise ValueError(f"Copy of {name} depends on another path")
        digest = sha(copy)
        if name == "mapping.json":
            if run.READ(copy) != mapping:
                raise ValueError("Relocated mapping differs after substituting its local path")
        else:
            expected = audit["model_sha256"] if name == "model.safetensors" else sha(source)
            if digest != expected:
                raise ValueError(f"Cold copy of {name} differs from the qualified file")
        inventory[name] = {"sha256": digest, "bytes": copy.stat().st_size, "hardlinks": copy.stat().st_nlink}
    if set(files) != {p.name for p in TARGET.iterdir()}:
        raise ValueError("Unexpected loose file in portable checkpoint")
    parent_bytes = sum((Path(plan["source"]["path"]) / n).stat().st_size
                       for n in set(plan["source_metadata"]) | set(plan["source"]["shards"]))
    return inventory, parent_bytes, sum((origin / name).stat().st_size for name in files)


@torch.inference_mode()
def cold(audit, device, workdir):
    original = Path.cwd()
    os.chdir(workdir)
    try:
        model = load_variable(TARGET, device)
        tokenizer = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
        ids = tokenizer.encode(PROMPT, add_special_tokens=False).ids
        with run.old.olmo_layer_rope(model):
            logits = model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Native logits are not finite")
        params = dict(model.named_parameters())
        count = sum(v.numel() for v in params.values())
        if count != audit["physical_parameters"]:
            raise ValueError("The relocated artifact lost physical parameter savings")
        shapes = {name: list(params[name].shape) for name, v in audit["tensor_changes"].items() if "stored_rows" in v}
        if any(shape[0] != audit["tensor_changes"][name]["stored_rows"] for name, shape in shapes.items()):
            raise ValueError("The relocated artifact expanded compact projection rows")
        return {"parameters": count, "compact_projection_shapes": shapes, "prompt": PROMPT,
                "input_ids": ids, "vocabulary_logits": logits.numel(), "greedy_next_id": int(logits.argmax())}
    finally:
        os.chdir(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, choices=(4, 5), default=5)
    args = parser.parse_args()
    protocol = run.freeze()
    evidence = run.READ(run.REPORT / "physical_audit.json")
    utility = run.READ(run.REPORT / "admission.json")
    if not utility["independent_pass"] or utility["model_sha256"] != evidence["model_sha256"]:
        raise ValueError("The source artifact must have passed text admission")
    contents, dense_bytes, original_bytes = prepare(protocol, evidence)
    size = sum(v["bytes"] for v in contents.values())
    torch.set_num_threads(4)
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    with (run.old.archive.base.ROOT.parent / f"cuda{args.device}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with TemporaryDirectory(prefix="drydistill_math_forward_portability_") as folder:
            receipt = cold(evidence, device, folder)
    write_json(run.REPORT / "portable_checkpoint.json", {"path": str(TARGET), "protocol_sha256": sha(run.LOCK),
               "model_sha256": evidence["model_sha256"], "dense_bytes": dense_bytes,
               "evaluated_candidate_bytes": original_bytes, "portable_bytes": size,
               "portable_bytes_removed": dense_bytes - size, "regular_single_link_files": contents,
               "offline_cold_reload": receipt})
    print(TARGET, "cold parameters", receipt["parameters"], "bytes removed", dense_bytes - size, flush=True)
