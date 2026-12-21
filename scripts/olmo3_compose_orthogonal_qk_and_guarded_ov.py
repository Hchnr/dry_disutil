"""Compose the frozen Q/K and V/O transforms without refitting either component."""

from contextlib import ExitStack
from pathlib import Path

import torch

from scripts import olmo3_head_orthogonal_qk_fusion as head
from scripts import olmo3_rope_rms_preserving_fusion as plane
from scripts.ifeval_run import sha, verify, write_json

FRESH = plane.REPORT.parent / "coupled_ov_fusion" / "guarded_fresh"
REPORT = plane.REPORT / "joint"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "model_receipt.json"
READ = plane.source.reference.trial.read


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    qk_path = head.REPORT / "head_aligned_model_receipt.json"
    vo_path = FRESH / "guarded.json"
    qk, vo = READ(qk_path), READ(vo_path)
    qk_build = head.REPORT / "construction.json"
    verify(qk_build, qk["construction_sha256"])
    verify(FRESH / "export_protocol.json", vo["protocol_sha256"])
    qk_keys = READ(qk_build)["artifacts"]["head_aligned"]["changed_keys"]
    vo_keys = vo["modified"]
    axes = (("q_proj", "k_proj"), ("v_proj", "o_proj"))
    for keys, components in zip((qk_keys, vo_keys), axes, strict=True):
        expected = {f"model.layers.{i}.self_attn.{v}.weight" for i in range(32) for v in components}
        if set(keys) != expected:
            raise ValueError("Composition would affect a tensor outside its frozen component")
    fixed = plane.freeze()
    pins = (Path(__file__), head.LOCK, qk_path, qk_build, vo_path, FRESH / "export_protocol.json",
            FRESH / "panel_protocol.json", plane.LOCK)
    REPORT.mkdir(parents=True, exist_ok=True)
    p = {"pins": {str(f): sha(f) for f in pins}, "base": fixed["sources"]["mixed"],
         "parameters": fixed["parameters"], "components": {"head_qk": qk["model"], "guarded_vo": vo["model"]},
         "written_keys": {"head_qk": qk_keys, "guarded_vo": vo_keys},
         "scope": "Four-factor comparison on the exact same shared new panel: plain, head Q/K, guarded "
                  "V/O, and their byte-level disjoint composition. Compare the compound candidate with both "
                  "components and measure their interaction. This protocol reads no completion or score "
                  "files. Weight construction uses zero added inputs or model evaluation."}
    write_json(LOCK, p)
    return p


def compose():
    p = freeze()
    if OUT.is_file():
        receipt = READ(OUT)
        verify(LOCK, receipt["protocol_sha256"])
        for name, digest in receipt["model"]["shards"].items():
            verify(Path(receipt["model"]["path"]) / name, digest)
        return
    load = plane.source.reference.Checkpoint
    with ExitStack() as stack:
        original = load(stack, p["base"])
        overrides = {}
        changed_counts = {}
        for role, spec in p["components"].items():
            module = load(stack, spec)
            keep = set(p["written_keys"][role])
            if set(module.index) != set(original.index):
                raise ValueError(f"Physical tensor sets differ in {role}")
            distinct = []
            for key in original.index:
                candidate, plain = module.tensor(key), original.tensor(key)
                changed = not torch.equal(candidate.view(torch.int16), plain.view(torch.int16))
                if key in keep:
                    overrides[key] = candidate
                    if changed:
                        distinct.append(key)
                elif changed:
                    raise ValueError(f"Component {role} modified another tensor: {key}")
            changed_counts[role] = len(distinct)
        model = plane.write_model(original, overrides, Path(p["base"]["path"]),
                                  "head_plus_guarded_ov", p["parameters"])
    write_json(OUT, {"protocol_sha256": sha(LOCK), "model": {k: model[k] for k in ("path", "shards")},
                     "parameters": model["parameters"], "changed_tensor_counts": changed_counts,
                     "inherited_other_tensors": model["identical_other_tensors"]})


if __name__ == "__main__":
    compose()
