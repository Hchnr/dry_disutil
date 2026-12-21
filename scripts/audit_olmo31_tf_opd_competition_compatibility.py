"""Verify tokenizer compatibility without registering or running a model."""

from pathlib import Path
import math
import struct

from tokenizers import Tokenizer

from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = Path("reports/delta_geometry")
WORK = Path("/tmp/dry_disutil_20261218")
FIT = ROOT / "tf_opd_code31_reference"
REPORT = ROOT / "olmo31_verified_stub_branch/readout/competition_guard/tf_opd_compatibility"
PANELS = ("olmo31_independent_compact_code", "olmo31_compact_arithmetic_holdout")
ROLE = "tf_opd_10trace"


def header_inventory(shard):
    import json

    with shard.open("rb") as stream:
        width, = struct.unpack("<Q", stream.read(8))
        if not 0 < width < 2**21:
            raise ValueError("Invalid safetensors header size for the original export")
        metadata = json.loads(stream.read(width))
    tensors = {k: v for k, v in metadata.items() if k != "__metadata__"}
    dtypes = sorted({q["dtype"] for q in tensors.values()})
    params = sum(math.prod(q["shape"]) for q in tensors.values())
    return {"tensors": len(tensors), "dtypes": dtypes, "parameters": params}


def proof():
    raw, formal, calibration = FIT / "tf_opd.json", FIT / "formal_reference/checkpoint.json", FIT / "fit_verified.json"
    pkg, receipt = read_json(raw), read_json(formal)
    verify(raw, receipt["source_receipt_sha256"])
    if pkg["shards"] != receipt["source_shards"]:
        raise ValueError("The byte-exact formal pack cites a different 10-trace export")
    model = Path(receipt["path"])
    vocab = model / "tokenizer.json"
    verify(vocab, receipt["tokenizer_sha256"])
    verify(vocab, pkg["extra_files"]["tokenizer.json"])
    verify(model / "config.json", receipt["config_sha256"])
    weights = model / "model.safetensors"
    verify(weights, receipt["weights_sha256"])
    inventory = header_inventory(weights)
    if inventory != {"tensors": receipt["source_tensor_count"], "dtypes": ["BF16"],
                     "parameters": receipt["parameters"]}:
        raise ValueError("The formal export's BF16 inventory differs from the archived receipt")
    candidate = Tokenizer.from_file(str(vocab))
    checks = {}
    provenance = {str(f): sha(f) for f in (raw, formal, calibration, Path(__file__))}
    for name in PANELS:
        protocol = ROOT / name / "protocol.json"
        p = read_json(protocol)
        anchor = p["models"]["math_forward"]
        baseline_path = Path(anchor["path"]) / "tokenizer.json"
        verify(baseline_path, anchor["metadata"]["tokenizer.json"])
        rows = WORK / name / "cases.json"
        verify(rows, p["rows_sha256"])
        provenance[str(protocol)] = sha(protocol)
        tk = Tokenizer.from_file(str(baseline_path))
        if tk.get_vocab_size() != candidate.get_vocab_size():
            raise ValueError("Vocabulary sizes differ beyond the registered OLMo 3.1 coordinate layout")
        alias = [{"id": i, "panel_symbol": tk.id_to_token(i),
                   "artifact_symbol": candidate.id_to_token(i),
                   "panel_decode": tk.decode([i], skip_special_tokens=False),
                   "artifact_decode": candidate.decode([i], skip_special_tokens=False)}
                 for i in range(tk.get_vocab_size()) if tk.id_to_token(i) != candidate.id_to_token(i)]
        eos = [{"id": i, "panel": tk.decode([i], skip_special_tokens=False),
                "artifact": candidate.decode([i], skip_special_tokens=False)} for i in p["stops"]]
        prompts = [x for items in read_json(rows).values() for x in items]
        symbols = {q["id"] for q in alias}
        candidate_ok = sum(candidate.encode(q["prompt"], add_special_tokens=False).ids ==
                           q["input_ids"] for q in prompts)
        if any(tk.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in prompts):
            raise ValueError("The original registry no longer tokenizes to its own saved IDs")
        checks[name] = {"protocol_sha256": sha(protocol), "rows_sha256": p["rows_sha256"],
                        "panel_tokenizer_sha256": sha(baseline_path),
                        "sha_equal": sha(vocab) == sha(baseline_path),
                        "n": len(prompts), "artifact_equal_input_ids": candidate_ok,
                        "prompt_count_using_renamed_ids": sum(bool(symbols.intersection(q["input_ids"])) for q in prompts),
                        "vocab_size": tk.get_vocab_size(), "artifact_equal_eos": sum(q["artifact"] == q["panel"] for q in eos),
                        "eos": eos, "reserved_symbols_with_different_declaration": alias,
                        "baseline_parameter_counts": {r: q["parameters"] for r, q in p["models"].items()}}
    replay = pkg["replay_counts"]
    result = {"candidate_role_for_compatibility_only": ROLE, "pins": provenance, "packed_artifact": str(model),
        "source_weight_shards": pkg["shards"], "current_packed_weight_sha256": receipt["weights_sha256"],
        "config_sha256": receipt["config_sha256"], "tokenizer_sha256": sha(vocab), "inventory": inventory,
        "screened_trajectories": sum(x["attempted"] for x in replay.values()),
        "retained_by_domain": {key: x["retained"] for key, x in replay.items()},
        "fit_replayed_input_tokens": sum(x["fit_tokens"] for x in replay.values()),
        "backward_steps": pkg["backward_steps"], "panels": checks,
        "registration": {"uniform_tokenizer_required": True, "enrolled": False,
                         "reason": "The original TF-OPD artifact tokenizer SHA differs from both panels.",
                         "behavior_unmeasured": "The artifact may emit renamed IDs even though all frozen prompts and "
                                                "EOS coincide. Native decoded output and scoring may then differ."}}
    if any(x["sha_equal"] for x in checks.values()):
        raise ValueError("This finding is only for the frozen mismatch; no enrollment workflow is implemented")
    REPORT.mkdir(exist_ok=True, parents=True)
    out = REPORT / "compatibility.json"
    if out.exists() and read_json(out) != result:
        raise ValueError("The compatibility finding changed")
    if not out.exists():
        write_json(out, result)
    print(sha(out), {k: (v["artifact_equal_input_ids"], v["n"], len(v["reserved_symbols_with_different_declaration"]))
                     for k, v in checks.items()}, flush=True)


if __name__ == "__main__":
    proof()
