"""Bind the new selection rule to the same raw-byte development inputs."""

from pathlib import Path

from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import source_plan

from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ROOT = Path("reports/query_compact/olmo3_bpe_context_envelope")


def seal():
    construction_path = ROOT / "plan.json"
    spec = source_plan(construction_path)
    receipt_path = ROOT / "construction.json"
    receipt = read_json(receipt_path)
    previous_root = Path(spec["earlier_experiment"]).parent
    prior_path = previous_root / "development/plan.json"
    previous = source_plan(prior_path)
    previous_scores = previous_root / "development/per_document.csv"
    model = Path(spec["output"])
    registration = read_json(model / "mapping.json")
    plan_id = file_hash(construction_path)
    if (registration["plan_sha256"], registration["model_sha256"]) != (plan_id, receipt["model_sha256"]):
        raise ValueError("The new tokenizer model was not exported under the frozen rule")
    candidate = {"path": str(model), "encoding": "visibility", "reindexed": True,
                 "parameters": registration["parameters"], "files": {name: file_hash(model / name) for name in (
                     "config.json", "mapping.json", "visibility.json", "merge_graph.json"
                 )} | {"model.safetensors": receipt["model_sha256"]}}
    copied = ("corpora", "byte_limit", "context", "tokens_per_batch")
    pins = [construction_path, receipt_path, prior_path, previous_scores, Path(__file__),
            Path("scripts/score_olmo_ascii_bpe.py"), Path("scripts/score_olmo_wmt_bpe.py")]
    tests = {name: {"path": str(previous_scores), "name": old}
             for name, old in (("teacher", "teacher"), ("direct", "direct"), ("anchor", "prior6937"))}
    result = {key: previous[key] for key in copied} | {
        "models": {"teacher": previous["models"]["teacher"], "ascii": candidate}, "cached_scores": tests,
        "pairs": [["ascii", name] for name in tests], "checksums": {str(path): file_hash(path) for path in pins},
    }
    out = ROOT / "development/plan.json"
    if out.is_file():
        if read_json(out) != result:
            raise ValueError("The scoring plan changed")
    else:
        dump(out, result)


if __name__ == "__main__":
    seal()
