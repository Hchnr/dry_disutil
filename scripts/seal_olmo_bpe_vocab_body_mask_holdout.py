"""Register the unchanged mask-only entity for prospective external confirmation."""

from pathlib import Path

from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import compare, source_plan
from report_olmo_bpe_joint import scores
from report_query_frontier import save
from score_olmo_bpe_vocab_body_exchange import WIKI, register, write_lock

from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ROOT = Path("reports/query_compact/olmo3_bpe_vocab_body_channel_swaps")
OLD = ROOT.parent / "olmo3_bpe_context_envelope/opus_validation/plan.json"


def main():
    method_path = ROOT / "plan.json"
    export_path = ROOT / "construction.json"
    actual = read_json(export_path)
    method = source_plan(method_path)
    frozen = source_plan(ROOT / "development/plan.json")
    combined = read_json(ROOT / "development/decision.json")
    if combined["qualified"] or actual["plan_sha256"] != file_hash(method_path):
        raise ValueError("The original combination and the mask-only replication have different stage identities")
    candidate = register(Path(method["sliced_output"]), actual["sliced_model_sha256"], actual["parameters"])
    teacher = scores(ROOT / "development/per_document.csv")
    pins = [method_path, export_path, ROOT / "development/decision.json", ROOT / "development/per_document.csv",
            Path(__file__), Path("scripts/score_olmo_wmt_bpe.py"), WIKI, OLD]
    summary = []
    for subgroup in ("english", "opus"):
        local = ROOT / "ablation" / subgroup
        lock = local / "plan.json"
        score_path = local / "ascii.json"
        variant = source_plan(lock)
        data = read_json(score_path)
        if data["plan_sha256"] != file_hash(lock) or variant["models"]["ascii"] != candidate:
            raise ValueError("The evaluated mask-only model differs from the exported checkpoint")
        pins.extend((lock, score_path))
        for cohort, rows in data["corpora"].items():
            bpb, change, lo, hi = compare(rows, teacher["teacher", cohort])
            summary.append({"cohort": cohort, "relative_bpb_percent": change, "lower": lo, "upper": hi, "bpb": bpb})
    bounds = {r["cohort"]: r["upper"] for r in summary}
    if set(bounds) != set(frozen["corpora"]) or max(bounds.values()) > 2:
        raise ValueError("The eight comparable development bounds of the mask-only snapshot do not pass")
    out = ROOT / "wiki40b_mask_only"
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "selection.csv"
    save(summary_path, summary)
    receipt = out / "selection.json"
    dump(receipt, {"selected_after_observing_development_ablation": True,
          "combined_intervention_retains_failed_decision": True, "development_max_95_upper_percent": max(bounds.values()),
          "development_bounds_percent": bounds, "selected_model_sha256": actual["sliced_model_sha256"],
          "selection_csv_sha256": file_hash(summary_path)})
    manifest = read_json(WIKI)
    if manifest["split"] != "test" or len(manifest["cohorts"]) != 6:
        raise ValueError("The prospective Wiki-40B benchmark changed")
    checks = {str(path): file_hash(path) for path in (*pins, receipt, summary_path)}
    corpora = {}
    for name, spec in manifest["cohorts"].items():
        checks[spec["path"]] = spec["sha256"]
        corpora[name] = {key: spec[key] for key in ("path", "documents")}
    prior = source_plan(OLD)["models"]["ascii"]
    protocol = {"models": {"teacher": frozen["models"]["teacher"], "anchor": prior, "ascii": candidate},
                "corpora": corpora, "byte_limit": manifest["byte_limit"], "context": 4096, "tokens_per_batch": 8192,
                "checksums": checks, "pairs": [["ascii", "teacher"], ["ascii", "anchor"], ["anchor", "teacher"]]}
    write_lock(out / "plan.json", protocol)
    print("Mask-only development upper bounds", bounds, flush=True)


if __name__ == "__main__":
    main()
