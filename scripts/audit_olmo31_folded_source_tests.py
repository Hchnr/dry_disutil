"""Rejudge original source outputs with separately validated boundary assertions."""

from scripts import olmo31_native_branch_fold as exp


def main():
    test_source = exp.REPORT.parent / "causal_decision_transfer/protocol.json"
    tests = {q["family"]: q["extra_tests"] for q in exp.trial.read(test_source)["stimuli"]["code"]
             if q["variant"] == "paraphrase"}
    cases = {q["id"]: q for q in exp.freeze()["discovery"]["code"]}
    evidence = exp.REPORT / "dense_causes.json"
    proof = exp.trial.read(evidence)
    dense = exp.WORK / "dense_raw.json"
    exp.io.verify(dense, proof["raw_sha256"])
    records = {"single_action_oracle": exp.trial.read(dense)["rows"]["code"]["substituted"]}
    sources = [test_source, evidence, dense]
    for mode in ("candidate", "retired", "permuted"):
        receipt = exp.REPORT / f"fold_{mode}_author.json"
        if receipt.exists():
            raw = exp.WORK / f"fold_{mode}_author_raw.json"
            exp.io.verify(raw, exp.trial.read(receipt)["raw_sha256"])
            records[mode] = exp.trial.read(raw)["construction"]["code"]
            sources.extend((raw, receipt))
    summary = {}
    for role, rows in records.items():
        results = {}
        for key, event in proof["events"].items():
            if event["domain"] != "code" or not event["verified"]:
                continue
            case, arm = cases[key], rows[key]
            original = exp.native.external.correct("code", case, arm["text"])
            stronger = exp.native.external.correct("code", case | {"tests": case["tests"] + tests[key]}, arm["text"])
            results[key] = {"original": list(original), "additional_semantic_coverage": list(stronger),
                            "added_assertions": len(tests[key]), "finish": arm["finish"]}
        summary[role] = {"case_results": results, "original_passes": sum(x["original"][0] for x in results.values()),
                         "extended_passes": sum(x["additional_semantic_coverage"][0] for x in results.values())}
    exp.io.write_json(exp.REPORT / "dense_extended_source_tests.json",
                      {"results": summary, "sources": {str(p): exp.io.sha(p) for p in sources}})
    print({role: [row["original_passes"], row["extended_passes"]] for role, row in summary.items()})


if __name__ == "__main__":
    main()
