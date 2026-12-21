"""Compare frozen OLMo 3 checkpoints on the independently reserved C4 hosts."""

import argparse
import json
from pathlib import Path

from olmo_bpe_weight_trim import source_plan
from report_query_frontier import relative
from report_query_frontier import save as save_table

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run


def run(args):
    plan = source_plan(args.plan)
    task = plan["task"]
    results = {}
    reference = None
    for name, spec in plan["models"].items():
        folder = args.results / name / name
        record, data = read_run(folder)
        if (record["checkpoint"] != spec["checkpoint"] or record["parameters"] != spec["parameters"]
                or record["data"][task]["sha256"] != plan["inputs_sha256"]
                or record["protocol"] != plan["protocol"]):
            raise ValueError(f"Unexpected checkpoint or scoring protocol for {name}")
        for file, digest in spec["weights"].items():
            if sha256(Path(spec["checkpoint"]) / file) != digest:
                raise ValueError(f"Changed weights for {name}")
        identifiers = [(row["id"], row["tokens"]) for row in data[task]]
        if reference is not None and identifiers != reference:
            raise ValueError(f"Unpaired target tokens for {name}")
        reference = identifiers
        results[name] = data[task]
    summaries = []
    pairs = [(name, "teacher") for name in results if name != "teacher"]
    pairs.append(("transfer5529", "anchor5098"))
    for name, baseline in pairs:
        ppl, delta, low, high = relative(results[name], results[baseline])
        summaries.append({"name": name, "reference": baseline, "documents": len(results[name]),
                          "ppl": ppl, "change_percent": delta, "lower": low, "upper": high})
        print(name, baseline, delta, low, high, flush=True)
    save_table(args.plan.parent / "summary.csv", summaries)
    save_table(args.plan.parent / "per_document.csv", [{"name": name, **row}
               for name, rows in results.items() for row in rows])
    (args.plan.parent / "decision.json").write_text(json.dumps({"plan_sha256": sha256(args.plan),
          "local_pass": {row["name"]: row["upper"] <= 2 for row in summaries if row["reference"] == "teacher"},
          "scope": "Supplementary zero-calibration C4 result. Previous cohort decisions are unchanged."}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo3_reserved_c4_hosts/plan.json"))
    parser.add_argument("--results", type=Path, default=Path("results/olmo3_reserved_c4_hosts"))
    run(parser.parse_args())
