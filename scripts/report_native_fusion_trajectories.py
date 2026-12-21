"""Report the sealed formal study with simultaneous intervals in percentage points."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import eval_native_fusion_trajectories as study
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


def report():
    study.freeze()
    with TemporaryDirectory(prefix="drydistill-native-fusion-units-") as temp:
        temporary = Path(temp)
        with patch.object(study, "REPORT", temporary):
            study.report()
        original = temporary / "scores.json"
        values = read_json(original)
        unit_audit = {"locked_scorer_sha256": sha(Path(study.__file__)), "reporter_sha256": sha(Path(__file__)),
                      "unpublished_pre_correction_sha256": sha(original),
                      "correction": "bootstrap returns percentage-point differences. The simultaneous quantile "
                                    "column in the original reporter multiplied by 100 again. Divide that column "
                                    "only by 100 to restore percentage points. Runs and paired intervals unchanged."}
    verify(study.LOCK, values["protocol_sha256"])
    for table in values["scores"].values():
        for comparisons in table["paired"].values():
            for metrics in comparisons.values():
                for metric in metrics.values():
                    limits = [x / 100 for x in metric["simultaneous_95_pp"]]
                    ordinary = metric["paired_95_pp"]
                    if not limits[0] <= ordinary[0] <= ordinary[1] <= limits[1]:
                        raise ValueError("The family-wise interval must contain the ordinary interval")
                    metric["simultaneous_95_pp"] = limits
    values["unit_audit"] = unit_audit
    write_json(study.REPORT / "scores.json", values)


if __name__ == "__main__":
    report()
