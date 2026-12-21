"""Use the original assertion-corrected replay for the qualified refitted support."""

from unittest.mock import patch

from scripts import eval_olmo3_sparse_comparison_effect as shared
from scripts import olmo3_compile_comparison_refit as refit


def run():
    report, work = refit.REPORT / "revealed_transfer", refit.WORK / "revealed_transfer"
    with patch.multiple(shared, REPORT=report, WORK=work, LOCK=report / "protocol.json", OUTCOME=report / "outcome.json"), \
            patch.multiple(shared.sparse, FIT=refit.FIT, RELOAD=refit.RELOAD, FREE=refit.FREE,
                            MODEL=refit.MODEL, ROLE=refit.ROLE):
        return shared.evaluate()


if __name__ == "__main__":
    run()
