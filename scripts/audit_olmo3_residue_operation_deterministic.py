"""Retry the unchanged residue operation release on deterministic CUDA."""

from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_residue_operation_replay as replay
from scripts.ifeval_run import sha, write_json


OUTCOME = replay.study.REPORT / "operation_replay_deterministic.json"
EXPLORATORY = replay.OUTCOME


def run():
    exploratory = replay.prior.pinned(EXPLORATORY)
    if any(data.get("arms") for family in exploratory["results"].values() for data in family.values()):
        raise ValueError("This retry is for an A/A failure before branches were evaluated")
    torch.use_deterministic_algorithms(True)

    def observed(path, result):
        result["pins"].update({str(f):sha(f) for f in (Path(__file__),Path(replay.__file__),EXPLORATORY)})
        result["settings"] = {"deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
                              "precision":"BF16", "controls":"Same full trajectory A/A requirement"}
        write_json(path,result)

    with patch.multiple(replay,OUTCOME=OUTCOME,write_json=observed):
        replay.run()


if __name__ == "__main__":
    run()
