"""Replay the activation-selected checkpoint on the frozen held attention inputs."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import audit_olmo31_rope_rank_reconstruction as audit
from scripts import olmo31_activation_selected_rank as selected
from scripts.ifeval_run import sha, write_json


def run(gpu):
    artifact = SimpleNamespace(
        freeze=selected.freeze, CALC=selected.BUILD, LOCK=selected.LOCK, WORK=selected.WORK,
        evaluation=selected.controls,
    )
    reader = audit.READ

    def read(path):
        value = reader(path)
        if Path(path) == selected.BUILD:
            return value | {"exported": selected.ROLE in value["models"]}
        return value

    outcome = selected.REPORT / "held_native_response.json"
    with patch.multiple(audit, experiment=artifact, ROLE=selected.ROLE, OUT=outcome, READ=read):
        audit.run(gpu)
    result = reader(outcome)
    result["pins"][str(Path(__file__))] = sha(Path(__file__))
    write_json(outcome, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
