"""Run the frozen centered-grid fit with the audited incumbent export source."""

import sys
from pathlib import Path
from unittest.mock import patch

from scripts import olmo3_graft_centered_grid as grid
from scripts.ifeval_run import sha, write_json


def main():
    core = grid.core
    prior = core.prior
    publish = prior.publish
    incumbent = prior.READ(core.graft.MODEL)
    original = prior.pinned(core.graft.FIT)
    if original["pins"].get(str(core.graft.MODEL)) != sha(core.graft.MODEL):
        raise ValueError("The centered export source must be the pinned physical incumbent")

    def publish_from_incumbent(plan, role, rows, metadata):
        if role != grid.ROLE or "models" in plan:
            raise ValueError("Unexpected centered export request")
        plan = plan | {"models": {prior.CHILD: incumbent}}
        return publish(plan, role, rows, metadata | {"corrected_centered_export_source": True})

    with patch.object(prior, "publish", publish_from_incumbent):
        grid.main()
    if sys.argv[1] == "fit":
        paths = (Path(__file__), core.graft.MODEL, grid.LOCK, grid.FIT, grid.MODEL)
        write_json(grid.REPORT / "export_source.json", {"pins": {str(path): sha(path) for path in paths}})


if __name__ == "__main__":
    main()
