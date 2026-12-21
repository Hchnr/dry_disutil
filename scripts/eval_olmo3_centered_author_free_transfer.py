"""Resolve the original author-panel alias for the qualified first-graft model."""

from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo3_centered_graft_free_transfer as paired


def main():
    paired.evaluate(paired.paraphrase)
    original = paired.source_output
    registration = paired.prior.pinned(paired.author.JOINT)
    if Path(registration["model_receipt"]).resolve() != paired.graft.MODEL.resolve():
        raise ValueError("The original author-panel alias does not identify the exact first-graft package")

    def resolve(source, role, shape, protocol, cases):
        if source is paired.author and role == paired.graft.ROLE:
            role = registration["role"]
        return original(source, role, shape, protocol, cases)

    with patch.object(paired, "source_output", resolve):
        paired.evaluate(paired.author)


if __name__ == "__main__":
    main()
