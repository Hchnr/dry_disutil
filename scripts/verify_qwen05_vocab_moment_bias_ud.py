"""Audit an archived UD replication after a sibling protocol moved to its initial-version path."""

from pathlib import Path

from scripts import confirm_qwen05_vocab_moment_bias_ud as frozen
from scripts.ifeval_run import sha, verify


RELOCATED = frozen.moment.ROOT / "streamed_full_vocab" / "protocol.json"
ARCHIVE = RELOCATED.with_name("nondeterministic_protocol.json")


def verify_locked_path(path, expected):
    path = Path(path)
    if path == RELOCATED and sha(path) != expected:
        verify(ARCHIVE, expected)
    else:
        verify(path, expected)


def main():
    frozen.verify = verify_locked_path
    protocol = frozen.freeze()
    summary = frozen.base.read(frozen.ROOT / "summary.json")
    verify(frozen.LOCK, summary["protocol_sha256"])
    item = frozen.ROOT / "per_item.json"
    verify(item, summary["per_item_sha256"])
    observed = frozen.base.read(item)
    verify(frozen.LOCK, observed["protocol_sha256"])
    frozen.compare(protocol, observed["arms"], summary["runtime"])


if __name__ == "__main__":
    main()
