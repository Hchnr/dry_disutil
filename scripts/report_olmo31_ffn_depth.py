"""Read the registered result paths without changing the frozen generation runner."""

from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo31_ffn_depth as audit


def main():
    read_json = audit.read_json
    # JSON stores the original result paths as strings. The frozen loader expects Path.
    with patch.object(audit, "read_json", new=lambda path: read_json(Path(path))):
        audit.report()


if __name__ == "__main__":
    main()
