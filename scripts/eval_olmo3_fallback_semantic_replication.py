"""Reuse the frozen syntax-window protocol for a second independent author."""

import argparse
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import audit_olmo3_fallback_semantic_windows as protocol
from scripts import olmo3_fallback_semantic_author_second as author
from scripts.ifeval_run import sha, verify, write_json

study, prior, driver = protocol.study, protocol.prior, protocol.driver
LOCK, OUT = [study.receipt(f"semantic_windows_replication_{tag}") for tag in ("protocol", "paired")]
ROSTER = study.WORK / "semantic_windows_second_author.json"
ORIGINAL_LOCK, ORIGINAL_ROSTER = protocol.LOCK, protocol.ROSTER
ORIGINAL_RAW, REPLICATION_RAW = "semantic_windows_blind_raw", "semantic_windows_replication_raw"


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(ROSTER, plan["roster_sha256"])
        if plan["gpu"] != gpu:
            raise ValueError("The frozen replication GPU changed")
        return plan
    original_hash = sha(ORIGINAL_LOCK)
    config = prior.READ(ORIGINAL_LOCK)
    verify(ORIGINAL_ROSTER, config["roster_sha256"])
    earlier = [q for p in (study.SOURCE, study.HELD, protocol.coverage.ROSTER, ORIGINAL_ROSTER) for q in prior.READ(p)]
    names, texts = {q["function"] for q in earlier}, {driver.normalize(q["question"]) for q in earlier}
    tok = Tokenizer.from_file(str(Path(config["model"]["path"]) / "tokenizer.json"))
    cases = []
    for item in author.prospective():
        row = {k: v for k, v in item.items() if k != "oracle"}
        norm = driver.normalize(row["question"])
        if (row["function"] in names or norm in texts or len(set(row["tests"])) != 8 or
                not driver.scoring.source.panel.program_score(row, f"```python\n{item['oracle']}\n```")[0]):
            raise ValueError(f"Replication exercise violates fresh oracle constraints: {row['id']}")
        names.add(row["function"])
        texts.add(norm)
        prompt = prior.OLD.prior.code_prompt(row)
        cases.append(row | {"prompt": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids})
    if len(cases) != 4 or len({r["id"] for r in cases}) != 4:
        raise ValueError("Exactly four distinct cases are required for true native B4")
    driver.scoring.source.fixed.reserved.write_private(ROSTER, cases)
    files = (Path(__file__), Path(author.__file__), Path(protocol.__file__), protocol.SOURCE, protocol.DIRECTIONS)
    result = config | {"pins": {str(p): sha(p) for p in files} | {str(ORIGINAL_LOCK): original_hash},
                       "gpu": gpu, "roster_sha256": sha(ROSTER),
                       "scope": "Second independent four-case cohort. Reuse the source-only teacher directions and the "
                                "first preregistered protocol verbatim. No first-role metrics inform the replication."}
    write_json(LOCK, result)
    return result


def run(gpu):
    freeze(gpu)
    store, receipt = study.store, study.receipt

    def raw_name(key):
        return REPLICATION_RAW if key == ORIGINAL_RAW else key

    def save(key, value, dependencies):
        return store(raw_name(key), value, dependencies)

    def locate(key):
        return receipt(raw_name(key))

    with (patch.multiple(protocol, LOCK=LOCK, OUT=OUT, ROSTER=ROSTER, seal_blind=freeze),
          patch.multiple(study, store=save, receipt=locate)):
        return protocol.blind(gpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    print((freeze if args.freeze_only else run)(args.gpu), flush=True)
