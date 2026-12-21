"""Extend the archived EOS-only arithmetic continuations with prefix restoration checks."""

import argparse
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo31_archived_train_terminal as earlier
from scripts.ifeval_run import sha, verify, write_json

REPORT = earlier.REPORT / "budget_1536"
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
LIMIT = 1536
read = earlier.read


def checked():
    p = read(LOCK)
    for path, h in p["sources"].items():
        verify(Path(path), h)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    p = earlier.checked()
    proof = read(earlier.OUT)
    verify(earlier.LOCK, proof["protocol_sha256"])
    if not proof["matrix_valid"] or len(proof["cases"]) != 3:
        raise ValueError("Require the three previously validated native 512 trajectories")
    _, queue = earlier.older.seed_cases()
    length = max(len(c["input"]) + (LIMIT if c["row"]["id"] in p["targets"] else c["limit"]) for c in queue)
    ctx = ((length + 63) // 64) * 64
    files = (
        Path(__file__),
        Path(earlier.__file__),
        earlier.LOCK,
        earlier.OUT,
        *[Path(x) for x in p["sources"]],
    )
    report = p | {
        "sources": {str(f): sha(f) for f in files},
        "context": ctx,
        "previous_context": p["context"],
        "target_cap": LIMIT,
        "protocol_scope": "Same previous 80-case native schedule; enlarge only the three targets' horizon. Same larger "
        "context in both arms. Allow natural EOS in the baseline. In the paired arm, suppress EOS only for the three "
        "targets and only before 32 generated tokens. Establish same-new-context attribution with exact natural target "
        "output and live full BF16 logits checksum at the first suppressed terminal. Attribute an extension of the "
        "previous 512 run only if these conditions hold and both old EOS matrix and full old delayed 512-token prefix "
        "are bitwise reproduced. Separate fresh-budget pairs if the old prefix is not restored. No fitting.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, report)
    print("old terminal longer-cap lock", sha(LOCK), ctx, LIMIT, flush=True)
    return report


def diff_position(a, b):
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return diff if diff is not None else (None if len(a) == len(b) else min(len(a), len(b)))


@torch.inference_mode()
def run():
    p = checked()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    begin = monotonic()
    short = read(earlier.OUT)
    reference = {r["id"]: r for r in short["cases"]}
    _, queue = earlier.older.seed_cases()
    queue = [c | {"limit": LIMIT} if c["row"]["id"] in p["targets"] else c for c in queue]
    case_by_id = {c["row"]["id"]: c["row"] for c in queue}
    model_dir = Path(p["model"]["path"])
    for name, digest in p["model"]["shards"].items():
        verify(model_dir / name, digest)
    torch.cuda.set_device(p["device"])
    torch.manual_seed(p["seed"])
    torch.set_num_threads(4)
    model = earlier.older.load_model(model_dir, p["device"])
    if sum(x.numel() for x in model.parameters()) != earlier.older.independent.PARAMETERS:
        raise ValueError("Previously registered Code3.1 physical entity changed")
    tok = Tokenizer.from_file(p["tokenizer"])
    control, observed, control_probe = earlier.run_queue(p, model, tok, queue, False)
    archived = {
        r["id"]: r
        for r in earlier.older.rows_with_source(
            earlier.older.CODE_RAW, earlier.older.seed.CODE, p["archived_queue"]
        )
    }
    changed_natural = [
        uid
        for uid, r in control.items()
        if (r["tokens"], r["finish"]) != (archived[uid]["generated"], archived[uid]["finish"])
    ]
    if any(
        len(observed[uid]) != 1
        or control[uid]["finish"] != "eos"
        or len(control[uid]["tokens"]) >= p["early_cutoff"]
        for uid in p["targets"]
    ):
        write_json(
            OUT,
            {
                "protocol_sha256": sha(LOCK),
                "natural_logits": observed,
                "changed_natural": changed_natural,
                "failure": "A target no longer produced the early terminal condition in the enlarged-context control.",
            },
        )
        print("wrong enlarged-cache native baseline; stopped before interventions", flush=True)
        return
    print("larger-cache natural control", len(control), "changed archived rows", changed_natural, flush=True)
    delayed, changed, delay_probe = earlier.run_queue(p, model, tok, queue, True)
    rows = []
    for uid in p["targets"]:
        a, b = control[uid], delayed[uid]
        current = observed[uid][0]
        n = current["position"]
        qualified = bool(
            changed[uid]
            and changed[uid][0] == current
            and a["tokens"] == b["tokens"][:n]
            and len(b["tokens"]) > n
            and b["tokens"][n] == current["best_nonterminal"]
        )
        prev = reference[uid]
        prefix = prev["delay"]["tokens"]
        prefix_delta = diff_position(prefix, b["tokens"][: len(prefix)])
        restored = (
            qualified
            and (a["tokens"], a["finish"]) == (prev["control"]["tokens"], prev["control"]["finish"])
            and current == prev["interventions"][0]
            and prefix_delta is None
        )
        c = case_by_id[uid] | {"gold": case_by_id[uid]["answer"].replace(",", "")}
        rows.append(
            {
                "id": uid,
                "validated_in_same_extended_context": qualified,
                "exact_restoration_through_512": restored,
                "old_prefix_first_difference": prefix_delta,
                "old_intervention_matches_full_bf16": current == prev["interventions"][0],
                "control": earlier.prior.score(c, tok, a["tokens"], a["finish"]),
                "extended_delay": earlier.prior.score(c, tok, b["tokens"], b["finish"]),
                "control_terminal": current,
                "interventions": changed[uid],
            }
        )
    file = {
        "protocol_sha256": sha(LOCK),
        "previous_result_sha256": sha(earlier.OUT),
        "changed_natural": changed_natural,
        "control_preflight": control_probe,
        "delay_preflight": delay_probe,
        "rows": rows,
        "native_queue_tokens": {
            "control": sum(len(x["tokens"]) for x in control.values()),
            "delay": sum(len(x["tokens"]) for x in delayed.values()),
        },
        "elapsed_seconds": monotonic() - begin,
    }
    write_json(OUT, file)
    print(
        "long exact old-queue audit",
        sha(OUT),
        [
            (
                r["id"],
                r["validated_in_same_extended_context"],
                r["exact_restoration_through_512"],
                r["extended_delay"]["answer"],
                r["extended_delay"]["finish"],
                len(r["extended_delay"]["tokens"]),
            )
            for r in rows
        ],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    args = cli.parse_args()
    (freeze if args.stage == "freeze" else run)()
