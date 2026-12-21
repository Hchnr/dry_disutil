"""Outcome-agnostic operation-level follow-up on the pre-existing locked fact pairs."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo31_arithmetic_operation_fork as branch
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = branch.REPORT / "local_operation", branch.WORK / "local_operation"
LOCK = REPORT / "protocol.json"
READ = branch.READ


def freeze():
    base = branch.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for path, tag in p["pins"].items():
            verify(path, tag)
        return p
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    pins = (Path(__file__), Path(branch.__file__), branch.LOCK, branch.CASES, branch.REPORT / "selection_dev.json")
    p = base | {"pins": {str(f): sha(f) for f in pins}, "parent_protocol_sha256": sha(branch.LOCK),
                "scope": "Follow-up motivated by the development gate returning zero paired complete rescues. "
                         "Use the already sealed fact pairs and freeze before reading either confirmation result. "
                         "Enroll the first truly evaluated signed adjustment if it lies on a shared one-token "
                         "operator boundary. Whole-answer scores do not affect selection. Prioritize first events "
                         "with the wrong target sign, then correct same-fact mirrors with a verified first "
                         "equation in both requests, at most four underlying cases per split and one per "
                         "family first. Use the exact native prefix before the sign, for both teachers and "
                         "both requests. The already witnessed operand stays in the common history, while no "
                         "operator, right operand, answer number or EOS is injected. Use complete free native "
                         "generation plus the first free true arithmetic relation. The exercise cannot promote "
                         "a static fit and the original development and confirmation gates are unchanged."}
    write_json(LOCK, p)
    print("Operation-only follow-up sealed", sha(LOCK), flush=True)
    return p


@contextmanager
def isolated():
    with patch.multiple(branch, REPORT=REPORT, WORK=WORK, LOCK=LOCK, freeze=freeze, pick=registered):
        yield


def registered(_p, split):
    path, ref = WORK / f"selected_{split}.json", REPORT / f"selection_{split}.json"
    saved = READ(ref)
    verify(LOCK, saved["protocol"])
    verify(path, saved["sha256"])
    for name, digest in saved["inputs"].items():
        verify(name, digest)
    return READ(path)


def prepare(p, split):
    raw, receipt = WORK / f"selected_{split}.json", REPORT / f"selection_{split}.json"
    if receipt.exists():
        return registered(p, split)
    rows = READ(branch.CASES)[split]
    original = {role: branch.packet(p, role, f"natural_{split}") for role in branch.ROLES}
    tok = branch.tokenize(p, branch.STUDENT)
    donor = branch.tokenize(p, branch.DONOR)
    info = {q["id"]: branch.scored(q, original[branch.STUDENT][q["id"]], tok) for q in rows}
    options = []
    for q in rows:
        case, peer = q["id"], q["peer"]
        result = info[case]
        if not result["equations"] or not all(original[r][k]["tokens"] for k in (case, peer) for r in branch.ROLES):
            continue
        op = result["equations"][0]
        if not op["true_equality"]:
            continue
        pivot = branch.available(original[branch.STUDENT][case], result | {"case": q}, op, tok, p)
        if not pivot:
            continue
        wrong = op["sign"] != q["sign"]
        peer_ops = info[peer]["equations"]
        both = bool(peer_ops and peer_ops[0]["true_equality"] and peer_ops[0]["sign"] != q["sign"])
        if not (wrong or both):
            continue
        pivot["earliest"] = None
        if any(donor.id_to_token(i) != tok.id_to_token(i) for i in pivot["prefix"] + list(pivot["options"].values())):
            raise ValueError("Copied numerical history is incompatible with the donor's tokenizer")
        options.append({"pair": q["pair"], "original": case, "peer": peer, "family": q["family"],
                        "kind": "opposite_first_equation" if wrong else "certified_correct_first_control",
                        "peer_first_target_correct": both, "operator": pivot})
    options.sort(key=lambda item: (item["kind"] != "opposite_first_equation",
                                  not item["peer_first_target_correct"],
                                  branch.handoff.order("operation-only/" + item["original"])))
    front, used, prefix = {}, set(), []
    for option in options:
        if option["pair"] in used:
            continue
        used.add(option["pair"])
        front.setdefault(option["family"], option["pair"])
        prefix.append(option)
    prefix.sort(key=lambda x: (x["kind"] != "opposite_first_equation", front[x["family"]] != x["pair"]))
    selected = prefix[:4]
    paths = tuple(branch.REPORT / f"{r}_natural_{split}.json" for r in branch.ROLES)
    with isolated():
        for role in branch.ROLES:
            branch.packet(p, role, f"natural_{split}", original[role])
    branch.PRIVATE(raw, selected)
    write_json(receipt, {"protocol": sha(LOCK), "sha256": sha(raw), "inputs": {str(x): sha(x) for x in paths},
                        "candidates": len(prefix), "selected": [{k: x[k] for k in (
                            "original", "peer", "family", "kind", "peer_first_target_correct")} for x in selected]})
    print(split, "local operator witnesses", len(prefix), READ(receipt)["selected"], flush=True)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "prepare", "replay", "score"))
    parser.add_argument("--split", choices=branch.SPLITS, default="dev")
    parser.add_argument("--role", choices=branch.ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    plan = freeze()
    if args.action == "prepare":
        prepare(plan, args.split)
    elif args.action in {"replay", "score"}:
        with isolated():
            if args.action == "replay":
                branch.replay(args.role, args.split, args.device)
            else:
                branch.result(args.split)
