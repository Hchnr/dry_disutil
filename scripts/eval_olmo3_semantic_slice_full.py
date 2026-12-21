"""Full-program control for paired reverse-slice specification completions."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_semantic_scaffold_transfer as local
from scripts.ifeval_run import sha, verify, write_json

panel, probe, BASE = local.panel, local.probe, local.BASE
REPORT, WORK = BASE.REPORT / "semantic_slice_full_transfer", BASE.WORK / "semantic_slice_full_transfer"
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"


def freeze():
    p = local.freeze()
    if LOCK.exists():
        q = probe.fit_read(LOCK)
        for f, digest in q["pins"].items():
            verify(f, digest)
        verify(CASES, q["case_sha256"])
        return q
    tok = Tokenizer.from_file(str(Path(p["roles"]["mixed"]["path"]) / "tokenizer.json"))
    rows = probe.fit_read(local.CASES)
    for r in rows:
        question = r["question"]
        heading = r["prefix"].splitlines()[0]
        r["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block "
                       f"with the complete function and no discussion.\n\n{question}\n\n"
                       f"Required signature: {heading}\n\nWrite the complete implementation now.\n")
        r["input_ids"] = tok.encode(r["prompt"], add_special_tokens=False).ids
        if len(r["input_ids"]) > p["prompt_width"]:
            raise ValueError("A new independent full prompt exceeds the same fixed prefill width")
        del r["prefix"]
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    q = {k: p[k] for k in ("roles", "prompt_width", "batch", "cap", "stops", "parameters", "n")}
    q.update(case_sha256=sha(CASES), pins={str(f): sha(f) for f in (Path(__file__), Path(local.__file__), local.LOCK,
                                                                   local.CASES, Path(panel.__file__))},
             scope="Full native whole-function counterpart of the seeded slice test, fixed before reading suffix "
                   "outputs. Same paired tasks, function signatures, numeric fixtures and model budgets. "
                   "No given implementation prefix, no reranking, reruns or prior held prompts.")
    write_json(LOCK, q)
    return q


@torch.inference_mode()
def run(role, device):
    p = freeze()
    rows = probe.fit_read(CASES)
    spec = p["roles"][role]
    net = panel.prior.load(spec, device)
    if sum(q.numel() for q in net.parameters()) != p["parameters"]:
        raise ValueError("The standard model changed parameter class")
    tokenizer = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    if any(tokenizer.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in rows):
        raise ValueError("Different actual teacher input token coordinates")
    records = []
    with decoder_layer_rope():
        runner = panel.decoder(net, p)
        for i in range(0, len(rows), p["batch"]):
            witness = BASE.common.WitnessTokenizer(tokenizer)
            units = [(r, r["input_ids"], p["cap"]) for r in rows[i:i+p["batch"]]]
            for q, text, count, end in runner.generate(units, p["stops"], witness, lambda *_: False):
                tokens = list(witness.ids)
                if count != len(tokens) or tokenizer.decode(tokens, skip_special_tokens=False) != text:
                    raise ValueError("Full source witness mismatch")
                records.append({"id": q["id"], "tokens": tokens, "finish": end} | panel.all_grades(q, text, end))
            print(role, "complete full free programs", len(records), "/", len(rows), flush=True)
    if {r["id"] for r in records} != {q["id"] for q in rows} or len(records) != len(rows):
        raise ValueError("A fixed program case disappeared from its native run")
    file = WORK / f"{role}.json"
    probe.safety.reserved.write_private(file, {"rows": records})
    write_json(REPORT / f"{role}_completion.json", {"protocol_sha256": sha(LOCK), "model": spec,
                                                    "path": str(file), "sha256": sha(file), "n": len(records)})


def stats():
    p = freeze()
    cases = {r["id"]: r for r in probe.fit_read(CASES)}
    arms, counts = {}, {}
    for role in p["roles"]:
        q = probe.fit_read(REPORT / f"{role}_completion.json")
        verify(LOCK, q["protocol_sha256"])
        verify(q["path"], q["sha256"])
        arm = {r["id"]: r for r in probe.fit_read(q["path"])["rows"]}
        if set(arm) != set(cases):
            raise ValueError("Incomplete whole-function role")
        arms[role] = arm
        counts[role] = {"n": len(arm), "strict": sum(r["own_strict"] for r in arm.values()),
                        "raw": sum(r["own"] for r in arm.values()), "eos": sum(r["finish"] == "eos" for r in arm.values()),
                        "peer_only": sum(r["peer_strict"] and not r["own"] for r in arm.values()),
                        "strict_pair": sum(arm[i]["own_strict"] and arm[x["peer"]]["own_strict"]
                                           for i, x in cases.items() if x["variant"] == 0)}
    eligible = []
    for i, r in cases.items():
        current = arms["mixed"][i]
        if current["own"] or not current["peer_strict"]:
            continue
        for donor in ("think", "anchor"):
            same = arms[donor][i]
            opposite = arms[donor][r["peer"]]
            if same["own_strict"] and not same["peer"] and opposite["own_strict"] and not opposite["peer"]:
                eligible.append({"id": i, "donor": donor, "family": r["family"], "style": r["style"]})
    d = {"protocol_sha256": sha(LOCK), "stats": counts, "eligible_full_causal_cases": eligible}
    write_json(REPORT / "result.json", d)
    print(d, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "stats"))
    cli.add_argument("--role", choices=panel.ROLES)
    cli.add_argument("--device", default="cuda:0")
    a = cli.parse_args()
    if a.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif a.action == "run":
        run(a.role, a.device)
    else:
        stats()
