"""Frozen native same-input factorial comparison of safe standalone specifications."""

import argparse
import ast
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import olmo3_causal_late_margin_fit as prior
from scripts import olmo3_semantic_code_pairs as author
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = prior.probe, prior.probe.BASE
REPORT, WORK = BASE.REPORT / "semantic_code_pair_transfer", BASE.WORK / "semantic_code_pair_transfer"
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
ROLES = ("mixed", "think", "anchor")
WIDTH, CAP, BATCH = 256, 1280, 8


def key(text):
    return hashlib.sha256(f"standalone-semantic-pairs-v1/{text}".encode()).digest()


def reference(row):
    own = BASE.program_score(row, row["reference"])
    peer = BASE.program_score(row | {"tests": row["peer_tests"]}, row["reference"])
    if own != (True, "pass") or peer != (False, "wrong"):
        raise ValueError(f"Reference applicability varies incorrectly across peer specifications on {row['id']}")


def freeze():
    if LOCK.exists():
        d = probe.fit_read(LOCK)
        for f, digest in d["pins"].items():
            verify(f, digest)
        verify(CASES, d["case_sha256"])
        return d
    original = probe.freeze()
    roles = {"mixed": original["model"], "think": original["teachers"]["think"], "anchor": original["teachers"]["anchor"]}
    assets = Path(roles["mixed"]["path"])
    tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
    rows = sorted(author.fixtures(), key=lambda q: key(q["id"]))
    with ThreadPoolExecutor(8) as thread:
        list(thread.map(reference, rows))
    known = set()
    for r in rows:
        text = r["question"]
        if probe.safety.outside_scope(text):
            raise ValueError(f"Out-of-scope program specification {r['id']}")
        r["prompt"] = ("Implement the given offline Python function. Respond with one fenced Python code block "
                       f"containing the complete function, with no discussion.\n\n{text}\n\n"
                       f"Required signature: `{r['heading']}`\n\nGive the implementation now.\n")
        r["input_ids"] = tok.encode(r["prompt"], add_special_tokens=False).ids
        tokens = tuple(r["input_ids"])
        if len(tokens) > WIDTH or tokens in known:
            raise ValueError("One fixed prompt has incompatible shape or duplicate input")
        known.add(tokens)
        del r["reference"]
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    pins = (Path(__file__), Path(author.__file__), probe.LOCK, Path(BASE.__file__),
            Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/code_test.py"),
            Path("src/drydistill/_isolated_python.py"), assets / "tokenizer.json")
    d = {"pins": {str(p): sha(p) for p in pins}, "case_sha256": sha(CASES), "roles": roles, "prompt_width": WIDTH,
         "batch": BATCH, "cap": CAP, "stops": original["stops"], "parameters": BASE.PARAMETERS,
         "sizes": {"first": sum(r["style"] == "first" for r in rows),
                   "rewrite": sum(r["style"] == "rewrite" for r in rows)},
         "scope": "New pure offline functions only. Pair prompts differ only in the selected condition; same inputs "
                  "have four equal and six unequal expected outputs, validated in the isolated Python interpreter. "
                  "Rewrite cohort changes wording, function name and numeric fixtures, never seen by construction. "
                  "No earlier held outcome or prompt is selected or opened.",
         "primary": "Native BF16 fixed physical B8 and natural EOS for all complete program definitions. Evaluate "
                    "each generated program on its own and peer expectations against exactly the same inputs.",
         "local_causal_gate": "Only teacher complete own pass with peer fail, and mixed complete peer pass with own "
                              "fail. Candidate changes only the verified semantic operation; compare actual shared "
                              "teacher preference and natural full free replay from edited action. At least three "
                              "confirmed events across two independent semantic families before physical fit."}
    write_json(LOCK, d)
    return d


def prompts(style):
    return [r for r in probe.fit_read(CASES) if r["style"] == style]


def source(text):
    tail = text.rsplit("</think>", 1)[-1].strip()
    fenced = BASE.FENCED.findall(tail)
    snippet = fenced[-1].strip() if fenced else tail
    try:
        tree = ast.parse(snippet)
    except SyntaxError:
        return None
    return ast.dump(tree, include_attributes=False)


def decoder(model, p):
    return FixedShapeDecoder(model, batch=p["batch"], context=p["cap"] + p["prompt_width"], physical_batch=p["batch"],
                             prompt_bucket=p["prompt_width"], max_prompt=p["prompt_width"])


def all_grades(row, text, finish):
    own, why = BASE.program_score(row, text)
    peer, other = BASE.program_score(row | {"tests": row["peer_tests"]}, text)
    tree = source(text)
    return {"own": own, "peer": peer, "own_strict": own and finish == "eos", "peer_strict": peer and finish == "eos",
            "score": why, "peer_score": other, "tree_sha256": hashlib.sha256(tree.encode()).hexdigest() if tree else None}


@torch.inference_mode()
def run(role, style, device):
    p = freeze()
    spec = p["roles"][role]
    path = Path(spec["path"])
    net = prior.load(spec, device)
    if sum(w.numel() for w in net.parameters()) != p["parameters"]:
        raise ValueError("A model changed the native parameter class")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = prompts(style)
    if any(r["input_ids"] != tokenizer.encode(r["prompt"], add_special_tokens=False).ids for r in rows):
        raise ValueError("One role changes the shared prompt tokens")
    out = []
    with decoder_layer_rope():
        runner = decoder(net, p)
        for left in range(0, len(rows), p["batch"]):
            group = rows[left:left + p["batch"]]
            witness = BASE.common.WitnessTokenizer(tokenizer)
            queue = [(r, r["input_ids"], p["cap"]) for r in group]
            for q, text, count, end in runner.generate(queue, p["stops"], witness, lambda *_: False):
                ids = list(witness.ids)
                if len(ids) != count or tokenizer.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError("Native generated token stream does not reproduce the scored program")
                out.append({"id": q["id"], "tokens": ids, "finish": end} | all_grades(q, text, end))
            print("complete", role, style, len(out), "/", len(rows), flush=True)
    if len(out) != len(rows) or {r["id"] for r in out} != {r["id"] for r in rows}:
        raise ValueError("One fixed arm omitted a prespecified program")
    file = WORK / f"{role}_{style}.json"
    probe.safety.reserved.write_private(file, {"rows": out})
    write_json(REPORT / f"{role}_{style}_completion.json", {"protocol_sha256": sha(LOCK), "model": spec,
                                                             "path": str(file), "sha256": sha(file), "n": len(out)})
    print(role, style, "strict own", sum(x["own_strict"] for x in out),
          "peer-only", sum(x["peer_strict"] and not x["own"] for x in out), flush=True)


def results(role, style):
    receipt = probe.fit_read(REPORT / f"{role}_{style}_completion.json")
    verify(LOCK, receipt["protocol_sha256"])
    verify(receipt["path"], receipt["sha256"])
    return {r["id"]: r for r in probe.fit_read(receipt["path"])["rows"]}


def stats(style):
    freeze()
    arms = {role: results(role, style) for role in ROLES}
    rows = {r["id"]: r for r in prompts(style)}
    totals = {}
    for role, actual in arms.items():
        if set(actual) != set(rows):
            raise ValueError("A teacher and base did not generate all registered programs")
        strict_pairs = sum(actual[i]["own_strict"] and not actual[i]["peer"]
                           and actual[q["peer"]]["own_strict"] and not actual[q["peer"]]["peer"]
                           for i, q in rows.items() if q["variant"] == 0)
        copies = sum(actual[i]["tree_sha256"] is not None
                     and actual[i]["tree_sha256"] == actual[q["peer"]]["tree_sha256"]
                     for i, q in rows.items() if q["variant"] == 0)
        totals[role] = {"n": len(actual), "own_strict": sum(x["own_strict"] for x in actual.values()),
                        "own_raw": sum(x["own"] for x in actual.values()), "eos": sum(x["finish"] == "eos" for x in actual.values()),
                        "peer_only": sum(x["peer_strict"] and not x["own"] for x in actual.values()),
                        "both_strict_semantic_pair": strict_pairs, "identical_peers_ast": copies}
    admitted = []
    for i, r in rows.items():
        base = arms["mixed"][i]
        if base["own"] or not base["peer_strict"]:
            continue
        donors = [role for role in ("think", "anchor") if arms[role][i]["own_strict"] and not arms[role][i]["peer"]]
        if donors:
            admitted.append({"id": i, "peer": r["peer"], "style": style, "family": r["family"], "axis": r["axis"],
                             "donors": donors})
    out = {"protocol_sha256": sha(LOCK), "style": style, "roles": totals, "teacher_discriminates_mixed_peer_only": admitted}
    write_json(REPORT / f"{style}_stats.json", out)
    print(totals, "candidate causal pairs", admitted, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "stats"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--style", choices=("first", "rewrite"), default="first")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "run":
        run(args.role, args.style, args.device)
    else:
        stats(args.style)
