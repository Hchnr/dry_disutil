"""Compare natural teacher actions after the same archived correct derivation."""

import argparse
import gc
import re
from pathlib import Path

import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_late_failure_and_fit_pool as prior
from scripts import audit_olmo31_rational_branch_scout as rational
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

POOL = prior.ROOT / "late_failure_fit_pool" / "protocol.json"
OUT = POOL.parent / "terminal_action"
LOCK = OUT / "protocol.json"
DEVICE = "cuda:0"
ROLES = ("fixed_masked", "code31", "math31")
PREVIEW, TAIL, MIN_SUPPORT = 16, 8, 3
MARKER = re.compile(
    r"^\s*(?:\*\*|#{1,4}\s*)?(?:(?:therefore|hence|thus|so),?\s+)?"
    r"(?:\\boxed\s*\{|(?:the\s+)?(?:final\s+)?answer\s*(?::|(?:is\b)))", re.I
)
read = prior.read


def write_frozen(path, payload):
    if path.exists() and read(path) != payload:
        raise ValueError(f"Existing diagnostic differs from the reproduced file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        write_json(path, payload)


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    pool = read(POOL)
    p = pool["math_native"]
    models = {**p["models"], "code31": pool["code_native"]["models"]["code"]}
    tok = prior.tokenizer(Path(models["fixed_masked"]["path"]) / "tokenizer.json")
    cases = []
    for row in pool["rows"]:
        if row["domain"] != "math":
            continue
        case, baseline = row["case"], row["archived"]["fixed_masked"]
        n = row["witness"]["tokens_through_witness"]
        if case["id"].endswith("0080"):
            # Use the initial derivation of n before the two LCM rechecks and
            # before its archived explicit final answer.
            n = prior.first_witness(tok, baseline["tokens"], "n is 2^2 * 3^2 = 4 * 9 = 36.")["tokens_through_witness"]
        prefix = baseline["tokens"][:n]
        if n < TAIL or p["cap"] - n < PREVIEW or set(prefix + case["input_ids"]).intersection(p["reserved_aliases"]):
            raise ValueError(f"Invalid same-causal-prefix contrast: {case['id']}")
        cases.append({"case": case, "prefix": prefix, "archived_fixed": baseline,
                      "prefix_exact": rational.judge(case, tok, prefix, "prefix")["exact"]})
    files = (Path(__file__), POOL, Path(rational.__file__), Path(native.__file__), Path("src/drydistill/olmo_decode.py"),
             *(Path(spec["path"]) / "tokenizer.json" for spec in models.values()))
    plan = {"sources": {str(f): sha(f) for f in files}, "models": models, "cases": cases,
            **{k: p[k] for k in ("batch", "context", "cap", "stops", "reserved_aliases")},
            "prefix_tail_teacher_forced_tokens": TAIL, "preview_tokens": PREVIEW,
            "natural_terminal_pattern": MARKER.pattern, "minimum_exactly_replayable_teacher_alternatives": MIN_SUPPORT,
            "rule": "On the same archived fixed input IDs run standard prefill and common forced tail, then each model "
                    "naturally generates a 16-token preview. Match fixed's entire preview exactly to the native archive. "
                    "Eligible other first token must differ, be non-stop/non-alias, contain no digit, and its teacher's "
                    "own unforced preview must newly start an explicit final statement. Prefer Math then Code. At least "
                    "three exact fixed preview matches with eligible alternatives are required. Compare fixed forced-own "
                    "vs exactly one alternative first token and normal continuation to the original cap, preserving all "
                    "input/archived history. Accept analysis only where the own control reproduces all archived tokens "
                    "and native finish. Use both original exact-rational and official MATH equivalence, with true EOS. "
                    "EOS rank and native actions are diagnostic; no forced EOS, no result digits, weights, blind or test."}
    write_frozen(LOCK, plan)
    print("frozen", LOCK, sha(LOCK), flush=True)
    return plan


def loaded(p, role):
    spec = p["models"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    model = load_checkpoint(root, DEVICE)
    if sum(w.numel() for w in model.parameters()) != rational.independent.PARAMETERS or model.dtype != torch.bfloat16:
        raise ValueError(f"Unexpected weight size or dtype for {role}")
    return model


def initial(p, dec, graph, items):
    prompts = [q["case"]["input_ids"] + q["prefix"][:-TAIL] for q in items]
    slots = list(range(len(items)))
    dec.prefill(prompts, slots)
    lengths = [len(x) for x in prompts] + [0] * (p["batch"] - len(items))
    for j in range(-TAIL, 0):
        tokens = [q["prefix"][j] for q in items] + [0] * (p["batch"] - len(items))
        out = dec.step(tokens, lengths)
        lengths = [n + 1 if n else 0 for n in lengths]
    logits = graph["logits"][:len(items)].float().cpu()
    if out[:len(items)] != logits.argmax(-1).tolist() or not bool(torch.isfinite(logits).all()):
        raise ValueError("Native graph action and captured logits diverged")
    return out, lengths, logits


def continuation(p, dec, tokens, lengths, caps):
    rows = [[] for _ in caps]
    finishes = [None] * len(caps)
    while not all(finishes):
        for i, cap in enumerate(caps):
            if finishes[i] is not None:
                continue
            if tokens[i] in p["stops"]:
                finishes[i] = "eos"
                continue
            rows[i].append(tokens[i])
            if len(rows[i]) == cap:
                finishes[i] = "length"
        if all(finishes):
            break
        for i in range(len(caps)):
            if finishes[i] is not None:
                tokens[i] = lengths[i] = 0
        tokens = dec.step(tokens, lengths)
        lengths = [n + 1 if n else 0 for n in lengths]
    return list(zip(rows, finishes, strict=True))


def ranks(logits, ids, tok):
    records = []
    for i in ids:
        val = float(logits[i])
        records.append({"id": i, "text": tok.decode([i], skip_special_tokens=False), "logit": val,
                        "rank_with_ties": int((logits > val).sum()) + 1})
    return records


@torch.inference_mode()
def probe(p, items, role):
    model = loaded(p, role)
    tok = prior.tokenizer(Path(p["models"]["fixed_masked"]["path"]) / "tokenizer.json")
    with decoder_layer_rope():
        dec, graph = native.graph_decoder(model, p)
        preflight = dec.verify(items[0]["case"]["input_ids"][:48])
        if not all(preflight["top1"]):
            raise ValueError(f"Native decoder preflight failed for {role}")
        actions, offsets, table = initial(p, dec, graph, items)
        tail = continuation(p, dec, actions[:], offsets, [PREVIEW] * len(items))
    rows = []
    for item, (ids, finish), logits, initial_token in zip(items, tail, table, actions[:len(items)], strict=True):
        baseline = item["archived_fixed"]["tokens"]
        n = len(item["prefix"])
        snippet = tok.decode(ids, skip_special_tokens=False)
        rows.append({"id": item["case"]["id"], "initial_token": initial_token, "preview": ids, "preview_text": snippet,
                     "preview_finish": finish, "explicit_final_start": bool(MARKER.search(snippet)),
                     "matches_original_fixed_preview": ids == baseline[n:n + PREVIEW] and finish == "length",
                     "argmax": ranks(logits, logits.topk(8).indices.tolist(), tok),
                     "eos_and_archived_action": ranks(logits, [*p["stops"], baseline[n]], tok)})
    return rows, table, preflight


@torch.inference_mode()
def intervention(p, items, alternatives):
    model = loaded(p, "fixed_masked")
    tok = prior.tokenizer(Path(p["models"]["fixed_masked"]["path"]) / "tokenizer.json")
    with decoder_layer_rope():
        dec, graph = native.graph_decoder(model, p)
        results = []
        for mode in ("own", "alternate"):
            actions, offsets, _ = initial(p, dec, graph, items)
            for i, row in enumerate(items):
                wanted = row["archived_fixed"]["tokens"][len(row["prefix"])]
                alternative = alternatives[row["case"]["id"]]
                if alternative["role"] != "own" and actions[i] != wanted:
                    raise ValueError("Native natural action drifted during the intervention stage")
                if mode == "alternate" and alternative["role"] != "own":
                    actions[i] = alternative["id"]
            caps = [p["cap"] - len(q["prefix"]) for q in items]
            results.append(continuation(p, dec, actions, offsets, caps))
    rows = []
    for item, own, alternate in zip(items, *results, strict=True):
        cid = item["case"]["id"]
        n = len(item["prefix"])
        control, branch = (rational.judge(item["case"], tok, item["prefix"] + s[0], s[1]) for s in (own, alternate))
        archive_match = all(control[k] == item["archived_fixed"][k] for k in ("tokens", "finish"))
        rows.append({"id": cid, "exact_own_control": archive_match, "alternate_action": alternatives[cid],
                     "verified_natural_correct": archive_match and not control["strict"] and branch["strict"] and branch["author_strict"],
                     "prefix_original_parser_exact": item["prefix_exact"], "control": control, "branch": branch,
                     "decision_at_emitted_index": n})
    return rows


def run():
    p = freeze()
    torch.set_num_threads(4)
    torch.cuda.set_device(DEVICE)
    items, probes, tables = p["cases"], {}, {}
    tok = prior.tokenizer(Path(p["models"]["fixed_masked"]["path"]) / "tokenizer.json")
    for role in ROLES:
        rows, table, preflight = probe(p, items, role)
        payload = {"protocol_sha256": sha(LOCK), "source": p["models"][role], "rows": rows, "preflight": preflight}
        write_frozen(OUT / f"{role}.json", payload)
        print(role, sum(r["explicit_final_start"] for r in rows), "explicit final starts", flush=True)
        probes[role], tables[role] = rows, table
        gc.collect()
        torch.cuda.empty_cache()
    alternatives, comparisons = {}, []
    for i, item in enumerate(items):
        row = {r: probes[r][i] for r in ROLES}
        ids = sorted({s["initial_token"] for s in row.values()})
        comparisons.append({"id": item["case"]["id"], "ranks_of_every_role_first_action":
                            {r: ranks(tables[r][i], ids, tok) for r in ROLES}})
        fixed = row["fixed_masked"]
        if not fixed["matches_original_fixed_preview"] or fixed["explicit_final_start"]:
            continue
        for role in ("math31", "code31"):
            other = row[role]
            action = other["initial_token"]
            text = tok.decode([action], skip_special_tokens=False)
            if (action != fixed["initial_token"] and action not in p["stops"] and action not in p["reserved_aliases"]
                    and not any(t.isdigit() for t in text) and other["explicit_final_start"]):
                alternatives[fixed["id"]] = {"id": action, "text": text, "role": role}
                break
    gate = len(alternatives) >= MIN_SUPPORT
    write_frozen(OUT / "probes.json", {"protocol_sha256": sha(LOCK), "role_files": {r: sha(OUT / f"{r}.json") for r in ROLES},
                                      "comparisons": comparisons, "alternatives": alternatives, "admitted": gate})
    print("preregistered replay gate", len(alternatives), "/", MIN_SUPPORT, gate, flush=True)
    if gate:
        # Preserve B12 prefill grouping and all six context histories. Unselected
        # rows keep the natural action in both arms, with no recorded causal claim.
        full = {q["case"]["id"]: {"id": r["initial_token"], "role": "own"}
                for q, r in zip(items, probes["fixed_masked"], strict=True)} | alternatives
        rows = intervention(p, items, full)
        selected = [r for r in rows if r["id"] in alternatives]
        write_frozen(OUT / "intervention.json", {"protocol_sha256": sha(LOCK), "probes_sha256": sha(OUT / "probes.json"),
                                                 "rows": selected})
        print("verified", sum(r["verified_natural_correct"] for r in selected), "/", len(selected), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    if cli.parse_args().stage == "freeze":
        freeze()
    else:
        run()
