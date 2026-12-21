"""Collect frozen development-only free trajectories from the independent Q/K artifact."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from scripts import capture_olmo31_action_readout_repair as dev
from scripts import eval_olmo31_distance_arithmetic_replication as external_math
from scripts import eval_olmo31_tail5098_public_humaneval as external_code
from scripts import export_olmo31_global_independent_qk as artifact
from scripts.ifeval_run import sha, verify

REPORT, WORK = artifact.REPORT / "live_ffn_funding", artifact.WORK / "live_ffn_funding"
LOCK = REPORT / "development_protocol.json"
READ, WRITE = artifact.READ, artifact.WRITE
VIEWS = {"code": "artifact", "math": "math_canonical"}


def episode_id(domain, ident):
    return hashlib.sha256(f"live-ffn-funding-v1/{domain}/{ident}".encode()).hexdigest()


def selection(source, domain):
    rows = READ(source[f"{domain}_rows"])[VIEWS[domain]]
    families = {}
    for row in rows:
        families.setdefault(row["family"], []).append(row)
    if len(families) != 6 or any(len(group) != 4 for group in families.values()):
        raise ValueError("The archived six-family development split changed")
    fit, audit = [], []
    for n, family in enumerate(sorted(families)):
        group = sorted(families[family], key=lambda x: episode_id(domain, x["id"]))
        held = 2 if n < 2 else 1
        audit.extend(group[:held])
        fit.extend(group[held:])
    return {"fit": fit, "audit": audit}


def freeze():
    source = dev.freeze()
    receipt = READ(artifact.RECEIPT)
    verify(artifact.LOCK, receipt["protocol_sha256"])
    model = receipt["models"][artifact.ROLE]
    code_plan, math_plan = external_code.freeze(), external_math.freeze()
    tok = Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))
    fit_audit = {domain: selection(source, domain) for domain in VIEWS}
    code_rows = external_code.generation.load_rows("humaneval")
    code_ids = {key for group in code_plan["packets"].values() for key in group}
    held = {
        "code": {tuple(external_code.prompt_ids(tok, row)) for row in code_rows if row["id"] in code_ids},
        "math": {tuple(row["input_ids"]) for group in READ(external_math.ROWS).values() for row in group},
    }
    pins = (Path(__file__), dev.LOCK, artifact.LOCK, artifact.RECEIPT,
            Path(source["code_rows"]), Path(source["math_rows"]),
            external_math.LOCK, external_math.ROWS, external_code.LOCK, external_code.archive.DATA,
            Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/olmo_decode.py"))
    for domain in VIEWS:
        fit, audit = fit_audit[domain].values()
        prompts = {tuple(row["input_ids"]) for row in (*fit, *audit)}
        if len(prompts) != 24 or len({row["id"] for row in (*fit, *audit)}) != 24 or prompts & held[domain]:
            raise ValueError("Development IDs or exact prompts collide or cross the external split")
    plan = {
        "pins": {str(p): sha(p) for p in pins}, "model": model, "settings": {d: source[d] for d in VIEWS},
        "views": VIEWS,
        "splits": {domain: {part: [{"id_sha256": episode_id(domain, row["id"]), "family": row["family"]}
                                     for row in cases] for part, cases in splits.items()}
                   for domain, splits in fit_audit.items()},
        "scope": "Freeze 16 fit and 8 audit development episodes from each six-family book prior to "
                 "new generation. Draw one fixed native prompt view per domain. Compare exact prompt "
                 "token lists to the existing official external books only to rule out overlap. All "
                 "paths must be free native incumbent predictions, including those that fail and "
                 "reach the cap; do not read external scores or use any external episode in construction.",
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    return plan, fit_audit


def packet(decoder, rows, scope):
    prompts = [row["input_ids"] for row in rows]
    stop = set(scope["stops"])
    out = [{"id": row["id"], "tokens": [], "finish": "length"} for row in rows]
    active = set(range(len(rows)))
    ids = decoder.prefill(prompts, list(range(len(rows)))).argmax(-1).tolist()
    for i in range(scope["shape"]["cap"]):
        next_tokens = [0] * scope["batch"]
        positions = next_tokens.copy()
        for slot in tuple(active):
            token = ids[slot]
            if token in stop:
                out[slot]["finish"] = "eos"
                active.remove(slot)
                continue
            out[slot]["tokens"].append(token)
            next_tokens[slot], positions[slot] = token, len(prompts[slot]) + i
        if not active or i + 1 == scope["shape"]["cap"]:
            return out
        ids = decoder.step(next_tokens, positions)
    raise AssertionError("Every fixed native packet must finish")


def verdicts(domain, tok, rows, paths):
    if domain == "code":
        return [dev.code.stable_score(tok, row, ans | {"interventions": []}, 3)
                for row, ans in zip(rows, paths, strict=True)]
    judge = dev.math_cases.capture.public.public_math.evaluation.native.official.judge
    result = []
    for row, ans in zip(rows, paths, strict=True):
        text = tok.decode(ans["tokens"], skip_special_tokens=False)
        exact = judge(VIEWS[domain], row, text)["correct"]
        result.append(ans | {"exact": bool(exact), "strict": bool(exact and ans["finish"] == "eos")})
    return result


@torch.inference_mode()
def capture(plan, splits, domain, gpu):
    spec, settings = plan["model"], plan["settings"][domain]
    final = REPORT / f"{domain}_trajectories.json"
    if final.exists():
        data = READ(final)
        verify(LOCK, data["protocol_sha256"])
        verify(data["raw"], data["raw_sha256"])
        return
    folder = Path(spec["path"])
    for name, digest in (spec["metadata"] | spec["shards"]).items():
        verify(folder / name, digest)
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    lease = artifact.local.NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as card, decoder_layer_rope():
        fcntl.flock(card, fcntl.LOCK_EX)
        model = load_independent_qk_residual(folder, device).requires_grad_(False)
        shape = settings["shape"]
        decoder = FixedShapeDecoder(model, settings["batch"], shape["context"], max_prompt=shape["prompt_width"])
        provenance = {}
        for split, rows in splits[domain].items():
            observed = []
            for i in range(0, len(rows), settings["batch"]):
                group = rows[i:i + settings["batch"]]
                batch = packet(decoder, group, settings)
                observed.extend(verdicts(domain, tok, group, batch))
                print(domain, split, i + len(batch), sum(x["strict"] for x in observed), flush=True)
            provenance[split] = observed
    raw = WORK / f"{domain}_trajectories.json"
    dev.SAVE(raw, provenance)
    result = {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw),
              "episodes": {split: len(rows) for split, rows in provenance.items()},
              "prompt_tokens": {k: sum(len(row["input_ids"]) for row in users) for k, users in splits[domain].items()},
              "generated_tokens": {k: sum(len(x["tokens"]) for x in seq) for k, seq in provenance.items()},
              "strict": {k: sum(x["strict"] for x in seq) for k, seq in provenance.items()}, "gpu": gpu}
    WRITE(final, result)
    print(final, result["strict"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", *VIEWS))
    p.add_argument("--gpu", type=int, choices=(4, 5))
    a = p.parse_args()
    torch.set_num_threads(4)
    plan, splits = freeze()
    if a.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif a.gpu is None:
        p.error("An assigned GPU is required")
    else:
        capture(plan, splits, a.stage, a.gpu)
