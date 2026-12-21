"""Fit one same-budget RoPE swap by end-to-end reference code margins."""

import argparse
import ast
import hashlib
import re
from collections import Counter
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.code_test import check
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_protected_qk_output_swap as swap
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer
from scripts.report_math_code_channel_formal import paired

base = swap.oracle.protected
REPORT = base.REPORT / "code_margin"
LOCK, FIT, RECEIPT, SUPPORT, SCORES, EXEC = (
    REPORT / f
    for f in (
        "protocol.json",
        "fit.json",
        "checkpoint.json",
        "start_support.json",
        "shadow_scores.json",
        "execution_scores.json",
    )
)
RAW = base.RAW / "code_margin"
ART = base.ART.parent / "uniform_reciprocal_protected_qk_code_margin"
CODE = Path("data/diagnostics/code.parquet")
MATH = Path("data/diagnostics/gsm8k_author_train.jsonl")
SOURCE_SHA = {
    CODE: "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae",
    MATH: "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
}
SALT = "drydistill/olmo31-code-margin-vjp-v1"
OLD_CODE = {863, 815, 940, 747, 661, 895, 685, 622, 853, 711, 689, 714}
OLD_MATH = {431, 3581, 2811, 2370, 6091, 4887, 108, 4181, 5960, 1577, 2223, 6573}
SUFFIX = re.compile(r"\n(?:assert\b|# Example\b|if __name__\b|print\(|```)")
read = swap.read


def order(role, uid):
    return hashlib.sha256(f"{SALT}/{role}/{uid}".encode()).digest()


def code_header(task):
    return "\n".join("# " + x for x in task["text"].splitlines()) + "\n\n"


def heldout_program(task):
    tests = task["test_list"]
    if len(tests) != 3 or task["test_setup_code"].strip():
        return None
    try:
        code = ast.parse(task["code"])
        assertions = [ast.parse(x) for x in tests]
    except SyntaxError:
        return None
    if any(len(x.body) != 1 or not isinstance(x.body[0], ast.Assert) for x in assertions):
        return None
    refs = {f.name: f for f in code.body if isinstance(f, ast.FunctionDef)}
    shared = set(refs)
    for body in assertions:
        shared.intersection_update(
            n.func.id for n in ast.walk(body) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        )
    if len(shared) != 1:
        return None
    name = shared.pop()
    args = refs[name].args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
        if arg is not None:
            arg.annotation = None
    prompt = code_header(task) + f"def {name}({ast.unparse(args)}):\n"
    if check(task["code"], tests) != "pass":
        return None
    return prompt, tests


def fresh_cases(tok):
    code = pq.read_table(CODE).to_pylist()
    math = swap.oracle.jsonl(MATH)
    if sorted(x["task_id"] for x in code) != list(range(601, 975)):
        raise ValueError("Expected official MBPP training IDs only")
    seen = set()
    domains = {}
    for name, rows in (
        (
            "code",
            [
                (x["task_id"], x["text"], code_header(x), x["code"].replace("\r\n", "\n"))
                for x in code
                if x["task_id"] not in OLD_CODE
            ],
        ),
        (
            "math",
            [
                (
                    i,
                    x["question"],
                    "Problem: " + x["question"] + "\nSolution:\n",
                    x["answer"].replace("#### ", "Answer: "),
                )
                for i, x in enumerate(math)
                if i not in OLD_MATH
            ],
        ),
    ):
        selected = []
        for uid, question, prefix, answer in sorted(rows, key=lambda z: order(name, z[0])):
            sig = swap.oracle.signatures(question)
            if seen.intersection(sig):
                continue
            head = tok.encode(prefix, add_special_tokens=False).ids
            body = tok.encode(answer, add_special_tokens=False).ids
            if len(head) + len(body) < 128 or not 1 <= len(head) <= 88:
                continue
            selected.append(
                {
                    "id": uid,
                    "ids": (head + body)[:128],
                    "prompt_tokens": len(head),
                    "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                }
            )
            seen.update(sig)
            if len(selected) == 12:
                break
        if len(selected) != 12:
            raise ValueError(f"Insufficient distinct training examples: {name}")
        domains[name] = selected
    used = {r["id"] for r in domains["code"]} | OLD_CODE
    executable = []
    for task in sorted(code, key=lambda z: order("execute", z["task_id"])):
        sig = swap.oracle.signatures(task["text"])
        if task["task_id"] in used or seen.intersection(sig):
            continue
        q = heldout_program(task)
        if q is None:
            continue
        prompt, tests = q
        ids = tok.encode(prompt, add_special_tokens=False).ids
        if not 1 <= len(ids) <= 128:
            continue
        executable.append(
            {"id": f"mbpp-train-{task['task_id']}", "prompt": prompt, "ids": ids, "tests": tests}
        )
        seen.update(sig)
        if len(executable) == 24:
            break
    if len(executable) != 24:
        raise ValueError("Insufficient disjoint executable MBPP training examples")
    return ({k: v[:8] for k, v in domains.items()}, {k: v[8:] for k, v in domains.items()}, executable)


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for path, digest in p["sources"].items():
            verify(Path(path), digest)
        return p
    if any(f.exists() for f in (FIT, SCORES, EXEC, ART)):
        raise ValueError("Selection or verification exists before the lock")
    for path, digest in SOURCE_SHA.items():
        verify(path, digest)
    prior, saved = read(swap.RECEIPT), read(base.BUILD)
    dense_receipt = base.existing.uniform.receipt(base.CANDIDATE)
    dense = read(dense_receipt)
    if (
        not prior["weights_sha256"].startswith("3ae843473c95")
        or dense["weights_sha256"] != saved["fused_source_sha256"]
    ):
        raise ValueError("Source checkpoints are not the immutable 3ae8/e62b pair")
    w = {
        "dense": {
            "path": dense["path"],
            "sha256": dense["weights_sha256"],
            "parameters": dense["parameters"],
        },
        "compact": {
            "path": prior["path"],
            "sha256": prior["weights_sha256"],
            "parameters": prior["parameters"],
        },
    }
    tokpath = Path(prior["path"]) / "tokenizer.json"
    for model in w.values():
        verify(Path(model["path"]) / "tokenizer.json", prior["tokenizer_sha256"])
    fit, verify_cases, execute = fresh_cases(Tokenizer.from_file(str(tokpath)))
    cfg = read(Path(prior["path"]) / "config.json")
    design = read(base.DESIGN)
    for key in ("compact_key", "compact_query"):
        design["config"][key] = cfg[key]
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(
        SUPPORT, {k: design[k] for k in ("config", "protected_layers", "seed", "protected_plane_count")}
    )
    files = (
        Path(__file__),
        *SOURCE_SHA,
        SUPPORT,
        swap.RECEIPT,
        dense_receipt,
        base.BUILD,
        base.DESIGN,
        Path(swap.__file__),
        Path(swap.real.__file__),
        Path("src/drydistill/olmo_rope.py"),
        Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"),
        *(Path(m["path"]) / f for m in w.values() for f in ("config.json", "tokenizer.json")),
    )
    p = {
        "sources": {str(f): sha(f) for f in files},
        "weights": w,
        "locked_parameters": prior["parameters"],
        "fit": fit,
        "shadow_verification": verify_cases,
        "execute": execute,
        "fit_input_tokens": 2048,
        "shadow_input_tokens": 1024,
        "prior_m3_ids_excluded": {"mbpp": sorted(OLD_CODE), "gsm_train": sorted(OLD_MATH)},
        "support": "Current 3ae8 per-head counts, all original 1051 planes; each exchange restores and drops two Q and two K in one head.",
        "selection": "Four weak fully kept and four strong fully removed per head from prior code. On dense teacher-gold-top1 "
        "target reference tokens with teacher margin 0<gold-minus-top-other<=4, freeze the strongest alternative. "
        "One backward per document to get the derivative of the student's mean gold-minus-alternative margin "
        "with respect to each actual O output. Contract with one-head exact softmax/V swap response across all "
        "query positions on current compact input, holding denominator scales. Require predicted code margin "
        "increase >1e-6 in both fixed halves, math mean >= -0.00025 per head and >= -0.005 combined. Greedy "
        "by worst code half, one per head, up to 64. No model weights updated by backward. No formal IDs, "
        "paths, recordings, MATH500 or HumanEval used in the selection.",
        "shadow_gate": {"code_margin_delta_min_nat": 0.02, "math_margin_delta_min_nat": -0.02},
        "execution_rule": "Independent 24 authentic MBPP train prompts, no assertion in prompt, author reference passed "
        "all 3 original tests. Ordinary BF16 native greedy B8, context 576, 384-token cap, actual EOS. "
        "Dense/3ae8/new full three arms. Run once on any physically built nonempty candidate; no fit "
        "from this cohort. An execution improvement requires strict positive number of net wins over 3ae8.",
        "stops": [100257, 100265],
    }
    write_json(LOCK, p)
    print("code margin lock", sha(LOCK), "hidden code", len(execute), flush=True)
    return p


def teacher_targets(teacher, ids, prompt):
    with torch.no_grad(), olmo_layer_rope(teacher):
        hidden = teacher.model(input_ids=ids, use_cache=False).last_hidden_state[0, prompt - 1 : -1]
        logits = teacher.lm_head(hidden).float()
    gold = ids[0, prompt:]
    top, ix = logits.topk(2, dim=-1)
    eligible = (ix[:, 0] == gold) & (top[:, 0] > top[:, 1]) & (top[:, 0] - top[:, 1] <= 4.0)
    if not eligible.any():
        raise ValueError("A frozen document has no teacher-supported ambiguous tokens")
    return eligible, gold[eligible], ix[eligible, 1]


def student_margin(student, ids, prompt, target):
    eligible, gold, other = target
    hidden = student.model(input_ids=ids, use_cache=False).last_hidden_state[0, prompt - 1 : -1][eligible]
    logits = student.lm_head(hidden).float()
    g = logits.gather(1, gold[:, None]).squeeze(1)
    a = logits.gather(1, other[:, None]).squeeze(1)
    return g - a, g - logits.logsumexp(-1)


@torch.no_grad()
def gains(dense, compact, hidden, rotary, gradient, choice):
    q, k = (swap.projection(dense, compact, hidden, rotary_role) for rotary_role in swap.KINDS)
    qb, kb = apply_rotary_pos_emb(q[1], k[1], *rotary)
    qa, ka = apply_rotary_pos_emb(q[2], k[2], *rotary)
    value = swap.shape(compact.v_proj(hidden))[0].float()
    qb, kb, qa, ka = (x[0].float() for x in (qb, kb, qa, ka))
    steps = torch.arange(hidden.shape[1], device=hidden.device)
    stable = ((qb @ kb.mT) * dense.scaling).masked_fill(steps[None, :] > steps[:, None], -torch.inf)
    v0 = stable.softmax(-1) @ value
    drop, restore, valid = choice
    reshape = lambda z: z.reshape(32, z.shape[1], 2, 64)

    def plane(a, b, index):
        qa = swap.real.gathered_halves(reshape(a), index)
        ka = swap.real.gathered_halves(reshape(b), index)
        return (qa @ ka.mT) * dense.scaling

    alt = stable[:, None, None] + plane(qa, ka, restore)[:, None] - plane(qb, kb, drop)[:, :, None]
    effect = alt.softmax(-1) @ value[:, None, None] - v0[:, None, None]
    o = dense.o_proj.weight.float().view(4096, 32, 128)
    pullback = torch.einsum("to,ohv->htv", gradient[0].float(), o)
    return (effect * pullback[:, None, None]).sum((-1, -2)).masked_fill(~valid, torch.nan).cpu()


def document(dense, student, options, case):
    ids = torch.tensor([case["ids"]], device=student.device)
    prompt = case["prompt_tokens"]
    target = teacher_targets(dense, ids, prompt)
    inputs = []
    outputs = []
    handles = []
    with torch.enable_grad(), olmo_layer_rope(student):

        def capture(_, args, kwargs, result):
            inputs.append((kwargs["hidden_states"].detach(), kwargs["position_embeddings"]))
            outputs.append(result[0])

        try:
            for layer in student.model.layers:
                handles.append(layer.self_attn.register_forward_hook(capture, with_kwargs=True))
            embed = student.model.embed_tokens(ids).detach().requires_grad_()
            hidden = student.model(inputs_embeds=embed, use_cache=False).last_hidden_state[
                0, prompt - 1 : -1
            ][target[0]]
            logits = student.lm_head(hidden).float()
            g = logits.gather(1, target[1][:, None])
            rival = logits.gather(1, target[2][:, None])
            margin = (g - rival).mean()
            grad = torch.autograd.grad(margin, outputs)
        finally:
            for handle in handles:
                handle.remove()
    if len(grad) != 32:
        raise ValueError("Missing a native layer output gradient")
    outputs.clear()
    del hidden, logits, g, rival
    values = []
    for i, (a, b) in enumerate(zip(dense.model.layers, student.model.layers, strict=True)):
        values.append(gains(a.self_attn, b.self_attn, *inputs[i], grad[i], options[i]))
    return torch.stack(values), int(target[1].numel()), float(margin.detach())


def choose(values, options):
    code = torch.stack(values["code"])
    maths = torch.stack(values["math"]).mean(0)
    a, b = code[:4].mean(0), code[4:].mean(0)
    include = (a > 1e-6) & (b > 1e-6) & (maths >= -0.00025)
    score = torch.minimum(a, b).masked_fill(~include, -torch.inf)
    rows = []
    for i, h in include.any(dim=(-1, -2)).nonzero().tolist():
        x, y = divmod(int(score[i, h].argmax()), score.shape[-1])
        drops, restores, _ = options[i]
        rows.append(
            {
                "layer_zero_based": i,
                "head": h,
                "remove_plane": int(drops[h, x]),
                "restore_plane": int(restores[h, y]),
                "math_margin_delta": float(maths[i, h, x, y]),
                "code_halves_margin_delta": [float(t[i, h, x, y]) for t in (a, b)],
                "min_code_gain": float(score[i, h, x, y]),
            }
        )
    rows.sort(key=lambda r: (-r["min_code_gain"], r["layer_zero_based"], r["head"]))
    selected = []
    total = 0.0
    for r in rows:
        if total + r["math_margin_delta"] < -0.005:
            continue
        total += r["math_margin_delta"]
        selected.append(r)
        if len(selected) == 64:
            break
    return selected, len(rows), total


def fit(device):
    p = freeze()
    if FIT.exists():
        verify(LOCK, read(FIT)["protocol_sha256"])
        return
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = monotonic()
    dense, student = (swap.load(k, p, device).requires_grad_(False) for k in ("dense", "compact"))
    mask, protected = swap.masks(read(SUPPORT), device)
    options = swap.candidates(dense, mask, protected, 4)
    values = {"code": [], "math": []}
    records = []
    for domain, cases in p["fit"].items():
        for case in cases:
            scores, eligible, margin = document(dense, student, options, case)
            values[domain].append(scores)
            records.append(
                {
                    "domain": domain,
                    "id": case["id"],
                    "eligible_teacher_tokens": eligible,
                    "baseline_margin": margin,
                }
            )
            print("VJP", domain, case["id"], eligible, round(monotonic() - started, 1), flush=True)
    rows, n, total = choose(values, options)
    write_json(
        FIT,
        {
            "protocol_sha256": sha(LOCK),
            "rows": rows,
            "eligible_heads": n,
            "predicted_total_math_margin_change": total,
            "records": records,
            "candidate_pairs": sum(int(x.sum()) for _, _, x in options),
            "fit_input_tokens": 2048,
            "dense_forward": 16,
            "compact_forward": 16,
            "vjp_one_scalar_each": 16,
            "parameters_updated": 0,
            "elapsed_including_load": monotonic() - started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        },
    )
    print("sealed mask", sha(FIT), len(rows), flush=True)


def build(device):
    with (
        patch.multiple(swap, freeze=freeze, LOCK=LOCK, FIT=FIT, RECEIPT=RECEIPT, ART=ART),
        patch.object(base, "DESIGN", SUPPORT),
    ):
        swap.build(device)


def models(p, device):
    proof = read(RECEIPT)
    verify(LOCK, proof["protocol_sha256"])
    verify(FIT, proof["fit_sha256"])
    verify(ART / "model.safetensors", proof["weights_sha256"])
    from compression_nll import load_checkpoint

    for role in ("dense", "compact", "candidate"):
        net = load_checkpoint(ART, device) if role == "candidate" else swap.load(role, p, device)
        if role == "candidate" and sum(w.numel() for w in net.parameters()) != p["locked_parameters"]:
            raise ValueError("Physical budget changed in normal load")
        yield role, net
        del net
        torch.cuda.empty_cache()


@torch.inference_mode()
def verify_shadow(device):
    p = freeze()
    if SCORES.exists():
        verify(LOCK, read(SCORES)["protocol_sha256"])
        return
    torch.cuda.set_device(device)
    target = {}
    result = {}
    for role, model in models(p, device):
        result[role] = {}
        for domain, rows in p["shadow_verification"].items():
            output = []
            for case in rows:
                ids = torch.tensor([case["ids"]], device=device)
                key = domain, case["id"]
                if role == "dense":
                    target[key] = teacher_targets(model, ids, case["prompt_tokens"])
                with olmo_layer_rope(model):
                    margin, lp = student_margin(model, ids, case["prompt_tokens"], target[key])
                output.append(
                    {"id": case["id"], "margins": margin.cpu().tolist(), "logprobs": lp.cpu().tolist()}
                )
            result[role][domain] = output
    aggregate = {}
    for domain in ("code", "math"):

        def mean(role, key, subset):
            return np.mean([x for row in result[role][subset] for x in row[key]])

        aggregate[domain] = {
            "tokens": sum(len(z["margins"]) for z in result["dense"][domain]),
            "gold_margin": {r: float(mean(r, "margins", domain)) for r in result},
            "gold_nll": {r: float(-mean(r, "logprobs", domain)) for r in result},
            "margin_delta": float(mean("candidate", "margins", domain) - mean("compact", "margins", domain)),
        }
    keep = (
        aggregate["code"]["margin_delta"] >= p["shadow_gate"]["code_margin_delta_min_nat"]
        and aggregate["math"]["margin_delta"] >= p["shadow_gate"]["math_margin_delta_min_nat"]
    )
    write_json(
        SCORES,
        {
            "protocol_sha256": sha(LOCK),
            "checkpoint_sha256": sha(RECEIPT),
            "passed": keep,
            "summary": aggregate,
            "data": result,
        },
    )
    print("shadow verification", keep, aggregate, flush=True)


@torch.inference_mode()
def execute(device):
    p = freeze()
    if EXEC.exists():
        verify(LOCK, read(EXEC)["protocol_sha256"])
        return
    torch.cuda.set_device(device)
    tok = Tokenizer.from_file(str(ART / "tokenizer.json"))
    witness = WitnessTokenizer(tok)
    input_items = [(x, x["ids"], 384) for x in p["execute"]]
    RAW.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    hashes = {}
    for role, model in models(p, device):
        output = RAW / f"{role}.json"
        if output.exists():
            verify(LOCK, read(output)["protocol_sha256"])
            rows = read(output)["rows"]
        else:
            rows = []
            with decoder_layer_rope():
                native = Decoder(model, batch=8, context=576)
                proof = native.verify(input_items[0][1][:48])
                if not all(proof["top1"]):
                    raise ValueError("Native preflight disagreed with SDPA")
                for case, text, count, finish in native.generate(
                    input_items, p["stops"], witness, lambda _r, _t: False
                ):
                    ids = list(witness.ids)
                    if len(ids) != count or tok.decode(ids, skip_special_tokens=False) != text:
                        raise ValueError("Witness mismatch in actual generated output")
                    verdict = check(case["prompt"] + SUFFIX.split(text, maxsplit=1)[0], case["tests"])
                    rows.append(
                        {"id": case["id"], "ids": ids, "text": text, "finish": finish, "verdict": verdict}
                    )
                del native
            write_json(output, {"protocol_sha256": sha(LOCK), "rows": rows, "verification": proof})
        ids = [x["id"] for x in p["execute"]]
        indexed = {r["id"]: r for r in rows}
        if len(rows) != len(indexed) or set(indexed) != set(ids):
            raise ValueError("Did not execute exactly the prelocked tasks")
        all_rows[role] = [indexed[k] for k in ids]
        hashes[role] = sha(output)
        print("executed", role, Counter(r["verdict"] for r in rows), flush=True)
        del model
    a = np.array([[z["verdict"] == "pass" for z in rows] for rows in all_rows.values()], dtype=float)
    point, draw = bootstrap({"code": a}, 10000, 20261219)
    m, b = point["code"], draw["code"]
    result = {
        "protocol_sha256": sha(LOCK),
        "physical_receipt_sha256": sha(RECEIPT),
        "raw_sha256": hashes,
        "counts": dict(zip(all_rows, map(int, a.sum(1)), strict=True)),
        "candidate_vs_compact": paired(m[2] - m[1], b[2] - b[1]),
        "candidate_vs_dense": paired(m[2] - m[0], b[2] - b[0]),
        "candidate_only": int(((a[2] == 1) & (a[1] == 0)).sum()),
        "compact_only": int(((a[2] == 0) & (a[1] == 1)).sum()),
        "finish": {r: dict(Counter(z["finish"] for z in rows)) for r, rows in all_rows.items()},
    }
    write_json(EXEC, result)
    print("hidden test scores", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "build", "shadow", "execute"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        {"fit": fit, "build": build, "shadow": verify_shadow, "execute": execute}[args.stage](args.device)
