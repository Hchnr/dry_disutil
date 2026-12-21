"""Compare complete official OLMo teachers on fresh, matched author-source tasks."""

import argparse
import ast
import gc
import hashlib
import json
import re
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from jinja2 import Environment, StrictUndefined
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_hard_math as scoring
from scripts import eval_olmo31_guarded_code_readout as math_source
from scripts import eval_olmo31_transfer_budget as common
from scripts import olmo3_think_authored_code as authored
from scripts import prepare_olmo31_branch_supervision as apps
from scripts.ifeval_run import sha, verify, write_json

WORK = Path("/tmp/dry_disutil_20261218/olmo3_think_complementarity")
REPORT = Path("reports/delta_geometry/olmo3_think_complementarity")
LOCK = REPORT / "protocol.json"
THINK = WORK / "model"
THINK_REVISION = "61748f8c6c5c88533dba6560f211d4d1be51b31a"
ROLES = ("math31", "code31", "think")
PATHS = {"math31": Path("data/models/olmo-math31"), "code31": Path("data/models/olmo-code31"), "think": THINK}
LIMITS = {"math": 2048, "code": 768}
BATCH = 8
STOPS = [100257, 100265]
COUNT = {"math": 16, "code": 16}
SEED = 20261220
PARAMETERS = 7_298_011_136
FENCED = re.compile(r"^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)(?:^[ \t]*```[ \t]*$|\Z)", re.M | re.S)
ID = re.compile(r"(?:apps-train-\d+|math-train-[a-z_]+-\d+)")
GEOMETRY = (
    "model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "vocab_size", "layer_types", "sliding_window", "rope_theta", "rope_scaling",
    "tie_word_embeddings", "pad_token_id", "eos_token_id", "hidden_act", "rms_norm_eps", "attention_bias",
)


def read(path):
    return json.loads(Path(path).read_text())


def hash_key(text):
    return hashlib.sha256(f"olmo3-think-teacher-panel-v1/{text}".encode()).digest()


def quarantine():
    root = Path("reports/delta_geometry")
    protocols = set(Path("configs").glob("*.json"))
    for name in ("protocol.json", "plan.json", "cohorts.json", "*_lock.json", "*_protocol.json", "*_plan.json"):
        protocols.update(p for p in root.rglob(name) if REPORT not in p.parents)
    ids, seen, sources = set(), set(), {}
    for path in sorted(protocols):
        text = path.read_text()
        ids.update(ID.findall(text))
        seen.update(norm for q in apps.query_strings(json.loads(text)) for norm in apps.aliases(q) if len(norm) >= 6)
        sources[str(path)] = hashlib.sha256(text.encode()).hexdigest()
    test = Path("data/diagnostics/hendrycks_math_test_21a5633")
    for path in sorted(test.glob("*.parquet")):
        questions = pq.read_table(path, columns=["problem"])["problem"].to_pylist()
        seen.update(norm for q in questions for norm in apps.aliases(q) if len(norm) >= 6)
        sources[str(path)] = sha(path)
    return ids, seen, sources


def overlaps(question, seen, shapes, grams, minimum):
    for words in apps.aliases(question):
        if len(words) >= 6 and (words in seen or apps.shape(words) in shapes or len(apps.grams(words) & grams) >= minimum):
            return True
    return False


def remember(question, seen, shapes, grams):
    for words in apps.aliases(question):
        if len(words) >= 6:
            seen.add(words)
            shapes.add(apps.shape(words))
            grams.update(apps.grams(words))


def select_math(tokenizer, blocked, seen, shapes, grams):
    result, sources = [], {}
    for subject in ("algebra", "number_theory"):
        path = math_source.MATH / f"{subject}.parquet"
        verify(path, math_source.MATH_SHA[subject])
        sources[str(path)] = sha(path)
        raw = pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()
        for level in (3, 4):
            picked = []
            for index, entry in sorted(enumerate(raw), key=lambda v: hash_key(f"{subject}/{v[0]}")):
                key = f"math-train-{subject}-{index:04d}"
                text = entry["problem"]
                if (key in blocked or entry["level"] != f"Level {level}" or "[asy]" in text or
                        len(tokenizer.encode(text).ids) > 160 or overlaps(text, seen, shapes, grams, 1)):
                    continue
                rational = scoring.gold(entry["solution"])
                if rational is None:
                    continue
                prompt = ("Solve the following math problem step by step. Give the exact final value on a separate "
                          "line headed Answer:.\n\n" + text + "\n")
                picked.append({"id": key, "question": text, "gold": str(rational), "level": level,
                               "source": str(path), "source_index": index, "prompt": prompt})
                remember(text, seen, shapes, grams)
                if len(picked) == 4:
                    break
            if len(picked) != 4:
                raise ValueError(f"Source isolation exhausted {subject}/level {level}")
            result.extend(picked)
    return result, sources


def select_code(seen, shapes, grams):
    answer = []
    for row in sorted(authored.cases(), key=lambda q: hash_key(q["id"])):
        if overlaps(row["question"], seen, shapes, grams, 2):
            continue
        if len(row["tests"]) < 5 or check(row["reference"], row["tests"]) != "pass":
            raise ValueError(f"Independent benign reference did not pass its fixed author assertions: {row['id']}")
        prompt = ("Write a complete Python function for the following task. Use the specified function "
                  "signature and return the requested value. Put the implementation in one Python code block.\n\n"
                  f"{row['question']}\n\n{row['heading']}\n")
        del row["reference"]
        answer.append(row | {"prompt": prompt})
        remember(row["question"], seen, shapes, grams)
        if len(answer) == COUNT["code"]:
            return answer
    raise ValueError(f"Only {len(answer)} new authored programs are isolated from project protocols")


def model_spec(path, role):
    receipt = WORK / "official_manifest.json" if role == "think" else path / "source.json"
    source = read(receipt)
    weights = {e["path"]: e["lfs"]["oid"] for e in source["entries"] if e["path"].endswith(".safetensors")}
    if len(weights) != 3 or (role == "think" and source["revision"] != THINK_REVISION):
        raise ValueError(f"Unexpected official shards {role}")
    return {"path": str(path), "receipt": str(receipt), "revision": source["revision"], "shards": weights}


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for file, digest in p["critical_files"].items():
            verify(Path(file), digest)
        return p
    models = {r: model_spec(PATHS[r], r) for r in ROLES}
    configs = {r: read(path / "config.json") for r, path in PATHS.items()}
    geometry = {k: configs["math31"][k] for k in GEOMETRY}
    if any(any(c[k] != v for k, v in geometry.items()) for c in configs.values()):
        raise ValueError("Teachers do not have the same native geometry")
    toks = {r: Tokenizer.from_file(str(path / "tokenizer.json")) for r, path in PATHS.items()}
    vocab = {r: {i: s for s, i in t.get_vocab().items()} for r, t in toks.items()}
    if len(vocab["math31"]) != 100278 or any(set(v) != set(vocab["math31"]) for v in vocab.values()):
        raise ValueError("Models do not have the same coordinate inventory")
    diff = {r: [i for i, word in sorted(vocab["math31"].items()) if v[i] != word] for r, v in vocab.items()}
    aliases = set().union(*diff.values())
    if aliases.intersection(STOPS):
        raise ValueError("End tokens are not equivalent")
    blocked, seen, provenance = quarantine()
    shapes = {apps.shape(x) for x in seen}
    grams = set().union(*(apps.grams(x) for x in seen))
    math, sources = select_math(toks["math31"], blocked, seen, shapes, grams)
    code = select_code(seen, shapes, grams)
    protocols = {"math": math, "code": code}
    chat_file = THINK / "chat_template.jinja"
    chat = Environment(undefined=StrictUndefined).from_string(chat_file.read_text())
    for domain, queue in protocols.items():
        chat_ids = {q["id"] for q in sorted(queue, key=lambda q: hash_key("chat/" + q["id"]))[:4]}
        for row in queue:
            ids = toks["math31"].encode(row["prompt"], add_special_tokens=False).ids
            if aliases.intersection(ids) or any(t.encode(row["prompt"], add_special_tokens=False).ids != ids for t in toks.values()):
                raise ValueError(f"Common prompt has different token semantics across teachers: {row['id']}")
            row["input_ids"] = ids
            if row["id"] in chat_ids:
                prompt = chat.render(messages=[{"role": "user", "content": row["prompt"].strip()}],
                                     eos_token="<|endoftext|>", bos_token="<|endoftext|>",
                                     add_generation_prompt=True, tools=None)
                row["think_chat_ids"] = toks["think"].encode(prompt, add_special_tokens=False).ids
    own = (Path(__file__), Path(apps.__file__), Path(scoring.__file__), Path(authored.__file__),
           Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
           Path("src/drydistill/_isolated_python.py"), chat_file,
           *(Path(m["receipt"]) for m in models.values()),
           *(path / name for path in PATHS.values() for name in ("tokenizer.json", "config.json")),
           *(Path(s) for s in sources))
    p = {"critical_files": {str(f): sha(f) for f in sorted(set(own))}, "archive_metadata": provenance,
         "models": models, "compatible_geometry": geometry, "vocabulary_differences_from_math31": diff,
         "rows": protocols, "params": PARAMETERS, "stops": STOPS, "caps": LIMITS, "batch": BATCH,
         "scope": "Fresh project challenge from public author math train sources and independently authored pure callable code; no prior results or benchmark holdout outcomes read for sampling. Exact/key/normalized template and 8-gram quarantine; programming has at least five fixed assertions and a passing reference. This does not establish math source absence from teacher training.",
         "primary": "All complete teachers use same prompt bytes and input IDs, native BF16 Flash KV layered RoPE, greedy, strictly correct explicit rational or full direct Python function passing all original assertions and natural EOS. One output per item.",
         "secondary": "Raw exact rational or execution without natural EOS; Think native-chat on four fixed cases per domain as template sensitivity only, separately; no changed prompt used in primary teacher comparison.",
         "resampling": {"seed": SEED, "draws": 10000}}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def program_score(q, output):
    text = output.rsplit("</think>", 1)[-1].strip()
    fenced = FENCED.findall(text)
    source = fenced[-1].strip() if fenced else text
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False, "syntax"
    if not apps.supported(tree) or not any(isinstance(x, ast.FunctionDef) and x.name == q["function"] for x in tree.body):
        return False, "missing_callable_or_unsupported_program"
    verdict = check(source, q["tests"])
    return verdict == "pass", verdict


def score(d, row, output):
    if d == "code":
        return program_score(row, output)
    answer = scoring.final_rational(output.rsplit("</think>", 1)[-1])
    return answer is not None and str(answer) == row["gold"], None if answer is None else str(answer)


@torch.inference_mode()
def generate(model, tok, p, role, domain, mode):
    cap = p["caps"][domain]
    prompt_key = "input_ids" if mode == "shared" else "think_chat_ids"
    queue = [(row, row[prompt_key], cap) for row in p["rows"][domain] if prompt_key in row]
    context = ((cap + max(len(ids) for _, ids, _ in queue) + 127) // 128) * 128
    witness = common.WitnessTokenizer(tok)
    rows = []
    with decoder_layer_rope():
        graph = Decoder(model, batch=p["batch"], context=context)
        for q, text, count, finish in graph.generate(queue, p["stops"], witness, lambda *_: False):
            output = list(witness.ids)
            if len(output) != count or tok.decode(output, skip_special_tokens=False) != text:
                raise ValueError(f"The native response witness changed for {role}/{q['id']}")
            correct, detail = score(domain, q, text)
            rows.append({"id": q["id"], "tokens": output, "finish": finish, "correct": correct, "score": detail,
                         "strict": correct and finish == "eos"})
    return rows


def run_role(p, role, device):
    model_spec = p["models"][role]
    path = Path(model_spec["path"])
    for part, digest in model_spec["shards"].items():
        verify(path / part, digest)
    if role == "think" and read(path / "source.json") != read(model_spec["receipt"]):
        raise ValueError("The downloaded pinned model receipt is inconsistent")
    start = monotonic()
    model = common.load_model(path, device)
    if sum(t.numel() for t in model.parameters()) != p["params"]:
        raise ValueError(f"The physical parameter count changed for {role}")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    for mode in ("shared", "think_chat") if role == "think" else ("shared",):
        for d in ("code", "math"):
            out = WORK / f"{role}_{mode}_{d}.json"
            if out.exists():
                verify(LOCK, read(out)["protocol_sha256"])
                continue
            print("native free generation start", role, mode, d, flush=True)
            rows = generate(model, tokenizer, p, role, d, mode)
            write_json(out, {"protocol_sha256": sha(LOCK), "role": role, "mode": mode, "domain": d,
                             "elapsed_s_since_load": monotonic() - start, "rows": rows})
            print("native free generation completed", role, mode, d, sum(q["strict"] for q in rows), len(rows), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def stats(p):
    rng = np.random.default_rng(p["resampling"]["seed"])
    files, results, boot = {}, {}, {}
    for domain, queue in p["rows"].items():
        by_role = {}
        for role in ROLES:
            file = WORK / f"{role}_shared_{domain}.json"
            verify(LOCK, read(file)["protocol_sha256"])
            files[str(file)] = sha(file)
            by_role[role] = {row["id"]: row for row in read(file)["rows"]}
            if set(by_role[role]) != {q["id"] for q in queue}:
                raise ValueError(f"Mismatched complete teacher IDs {role}/{domain}")
        ids = [row["id"] for row in queue]
        outcome = {k: np.array([[by_role[r][i][k] for i in ids] for r in ROLES]) for k in ("strict", "correct")}
        results[domain] = {
            "n": len(ids), "natural_eos": {r: sum(x["finish"] == "eos" for x in v.values()) for r, v in by_role.items()},
            "outcomes": {field: {
                "per_teacher": dict(zip(ROLES, scores.sum(axis=1).tolist(), strict=True)),
                "all_three_union": int(scores.any(axis=0).sum()),
                "old_pair_union": int(scores[:2].any(axis=0).sum()),
                "think_adds_to_old_pair": [i for j, i in enumerate(ids) if scores[2, j] and not scores[:2, j].any()],
                "exclusive": {r: [i for j, i in enumerate(ids) if scores[s, j] and scores[:, j].sum() == 1]
                              for s, r in enumerate(ROLES)},
                "teacher_pair_union": {f"{ROLES[s]}+{ROLES[t]}": int(scores[[s, t]].any(axis=0).sum())
                                       for s, t in ((0, 1), (0, 2), (1, 2))},
            } for field, scores in outcome.items()},
        }
        indices = rng.integers(0, len(ids), (p["resampling"]["draws"], len(ids)))
        strict = outcome["strict"]
        boot[domain] = (strict[:, indices].mean(axis=-1), strict[:, indices].any(axis=0).mean(axis=-1))
    per_teacher, union = (sum(x) / len(x) for x in zip(*boot.values(), strict=True))
    deltas = {
        "think_minus_max_existing": per_teacher[2] - per_teacher[:2].max(axis=0),
        "three_teacher_union_minus_max_teacher": union - per_teacher.max(axis=0),
    }
    output = {"protocol_sha256": sha(LOCK), "raw": files, "domains": results,
              "paired_95pct_pp": {k: (100 * np.quantile(v, [0.025, 0.975])).tolist() for k, v in deltas.items()}}
    write_json(REPORT / "shared_results.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "math31", "code31", "think", "stats"))
    parser.add_argument("--device", default="cuda:0")
    opts = parser.parse_args()
    protocol = freeze()
    print("frozen Think teacher protocol", sha(LOCK), {d: len(q) for d, q in protocol["rows"].items()}, flush=True)
    if opts.action == "stats":
        stats(protocol)
    elif opts.action in ROLES:
        run_role(protocol, opts.action, opts.device)
