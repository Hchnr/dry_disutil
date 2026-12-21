"""Fixed, family-spread SVAMP confirmation for an existing The/Let checkpoint."""

import argparse
import csv
import hashlib
import io
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import math_code_revision as revision
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_phase_the_let as phase
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_phase_svamp.json")
LOCK = REPORTS / "math_phase_svamp_lock.json"
SCORES = REPORTS / "math_phase_svamp_scores.json"
OUT = Path("results/ifeval_fusion/math_phase_svamp")
STOPWORDS = {
    "a",
    "an",
    "the",
    "to",
    "in",
    "on",
    "and",
    "of",
    "at",
    "has",
    "have",
    "had",
    "is",
    "was",
    "were",
    "for",
    "she",
    "he",
    "they",
    "there",
    "s",
    "some",
    "it",
    "as",
    "from",
    "with",
}


def words(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def grams(seq, size=8):
    return {tuple(seq[i : i + size]) for i in range(len(seq) - size + 1)}


def fetch(cfg):
    base = f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{cfg['source_revision']}"
    for name, (local, digest) in cfg["source_files"].items():
        path = Path(local)
        if not path.exists():
            with urlopen(f"{base}/{name}", timeout=35) as stream:
                data = stream.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected upstream SHA-256 for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".pending")
            temp.write_bytes(data)
            temp.replace(path)
        verify(path, digest)


def source_order(cfg):
    raw = read_json(Path(cfg["source_files"]["SVAMP.json"][0]))
    derived = Path(cfg["source_files"]["data/mawps-asdiv-a_svamp/dev.csv"][0]).read_text()
    author = list(csv.DictReader(io.StringIO(derived)))
    if len(raw) != 1000 or len(author) != 1000 or len({row["ID"] for row in raw}) != 1000:
        raise ValueError("The author's dataset inventory changed")
    by_text = defaultdict(list)
    for item in raw:
        by_text[words(item["Body"] + " " + item["Question"])].append(item)
    ordered = []
    for index, item in enumerate(author):
        numbers = item["Numbers"].split()
        text = re.sub(
            r"number(\d+)", lambda match, values=numbers: values[int(match.group(1))], item["Question"]
        )
        matches = by_text.get(words(text), ())
        if len(matches) == 1:
            ordered.append((index, item["Body"], matches[0]))
    if len({row["ID"] for _, _, row in ordered}) != len(ordered):
        raise ValueError("Duplicate correspondence between the author files")
    return ordered


def filter_overlap(ordered):
    fitted = read_json(phase.ORIGINAL)
    extra = read_json(phase.PLAN)
    prior = [r["question"] for task in ("gsm_diag", "mbpp_diag") for r in load_rows(task)]
    pilot = read_json(revision.baseline.LOCK)["evaluation_only_samples"]
    prior.extend(r["question"] for rows in pilot.values() for r in rows)
    prior.extend(
        f"{story} {question} {work}"
        for group in (fitted["construction"], fitted["independent"], extra["independent"])
        for story, a, b, work in group
        for question in (a, b)
    )
    prior.extend(fitted["protect_code"] + fitted["independent_code"])
    prior_tokens = [words(row) for row in prior]
    prior_text = {" " + " ".join(row) + " " for row in prior_tokens}
    past_grams = {item for row in prior_tokens for item in grams(row)}
    clean, dropped = [], []
    for wrapper in ordered:
        _, _, row = wrapper
        tokens = words(row["Body"] + " " + row["Question"])
        flattened = " " + " ".join(tokens) + " "
        if any(flattened in old or old in flattened for old in prior_text) or grams(tokens) & past_grams:
            dropped.append(row["ID"])
        else:
            clean.append(wrapper)
    return clean, {"compared_source_prompts": len(prior_tokens), "excluded_ids": dropped}


def contiguous_blocks(ordered, n_blocks):
    """Partition author's order into lexical proxies, with one chosen item per block."""
    features = []
    for _, body, _ in ordered:
        terms = [t for t in words(body) if t not in STOPWORDS and not re.fullmatch(r"number\d+|\d+", t)]
        features.append({(t,) for t in terms} | grams(terms, 2))
    frequencies = Counter(t for doc in features for t in doc)
    vocabulary = {t: index for index, t in enumerate(sorted(frequencies))}
    row_ids, cols, weights = [], [], []
    size = len(ordered)
    for index, doc in enumerate(features):
        if not doc:
            raise ValueError("Cannot infer a lexical story vector for an empty body")
        values = [np.log((1.0 + size) / (1.0 + frequencies[t])) + 1.0 for t in sorted(doc)]
        norm = np.linalg.norm(values)
        row_ids.extend([index] * len(doc))
        cols.extend(vocabulary[t] for t in sorted(doc))
        weights.extend(x / norm for x in values)
    sparse = csr_matrix((weights, (row_ids, cols)), shape=(size, len(vocabulary)))
    gram = (sparse @ sparse.T).toarray()
    partial = np.pad(gram.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    costs = np.full((size + 1, size + 1), np.inf)
    for last in range(1, size + 1):
        first = np.arange(last)
        length = last - first
        similarity = partial[last, last] - partial[last, first] - partial[first, last] + partial[first, first]
        costs[first, last] = length - similarity / length
    back = np.zeros((n_blocks + 1, size + 1), dtype=np.int32)
    previous = np.full(size + 1, np.inf)
    previous[0] = 0
    for k in range(1, n_blocks + 1):
        current = np.full(size + 1, np.inf)
        for last in range(k, size - n_blocks + k + 1):
            candidates = previous[k - 1 : last] + costs[k - 1 : last, last]
            best = int(np.argmin(candidates))
            current[last] = candidates[best]
            back[k, last] = best + k - 1
        previous = current
    blocks, last = [], size
    for k in range(n_blocks, 0, -1):
        first = int(back[k, last])
        blocks.append(ordered[first:last])
        last = first
    if last or len(blocks) != n_blocks or min(map(len, blocks)) == 0:
        raise ValueError("Could not partition author order into nonempty lexical blocks")
    return list(reversed(blocks))


def checkpoint(cfg, alias):
    if alias == cfg["candidate"]:
        path = Path("/tmp/dry_disutil_20261218") / phase.STEM / alias
        receipt = path / "fusion.json"
        verify(receipt, cfg["candidate_manifest_sha256"])
        verify(REPORTS / f"{phase.STEM}_lock.json", cfg["phase_engine_lock_sha256"])
        manifest = read_json(receipt)
        verify(REPORTS / f"{phase.STEM}_lock.json", manifest["lock_sha256"])
        shards = manifest["shards"]
    elif alias in cfg["teacher_manifests"]:
        path = revision.MODELS / alias
        receipt = path / "source.json"
        verify(receipt, cfg["teacher_manifests"][alias])
        shards = {
            entry["path"]: entry["lfs"]["oid"]
            for entry in read_json(receipt)["entries"]
            if entry["path"].endswith(".safetensors")
        }
    else:
        raise ValueError(f"unexpected model {alias}")
    return path, receipt, shards


def freeze(cfg):
    verify(diagnostic.LOCK, cfg["original_development_lock_sha256"])
    verify(REPORTS / f"{phase.STEM}_scores.json", cfg["candidate_development_sha256"])
    freeze_development = diagnostic.freeze(read_json(diagnostic.PLAN))
    gen = freeze_development["archived_code_settings"]["config"]
    fetch(cfg)
    manifests = {
        name: sha(checkpoint(cfg, name)[1]) for name in (*cfg["teacher_manifests"], cfg["candidate"])
    }
    fingerprint = {
        "plan_sha256": sha(PLAN),
        "script_sha256": sha(Path(__file__)),
        "generation_config_sha256": sha(revision.baseline.GENERATION),
        "development_lock_sha256": sha(diagnostic.LOCK),
        "model_manifests": manifests,
        "tokenizer_sha256": freeze_development["archived_code_settings"]["tokenizer_hash"],
        "source_files": cfg["source_files"],
        "source_revision": cfg["source_revision"],
        "primary": cfg["primary"],
        "secondary": cfg["secondary"],
        "calibration_tokens": 0,
    }
    if LOCK.exists():
        existing = read_json(LOCK)
        if any(existing[k] != v for k, v in fingerprint.items()):
            raise ValueError("SVAMP settings or sources changed after freeze")
        return existing
    ordered = source_order(cfg)
    eligible, exclusions = filter_overlap(ordered)
    blocks = contiguous_blocks(eligible, cfg["inferred_family_count"])
    tokenizer = Tokenizer.from_file(gen["tokenizer"])
    token_native = Tokenizer.from_file(str(revision.MODELS / "olmo-math31" / "tokenizer.json"))
    cohort = []
    for index, block in enumerate(blocks):

        def priority(entry):
            return hashlib.sha256((cfg["selection_salt"] + entry[2]["ID"]).encode()).digest()

        ordinal, _, item = min(block, key=priority)
        row = {
            "id": item["ID"],
            "question": item["Body"].strip() + " " + item["Question"].strip(),
            "answer": str(item["Answer"]),
            "task": "gsm_diag",
        }
        text, budget = prompt(row, gen)
        words_in = tokenizer.encode(text, add_special_tokens=False).ids
        if words_in != token_native.encode(text, add_special_tokens=False).ids:
            raise ValueError(f"The common prompt diverged across tokenizers for {row['id']}")
        cohort.append(
            {
                "row": row,
                "input_ids": words_in,
                "limit": budget,
                "inferred_family": index,
                "author_csv_row": ordinal,
                "block_author_csv_range": [block[0][0], block[-1][0]],
                "n_eligible_in_block": len(block),
                "source_type": item["Type"],
            }
        )
    result = {
        **fingerprint,
        "orthography_matched_raw_to_author_order": len(ordered),
        "eligible": len(eligible),
        "overlap": exclusions,
        "cohort": cohort,
        "batch_size": gen["batch_size"],
        "cache_length": gen["cache_length"],
        "stop_ids": gen["stops"],
        "family_method": "Segment the original author CSV order by lexical within-block squared error; use one SHA-ranked linked raw row per inferred block.",
    }
    write_json(LOCK, result)
    return result


@torch.inference_mode()
def run(cfg, alias, device):
    lock = freeze(cfg)
    path, receipt, shards = checkpoint(cfg, alias)
    OUT.mkdir(parents=True, exist_ok=True)
    record = OUT / f"{alias}.json"
    if record.exists():
        raise FileExistsError(record)
    for name, expected in shards.items():
        verify(path / name, expected)
    gen = read_json(revision.baseline.GENERATION)
    tok = Tokenizer.from_file(gen["tokenizer"])
    torch.set_num_threads(6)
    torch.manual_seed(gen["seed"])
    torch.cuda.set_device(device)
    model, loading = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
        trust_remote_code=False,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"The SVAMP model failed a strict load: {alias}")
    model = model.eval().to(device)
    params = sum(t.numel() for t in model.parameters())
    if params != 7_298_011_136:
        raise ValueError("Unexpected parameter count")
    inputs = sorted(((r["row"], r["input_ids"], r["limit"]) for r in lock["cohort"]), key=lambda r: len(r[1]))
    with decoder_layer_rope():
        decoder = Decoder(model, batch=lock["batch_size"], context=lock["cache_length"])
        check = decoder.verify(inputs[0][1][:40])
        print(alias, "SVAMP ready", check, flush=True)
        rows = []
        for r, text, count, finish in decoder.generate(inputs, lock["stop_ids"], tok, early_stop):
            rows.append({"id": r["id"], "text": text, "tokens": count, "finish": finish, **score(r, text)})
            if len(rows) % 25 == 0:
                print(alias, len(rows), "SVAMP", flush=True)
    if len(rows) != len(inputs):
        raise ValueError("Incomplete natural evaluation")
    write_json(
        record,
        {
            "lock_sha256": sha(LOCK),
            "model_manifest_sha256": sha(receipt),
            "name": alias,
            "params": params,
            "verification": check,
            "rows": rows,
        },
    )
    print(alias, "sealed", sha(record), flush=True)


def label(row, metric):
    if metric == "completion_rate":
        return row["finish"] != "length"
    return revision.passed(row, metric)


def report(cfg):
    lock = freeze(cfg)
    order = [r["row"]["id"] for r in lock["cohort"]]
    aliases = ("olmo-code", cfg["candidate"], "olmo-math31")
    outputs, receipts = {}, {}
    for alias in aliases:
        path = OUT / f"{alias}.json"
        if alias == "olmo-math31" and not path.exists():
            continue
        result = read_json(path)
        verify(LOCK, result["lock_sha256"])
        rows = result["rows"]
        if result["model_manifest_sha256"] != lock["model_manifests"][alias] or result["name"] != alias:
            raise ValueError("SVAMP model provenance mismatch")
        if len(rows) != len(order) or {r["id"] for r in rows} != set(order):
            raise ValueError("SVAMP models do not have paired inputs")
        outputs[alias] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in rows}
        receipts[alias] = {"raw_output_sha256": sha(path), "verification": result["verification"]}
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    samples = rng.integers(0, len(order), size=(cfg["bootstrap_reps"], len(order)))
    scores = {}
    for metric in (cfg["primary"], *cfg["secondary"]):
        hit = {name: [label(rows[i], metric) for i in order] for name, rows in outputs.items()}
        a, b = hit[cfg["candidate"]], hit["olmo-code"]
        scores[metric] = {
            "counts": {name: sum(hit_rows) for name, hit_rows in hit.items()},
            "candidate_vs_code": diagnostic.paired(a, b, samples),
            "wins_vs_code": [i for i, x, y in zip(order, a, b, strict=True) if x and not y],
            "losses_vs_code": [i for i, x, y in zip(order, a, b, strict=True) if y and not x],
        }
        if "olmo-math31" in hit:
            scores[metric]["candidate_vs_math"] = diagnostic.paired(a, hit["olmo-math31"], samples)
    write_json(
        SCORES,
        {
            "lock_sha256": sha(LOCK),
            "model_outputs": receipts,
            "metrics": scores,
            "rows": outputs,
            "n": len(order),
            "formal_gate": False,
        },
    )
    print(scores, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        locked = freeze(cfg)
        print("frozen", sha(LOCK), len(locked["cohort"]), "from", locked["eligible"], flush=True)
    elif args.action == "run" and args.name:
        run(cfg, args.name, args.device)
    elif args.action == "report":
        report(cfg)
    else:
        parser.error("run requires a registered model name")


if __name__ == "__main__":
    main()
