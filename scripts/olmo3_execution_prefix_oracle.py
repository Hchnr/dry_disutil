"""Find genuine self-completions reached by brief interventions on old code failures."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_qk_action_exchange as parent
from scripts.ifeval_run import sha, verify, write_json


REPORT = parent.REPORT.with_name("physical_compression_execution_prefix")
WORK = parent.WORK.with_name(REPORT.name)
LOCK = REPORT / "oracle_protocol.json"
ROLLOUTS = REPORT / "oracle_receipt.json"
BASE = parent.BASELINE
PILOT_CAP = 384
TEMPERATURES = (0.35, 0.65)
SAMPLES = 8
DOSES = (1, 4, 12, 24, 48)
SEED = 418099
DONOR_LIMIT = 3


def row_hash(group, identifier):
    return hashlib.sha256(f"closed-code-prefix/{group}/{identifier}".encode()).digest()


def freeze():
    read = parent.core.panel.read
    if LOCK.exists():
        plan = read(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    upstream = parent.freeze()
    raw = {k: parent.WORK / f"{BASE}_{k}.json" for k in ("code", "math")}
    checked = {}
    for domain, p in raw.items():
        outcome = read(p)
        verify(parent.LOCK, outcome["protocol_sha256"])
        scores = read(parent.REPORT / f"{BASE}_scores.json")
        verify(p, scores["domains"][domain]["sha256"])
        checked[domain] = {r["id"]: r for r in outcome["rows"]}
        if checked[domain].keys() != {q["id"] for q in upstream["cases"][domain]}:
            raise ValueError("The archived development generation and cases differ")
    targets, guards = [], {}
    for split, cases in upstream["cases"].items():
        supported = []
        for q in cases:
            row = checked[split][q["id"]]
            if row["strict"]:
                supported.append(q | {"generated": row["tokens"]})
            elif split == "code":
                targets.append(q | {"archived_failure": row})
        guards[split] = sorted(supported, key=lambda r: row_hash(split, r["id"]))[:8]
    if not targets or any(len(guards[k]) < 5 for k in guards):
        raise ValueError("Incomplete old failures or old successful guard coverage")
    # One pre-existing successful old program was generated with a compiled framing
    # variant. Explicit re-scoring checks that its stored output is usable as a donor.
    foreign = parent.core.panel.WORK / "compiled_code_framing/compiled_framing_code.json"
    foreign_summary = parent.core.panel.REPORT / "compiled_code_framing/compiled_framing.json"
    dependencies = [Path(__file__), Path(parent.__file__), parent.LOCK, parent.REPORT / f"{BASE}_scores.json",
                    *raw.values(), Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/code_test.py")]
    donor_rows = {}
    if foreign.exists():
        dependencies.append(foreign)
        if foreign_summary.exists():
            dependencies.append(foreign_summary)
        tok = Tokenizer.from_file(str(Path(upstream["baseline"]["path"]) / "tokenizer.json"))
        old = {r["id"]: r for r in read(foreign)["rows"]}
        for q in targets:
            row = old.get(q["id"])
            if row and row["finish"] == "eos":
                decoded = tok.decode(row["tokens"], skip_special_tokens=False)
                if parent.core.panel.program_score(q, decoded)[0]:
                    donor_rows[q["id"]] = row["tokens"]
    plan = {
        "pins": {str(p): sha(p) for p in dependencies}, "model": upstream["baseline"],
        "targets": targets, "guards": guards, "old_donor_tokens": donor_rows,
        "stops": upstream["stops"], "cap": upstream["caps"]["code"], "pilot_cap": PILOT_CAP,
        "temperatures": TEMPERATURES, "samples": SAMPLES, "seed": SEED, "doses": DOSES,
        "donor_limit": DONOR_LIMIT,
        "scope": "Use every old exposed closed-program failure of the immutable student. On the same H100, "
                 "get a single-row greedy baseline, sample two small batches of alternate self-rollouts, and "
                 "test briefly forced prefixes from strictly successful donors followed by fully free greedy "
                 "continuation. Keep the shortest admissible dose from the frozen grid. Preserve the "
                 "actual competitive actions and BF16 logit pairs for readout fitting. "
                 "No recent reserved prompts, generated tokens, or outcomes are read.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def common_prefix(a, b):
    return next((i for i, (t, u) in enumerate(zip(a, b)) if t != u), min(len(a), len(b)))


class BranchPatch(LogitsProcessor):
    def __init__(self, prompt, failed, desired, pivot, n):
        self.prompt, self.failed, self.desired, self.pivot, self.n = prompt, failed, desired, pivot, n
        self.steps = []

    def __call__(self, input_ids, logits):
        step = input_ids.shape[1] - len(self.prompt)
        if not self.pivot <= step < self.pivot + self.n:
            return logits
        if input_ids.shape[0] != 1 or input_ids[0].tolist() != self.prompt + self.desired[:step]:
            raise ValueError("Branch intervention never reached the specified native prefix")
        original = int(logits[0].argmax())
        if step == self.pivot and original != self.failed[step]:
            raise ValueError("Original action is not reproduced at the intervention point")
        target = self.desired[step]
        rival = int(logits[0].detach().scatter(0, torch.tensor([target], device=logits.device), -torch.inf).argmax())
        if target != original:
            choices = torch.topk(logits[0].float(), 5).indices.tolist()
            self.steps.append({"generated_index": step, "target": target, "rival": rival, "top": choices,
                               "target_minus_rival": float(logits[0, target].float() - logits[0, rival].float())})
        selected = logits.clone()
        selected[0].fill_(-torch.inf)
        selected[0, target] = logits[0, target]
        return selected


def score_program(case, tokenizer, outputs, stops):
    result = []
    length = len(case["input_ids"])
    for seq in outputs.tolist():
        if seq[:length] != case["input_ids"]:
            raise ValueError("The decoder changed the native program prompt")
        output = seq[length:]
        stop = next((i for i, t in enumerate(output) if t in stops), None)
        tokens = output[:stop]
        finish = "eos" if stop is not None else "length"
        passed, detail = parent.core.panel.program_score(case, tokenizer.decode(tokens, skip_special_tokens=False))
        result.append({"tokens": tokens, "finish": finish, "correct": passed, "strict": passed and finish == "eos",
                       "score": detail})
    return result


def generate(net, tok, case, plan, branch=None, temperature=None, seed=None):
    draw = temperature is not None
    count = plan["samples"] if draw else 1
    if seed is not None:
        torch.manual_seed(seed)
    inputs = torch.tensor(case["input_ids"], device=net.device)[None, :].repeat(count, 1)
    settings = {
        "max_new_tokens": plan["pilot_cap"] if draw else plan["cap"],
        "do_sample": draw, "pad_token_id": net.config.pad_token_id,
        "eos_token_id": sorted(plan["stops"]), "use_cache": True,
    }
    if draw:
        settings.update({"temperature": temperature, "top_p": 0.92, "top_k": 30})
    with olmo_layer_rope(net):
        generated = net.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                 generation_config=GenerationConfig(**settings),
                                 logits_processor=LogitsProcessorList([branch] if branch else []))
    return score_program(case, tok, generated, set(plan["stops"]))


@torch.inference_mode()
def probe(plan, device):
    net = parent.open_model(plan["model"], device)
    tok = Tokenizer.from_file(str(Path(plan["model"]["path"]) / "tokenizer.json"))
    out = {}
    for index, case in enumerate(plan["targets"]):
        identifier = case["id"]
        if tok.encode(case["prompt"], add_special_tokens=False).ids != case["input_ids"]:
            raise ValueError(f"Noncanonical prompt {identifier}")
        natural = generate(net, tok, case, plan)[0]
        options = []
        record = {"natural": natural, "samples": {}, "attempts": []}
        out[identifier] = record
        if natural["strict"]:
            print(identifier, "natural single-row pass", flush=True)
            continue
        for j, temp in enumerate(plan["temperatures"]):
            rows = generate(net, tok, case, plan, temperature=temp, seed=plan["seed"] + 100*index + j)
            record["samples"][str(temp)] = rows
            options.extend((f"self:{temp}:{i}", r["tokens"]) for i, r in enumerate(rows) if r["strict"])
        if identifier in plan["old_donor_tokens"]:
            options.append(("old_closed_code", plan["old_donor_tokens"][identifier]))
        ordered = sorted(options, key=lambda r: (-common_prefix(natural["tokens"], r[1]), r[0]))
        distinct = {}
        for name, tokens in ordered:
            pivot = common_prefix(natural["tokens"], tokens)
            if pivot < min(len(natural["tokens"]), len(tokens)):
                distinct.setdefault(tuple(tokens), (name, pivot))
        ranked = list(distinct.items())[:plan["donor_limit"]]
        for n in plan["doses"]:
            for tokens, (name, pivot) in ranked:
                if pivot+n > len(tokens):
                    continue
                branch = BranchPatch(case["input_ids"], natural["tokens"], list(tokens), pivot, n)
                forced = generate(net, tok, case, plan, branch=branch)[0]
                attempt = {"donor": name, "first_different": pivot, "forced_count": n, "branch_words": list(tokens[:pivot+n]),
                           "competitive_steps": branch.steps, "generated": forced}
                record["attempts"].append(attempt)
                if forced["strict"]:
                    record["winning"] = attempt
                    break
            if "winning" in record:
                break
        print(identifier, "natural", natural["score"], "strict sampled donors", len(options),
              "attempts", len(record["attempts"]),
              "winning dose", record.get("winning", {}).get("forced_count"), flush=True)
    path = WORK / "oracle_all.json"
    write_json(path, {"protocol_sha256": sha(LOCK), "outcomes": out})
    summary = {key: {"natural_strict": row["natural"]["strict"], "attempts": len(row["attempts"]),
                     "sample_strict": sum(x["strict"] for group in row["samples"].values() for x in group),
                     "winning_dose": row.get("winning", {}).get("forced_count"),
                     "competitive_steps": len(row.get("winning", {}).get("competitive_steps", []))}
               for key, row in out.items()}
    write_json(ROLLOUTS, {"protocol_sha256": sha(LOCK), "raw": str(path), "raw_sha256": sha(path),
                          "gpu": device.index, "summary": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    with (parent.core.panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        probe(plan, device)
