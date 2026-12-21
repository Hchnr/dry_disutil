"""Replay single early code decisions on two fixed Q/K-exchange outcome changes."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_kl_budget_fresh_holdout as frozen
from scripts import olmo3_qk_action_exchange as exchange
from scripts.ifeval_run import sha, verify, write_json


REPORT = exchange.REPORT / "code_fork_replay"
WORK = exchange.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CONFIRM = exchange.REPORT / "canonical_sdpa_code_confirmation"
REFERENCE = CONFIRM.parent.parent.parent.parent / "weight_statistics" / "olmo3_fused_qk_sensitivity"
REFERENCE = REFERENCE / "fixed_weight_budget" / "frozen_generation_supplement" / "canonical_sdpa"
DOSES = (0, 1, 4)


def open_rows(path, lock, related=None):
    if related:
        receipt = exchange.core.panel.read(related)
        verify(lock, receipt["protocol_sha256"])
        if Path(receipt["raw_path"]) != path:
            raise ValueError("Completion receipt differs from the requested raw trace")
        verify(path, receipt["raw_sha256"])
    data = exchange.core.panel.read(path)
    verify(lock, data["protocol_sha256"])
    return {r["id"]: r for r in data["rows"]}


def freeze():
    if LOCK.exists():
        plan = exchange.core.panel.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    old = exchange.freeze()
    reader = exchange.core.panel.read
    baseline, action, local = exchange.BASELINE, *exchange.ROLES
    root_raw = {r: exchange.WORK/f"{r}_code.json" for r in (baseline, action)}
    exposed = {r: open_rows(raw, exchange.LOCK) for r, raw in root_raw.items()}
    newest_receipts = {baseline: REFERENCE/f"{baseline}_code_completion.json"} | {
        r: CONFIRM/f"{r}_code_completion.json" for r in (action, local)}
    newest_locks = {baseline: REFERENCE/"protocol.json", action: CONFIRM/"protocol.json", local: CONFIRM/"protocol.json"}
    newest_raw = {r: Path(reader(rec)["raw_path"]) for r, rec in newest_receipts.items()}
    newest = {r: open_rows(raw, newest_locks[r], newest_receipts[r]) for r, raw in newest_raw.items()}
    tracked = (Path(__file__), Path(exchange.__file__), exchange.LOCK, frozen.CASES, CONFIRM/"paired.json",
               REFERENCE/"protocol.json", CONFIRM/"protocol.json", *root_raw.values(), *newest_raw.values(),
               *newest_receipts.values())
    sources = [
        ("exposed_loss", exposed, old["cases"]["code"], action, baseline,
         [i for i, r in exposed[baseline].items() if r["strict"] and not exposed[action][i]["strict"]]),
        ("common_recovery", newest, reader(frozen.CASES)["code"], baseline, action,
         [i for i, r in newest[baseline].items() if not r["strict"] and newest[action][i]["strict"]
          and newest[local][i]["strict"]]),
    ]
    diagnostics = {}
    for label, arms, cases, losing, donor, filtered in sources:
        if len(filtered) != 1:
            raise ValueError("Expected the entire singleton gain or loss set")
        case_id = filtered[0]
        ids = [p["id"] for p in cases]
        start = old["batch"]*(ids.index(case_id)//old["batch"])
        batch = cases[start:start+old["batch"]]
        fail, success = [arms[r][case_id]["tokens"] for r in (losing, donor)]
        fork = next(i for i, pair in enumerate(zip(fail, success)) if pair[0] != pair[1])
        if len(success) < fork+max(DOSES):
            raise ValueError("Donor does not have all the frozen intervention tokens")
        diagnostics[label] = {
            "role": losing, "donor": donor, "id": case_id, "batch": batch, "fork": fork,
            "shared_tokens": fail[:fork], "natural_word": fail[fork], "forced_words": success[fork:fork+max(DOSES)],
            "natural": {r["id"]: arms[losing][r["id"]] for r in batch},
        }
    plan = {
        "pins": {str(p): sha(p) for p in tracked}, "cases": diagnostics, "doses": DOSES,
        "cap": old["caps"]["code"], "stops": old["stops"],
        "scope": "Read-only posthoc code diagnosis. Generate the exact archived batch without intervention, "
                 "then replace one or four generated tokens at the first divergent action using the actual "
                 "successful donor. All other steps and examples remain free greedy. The new results do "
                 "not grade checkpoint quality or select any masks.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


class ForceFork(LogitsProcessor):
    def __init__(self, row, width, original, case, dose):
        self.row, self.width, self.original = row, width, original
        self.case, self.dose = case, dose
        self.log = []

    def __call__(self, input_ids, scores):
        index = input_ids.shape[1] - self.width - self.case["fork"]
        if not 0 <= index < self.dose:
            return scores
        expected = self.original + self.case["shared_tokens"] + self.case["forced_words"][:index]
        if input_ids[self.row].tolist() != expected:
            raise ValueError("Forced prefix differs from the archived shared native cache history")
        target = self.case["forced_words"][index]
        source = int(scores[self.row].argmax())
        if index == 0 and source != self.case["natural_word"]:
            raise ValueError("Natural first fork is not reproducible on this device")
        self.log.append({"offset": index, "expected": source, "forced": target,
                         "natural_minus_forced_logit": float(scores[self.row, source].float() -
                                                            scores[self.row, target].float())})
        result = scores.clone()
        result[self.row].fill_(-torch.inf)
        result[self.row, target] = scores[self.row, target]
        return result


@torch.inference_mode()
def evaluate(plan, device):
    origin = exchange.freeze()
    report = {}
    for label, case in plan["cases"].items():
        spec = exchange.specification(origin, case["role"])
        net = exchange.open_model(spec, device)
        tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        width = max(len(row["input_ids"]) for row in case["batch"])
        pad = net.config.pad_token_id
        stops = set(plan["stops"])
        model_settings = GenerationConfig(max_new_tokens=plan["cap"], do_sample=False, pad_token_id=pad,
                                          eos_token_id=sorted(stops), use_cache=True)
        inputs, attention = [], []
        for row in case["batch"]:
            ids = row["input_ids"]
            if tok.encode(row["prompt"], add_special_tokens=False).ids != ids:
                raise ValueError("Replay tokenizer changed the archived input IDs")
            padding = width-len(ids)
            inputs.append([pad]*padding+ids)
            attention.append([0]*padding+[1]*len(ids))
        pos = next(i for i, r in enumerate(case["batch"]) if r["id"] == case["id"])
        report[label], traces = {}, {}
        with olmo_layer_rope(net):
            for dose in plan["doses"]:
                force = ForceFork(pos, width, inputs[pos], case, dose)
                fresh = net.generate(input_ids=torch.tensor(inputs, device=device),
                                     attention_mask=torch.tensor(attention, device=device),
                                     generation_config=model_settings, logits_processor=LogitsProcessorList([force]))
                outcomes = {}
                for row, seq in zip(case["batch"], fresh.tolist(), strict=True):
                    extra = seq[width:]
                    stop = next((i for i, t in enumerate(extra) if t in stops), None)
                    tokens = extra[:stop]
                    finish = "eos" if stop is not None else "length"
                    naturally = case["natural"][row["id"]]
                    if (dose == 0 or row["id"] != case["id"]) and (tokens != naturally["tokens"] or
                                                                               finish != naturally["finish"]):
                        raise ValueError(f"Matched cached replay drift at {label}/{dose}/{row['id']}")
                    passed, detail = exchange.core.panel.program_score(row, tok.decode(tokens, skip_special_tokens=False))
                    outcomes[row["id"]] = {"tokens": tokens, "finish": finish, "score": detail,
                                           "strict": passed and finish == "eos"}
                if len(force.log) != dose:
                    raise ValueError("Requested intervention was not fully exercised")
                selected = outcomes[case["id"]]
                report[label][str(dose)] = {k: selected[k] for k in ("strict", "finish", "score")} | {
                    "output_length": len(selected["tokens"]), "unchanged_noop_rows": len(outcomes)-1,
                    "forced_steps": force.log}
                traces[str(dose)] = outcomes
                print(label, dose, report[label][str(dose)], flush=True)
        raw = WORK/f"{label}.json"
        write_json(raw, {"protocol_sha256": sha(LOCK), "rows": traces})
        report[label]["raw_sha256"] = sha(raw)
        del net
    write_json(REPORT/"results.json", {"protocol_sha256": sha(LOCK), "replay": report})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=6)
    args = cli.parse_args()
    plan = freeze()
    with (exchange.core.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        evaluate(plan, gpu)
