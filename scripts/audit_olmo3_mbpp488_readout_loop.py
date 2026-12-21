"""Diagnose a revealed MBPP repetition without fitting or editing a checkpoint."""

from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_remaining_public_mbpp as public
from scripts.ifeval_run import sha, verify, write_json


CASE = "mbpp-test-488"
STAGES = (public.prior.PARENT, public.existing.exact.ROLE, public.existing.JOINT_ROLE)
OUTPUT = public.REPORT / "mbpp488_readout_loop.json"
PIVOT = 29
PARENT_TOKEN, LOOP_TOKEN = 14531, 320
MOTIF = [353, 320, 16, 611, 320, 53691, 52364, 611, 220, 20, 595]


def observed_scores(scores, tok, focus):
    order = torch.argsort(scores, descending=True, stable=True)
    total = torch.logsumexp(scores, 0)
    tokens = list(dict.fromkeys([*order[:8].tolist(), *focus]))
    result = []
    for token in tokens:
        rival = int(order[1] if int(order[0]) == token else order[0])
        result.append({"id": token, "text": tok.decode([token], skip_special_tokens=False),
                       "logit": float(scores[token]), "probability": float(torch.exp(scores[token] - total)),
                       "rank": int((order == token).nonzero().item()) + 1,
                       "margin_vs_best_other": float(scores[token] - scores[rival])})
    return {"top": int(order[0]), "top_vs_second": float(scores[order[0]] - scores[order[1]]), "scores": result}


class Probe(LogitsProcessor):
    def __init__(self, width, lane, stem, stops, tok, focus, force=None):
        self.width, self.lane, self.stem = width, lane, stem
        self.stops, self.tok, self.focus, self.force = stops, tok, focus, force
        self.metrics, self.head_hidden, self.head_pivot_logits = {}, None, None

    def capture(self, _module, args, _logits):
        self.hidden = args[0][self.lane, -1].detach()

    def __call__(self, ids, logits):
        step = ids.shape[-1] - self.width
        if step != PIVOT and not 35 <= step <= 57:
            return logits
        prefix = ids[self.lane, self.width:].tolist()
        if any(token in self.stops for token in prefix):
            return logits
        if step == PIVOT:
            if prefix != self.stem:
                raise ValueError("The focal forward did not retain the archived common prefix")
            self.head_hidden = self.hidden.cpu()
            self.head_pivot_logits = logits[self.lane].cpu().clone()
        self.metrics[step] = observed_scores(logits[self.lane], self.tok, self.focus if step == PIVOT else self.stops)
        if self.force is not None and step == PIVOT:
            values = logits.clone()
            values[self.lane].fill_(-torch.inf)
            values[self.lane, self.force] = logits[self.lane, self.force]
            return values
        return logits


@torch.inference_mode()
def generate(net, tok, plan, batch, lane, stem, focus, *, cap, force=None):
    inputs = [case["input_ids"] for case in batch]
    width = max(map(len, inputs))
    pad = net.config.pad_token_id
    device = net.device
    prompt = torch.tensor([[pad] * (width - len(row)) + row for row in inputs], device=device)
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in inputs], device=device)
    stops = set(plan["stops"])
    settings = GenerationConfig(max_new_tokens=cap, do_sample=False, pad_token_id=pad,
                                eos_token_id=sorted(stops), use_cache=True)
    probe = Probe(width, lane, stem, stops, tok, focus, force)
    hook = net.lm_head.register_forward_hook(probe.capture)
    try:
        with olmo_layer_rope(net):
            output = net.generate(input_ids=prompt, attention_mask=mask, generation_config=settings,
                                  logits_processor=[probe])
    finally:
        hook.remove()
    if not torch.equal(output[:, :width], prompt) or probe.head_pivot_logits is None:
        raise ValueError("Matched B4 replay did not reach the requested native competition")
    words = output[lane, width:].tolist()
    eos = next((i for i, token in enumerate(words) if token in stops), None)
    if eos is not None:
        words = words[:eos + 1]
    repetition = next((i for i in range(len(words)) if words[i:i + 4 * len(MOTIF)] == MOTIF * 4), None)
    text = tok.decode(words[:100], skip_special_tokens=False)
    return probe, {"native_eos": words[-1] if eos is not None else None, "tokens": len(words),
                   "forced_token_at_pivot": force, "words": words, "first_four_exact_motifs": repetition,
                   "first_100_tokens": text}


def released(role, words):
    candidates = [row for row in words if row["id"] == CASE]
    if len(candidates) != 1:
        raise ValueError(f"Missing unique exposed diagnostic trajectory for {role}")
    row, = candidates
    return row["tokens"] + ([row["terminal"]] if row["terminal"] is not None else [])


@torch.inference_mode()
def run():
    plan = public.freeze()
    settings = public.prior.freeze()
    registration = public.prior.pinned(public.JOINT)
    specs = plan["models"] | {public.existing.JOINT_ROLE: registration["model"]}
    rows = public.prior.READ(public.CASES)
    position, = (i for i, item in enumerate(rows) if item["id"] == CASE)
    offset = position - position % 4
    lane = position - offset
    batch = rows[offset:offset + 4]
    if len(batch) != 4:
        raise ValueError("The focal example must use its original genuine four-lane geometry")
    archived, pins = {}, {str(path): sha(path) for path in (Path(__file__), public.LOCK, public.JOINT)}
    for role in STAGES:
        raw, receipt = public.paths(role, 4)
        verify(raw, public.prior.READ(receipt)["raw_sha256"])
        archived[role] = released(role, public.prior.READ(raw)["rows"])
        pins[str(receipt)] = sha(receipt)
    stem = archived[STAGES[0]][:PIVOT]
    if any(archived[role][:PIVOT] != stem for role in STAGES) or tuple(archived[role][PIVOT] for role in STAGES) != (
        PARENT_TOKEN, LOOP_TOKEN, LOOP_TOKEN,
    ):
        raise ValueError("The previously measured branch identity changed")
    focus = sorted({*settings["edited"], *plan["stops"], PARENT_TOKEN, LOOP_TOKEN})
    with public.prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        nets, witnesses, natural, rounds, swaps = {}, {}, {}, {}, {}
        for role in STAGES:
            net, tok = public.prior.model({"models": specs}, role, device)
            nets[role] = (net, tok)
            probe, observed = generate(net, tok, plan, batch, lane, stem, focus, cap=79)
            if observed["words"] != archived[role][:79]:
                raise ValueError(f"Short A/A replay differs from the exposed natural rollout in {role}")
            witnesses[role], natural[role], rounds[role] = probe, observed, probe.metrics
            pair = {row["id"]: row for row in probe.metrics[PIVOT]["scores"] if row["id"] in (PARENT_TOKEN, LOOP_TOKEN)}
            print("native pivot", role, pair, flush=True)
        parent = witnesses[STAGES[0]]
        changes = {}
        for role, probe in witnesses.items():
            moved = (probe.head_pivot_logits != parent.head_pivot_logits).nonzero().flatten().tolist()
            changes[role] = {"hidden_bitwise_equal_to_parent": torch.equal(probe.head_hidden, parent.head_hidden),
                             "different_full_logits": len(moved), "different_full_logit_ids": moved}
        for role, token in [(STAGES[1], PARENT_TOKEN), (STAGES[2], PARENT_TOKEN), (STAGES[0], LOOP_TOKEN)]:
            net, tok = nets[role]
            _, result = generate(net, tok, plan, batch, lane, stem, focus, cap=plan["cap"], force=token)
            result["equals_entire_parent_archive"] = result["words"] == archived[STAGES[0]]
            result["equals_entire_exact_archive"] = result["words"] == archived[STAGES[1]]
            swaps[role] = result
            print("single action", role, {key: value for key, value in result.items() if key not in ("words", "first_100_tokens")}, flush=True)
        parent_row = nets[STAGES[0]][0].lm_head.weight[LOOP_TOKEN].detach().clone()
        exact, tok = nets[STAGES[1]]
        exact_row = exact.lm_head.weight[LOOP_TOKEN].detach().clone()
        try:
            exact.lm_head.weight[LOOP_TOKEN].copy_(parent_row)
            restored_probe, reverted = generate(exact, tok, plan, batch, lane, stem, focus, cap=plan["cap"])
        finally:
            exact.lm_head.weight[LOOP_TOKEN].copy_(exact_row)
        reverted["pivot"] = restored_probe.metrics[PIVOT]
        reverted["matches_parent_archive"] = reverted["words"] == archived[STAGES[0]]
        result = {"pins": pins, "gpu": plan["gpu"], "scope": "Diagnostic only. No scoring assertions, reference code, fitting or new public data.",
                  "case": CASE, "batch_ids": [r["id"] for r in batch], "lane": lane, "pivot": PIVOT,
                  "prompt_lengths": [len(r["input_ids"]) for r in batch], "motif": MOTIF,
                  "native_replays_cap79": natural, "native_full_logit_change_vs_parent": changes,
                  "native_pivot_and_repeated_state_metrics": rounds, "single_token_interventions": swaps,
                  "restore_only_loop_row_from_parent_to_exact": reverted,
                  "physical_loop_row_delta_l2": float((exact_row.float() - parent_row.float()).norm())}
        write_json(OUTPUT, result)
        print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
