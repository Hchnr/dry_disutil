"""Compare the same two B4 hidden states across physical projection and graft weights."""

import argparse
from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_mbpp488_readout_loop as public_diagnostic
from scripts import audit_olmo3_projection_archive_releases as source_diagnostic
from scripts import eval_olmo3_parent_projection_retrospective as retrospective
from scripts import olmo3_archive_branch_graft as graft
from scripts import olmo3_parent_projection as projection
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = graft.REPORT / "retrospective_mechanism"
LOCK = REPORT / "protocol.json"
MATCHED = REPORT / "matched.json"
NATURAL = REPORT / "mbpp488_natural.json"
ROW = 320


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    fit, reload, requirements = (prior.pinned(path) for path in (graft.FIT, graft.RELOAD, graft.REQUIREMENTS))
    if (not fit["published"] or not reload["reload_pass"] or reload["positions"] != len(requirements["positions"]) or
            reload["failures"] or reload["immutable_conflicts"]):
        raise ValueError("The physically written graft did not pass its independent reloaded archive")
    verify(graft.MODEL, fit["pins"][str(graft.MODEL)])
    verify(graft.FIT, reload["pins"][str(graft.FIT)])
    verify(graft.REQUIREMENTS, reload["pins"][str(graft.REQUIREMENTS)])
    frozen = prior.pinned(source_diagnostic.LOCK)
    source = prior.pinned(source_diagnostic.TARGETS)
    pos, = (row for row in source["paths"] if row["id"] == source_diagnostic.POSITIVE and row["shape"] == 4 and row["strict"])
    original = retrospective.freeze()
    old_probe = prior.pinned(public_diagnostic.OUTPUT)
    rows = prior.READ(retrospective.public.CASES)
    index, = (i for i, item in enumerate(rows) if item["id"] == public_diagnostic.CASE)
    start = index - index % 4
    old_batch = rows[start:start + 4]
    if [row["id"] for row in old_batch] != old_probe["batch_ids"]:
        raise ValueError("The already exposed prompt no longer has its original true B4 siblings")
    private_raw = retrospective.WORK / f"{projection.ROLE}_b4.json"
    receipt = retrospective.REPORT / private_raw.name
    verify(private_raw, prior.READ(receipt)["raw_sha256"])
    old_tokens = public_diagnostic.released(projection.ROLE, prior.READ(private_raw)["rows"])
    state = frozen["groups"][pos["id"]]
    source_batch = state["batch"]
    if [row["id"] for row in source_batch] != pos["batch_ids"] or len(source_batch) != 4:
        raise ValueError("The strict lifted branch no longer has its original true B4 siblings")
    cases = {
        "modular_correct_archive": {"id": pos["id"], "batch": compact(source_batch), "lane": state["focal_lane"],
                                    "prefix": pos["tokens"][:61], "competitor": 1510, "certified_target": ROW},
        "mbpp488_exposed_loop": {"id": public_diagnostic.CASE, "batch": compact(old_batch), "lane": index - start,
                                 "prefix": old_tokens[:29], "competitor": 14531, "old_projection_cap": len(old_tokens)},
    }
    models = {projection.ROLE: prior.READ(projection.MODEL), graft.ROLE: prior.READ(graft.MODEL)}
    files = (Path(__file__), source_diagnostic.LOCK, source_diagnostic.TARGETS, projection.MODEL, projection.RELOAD,
             graft.MODEL, graft.FIT, graft.RELOAD, graft.REQUIREMENTS, retrospective.LOCK, retrospective.public.CASES,
             public_diagnostic.OUTPUT, private_raw, receipt)
    plan = {"pins": {str(path): sha(path) for path in files}, "gpu": 2, "shape": 4, "cases": cases,
            "models": models, "stops": original["stops"], "cap": original["cap"], "row": ROW,
            "scope": "The only states are an archive-verified constructive prefix and the previously exposed MBPP 488 loop prefix. Preserve original four-lane inputs and left padding. Hold the focal generated prefix, record all departures, and measure the full native BF16 head at the following action. No other public result or tests used. No optimization, weight writes, or candidate choice."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def compact(rows):
    return [{"id": row["id"], "input_ids": row["input_ids"]} for row in rows]


class HeldPrefix(LogitsProcessor):
    def __init__(self, width, lane, prefix):
        self.width, self.lane, self.prefix = width, lane, prefix
        self.hidden = None
        self.measured = None
        self.deviations = []

    def capture(self, _module, args, _output):
        self.hidden = args[0][self.lane, -1].detach()

    def __call__(self, ids, scores):
        step = ids.shape[1] - self.width
        if ids[self.lane, self.width:].tolist() != self.prefix[:step]:
            raise ValueError("The held native token prefix was not preserved")
        row = scores[self.lane]
        if step == len(self.prefix):
            self.measured = (self.hidden.cpu().clone(), row.cpu().clone())
            return scores
        selected = self.prefix[step]
        winner = int(row.argmax())
        if winner != selected:
            self.deviations.append({"offset": step, "unforced": winner, "held": selected})
        # When the held token is already the greedy action, use the native logits unchanged.
        if winner == selected:
            return scores
        masked = scores.clone()
        masked[self.lane].fill_(-torch.inf)
        masked[self.lane, selected] = row[selected]
        return masked


def generate(net, item, plan, *, hold):
    prompts = [row["input_ids"] for row in item["batch"]]
    width = max(map(len, prompts))
    pad = net.config.pad_token_id
    padded = [[pad] * (width - len(ids)) + ids for ids in prompts]
    mask = [[0] * (width - len(ids)) + [1] * len(ids) for ids in prompts]
    settings = GenerationConfig(max_new_tokens=len(item["prefix"]) + 1 if hold else plan["cap"], do_sample=False,
                                pad_token_id=pad, eos_token_id=sorted(plan["stops"]), use_cache=True)
    kwargs = {}
    if hold:
        probe = HeldPrefix(width, item["lane"], item["prefix"])
        hook = net.lm_head.register_forward_hook(probe.capture)
        kwargs["logits_processor"] = [probe]
    try:
        with olmo_layer_rope(net):
            outputs = net.generate(input_ids=torch.tensor(padded, device=net.device),
                                   attention_mask=torch.tensor(mask, device=net.device),
                                   generation_config=settings, **kwargs).tolist()
    finally:
        if hold:
            hook.remove()
    if any(out[:width] != sent for out, sent in zip(outputs, padded, strict=True)):
        raise ValueError("True B4 prompt geometry changed")
    if hold:
        hidden, scores = probe.measured
        return hidden, scores, {"prefill_width": width, "prior_greedy_deviations": probe.deviations}
    words = outputs[item["lane"]][width:]
    end = next((i for i, token in enumerate(words) if token in plan["stops"]), None)
    return {"generated_tokens": len(words) if end is None else end + 1,
            "native_eos": None if end is None else words[end],
            "pivot_token": words[len(item["prefix"])] if len(words) > len(item["prefix"]) else None,
            "same_prefix_through_pivot": words[:len(item["prefix"])] == item["prefix"]}


def summarize(plan, observed, weights):
    before, after = projection.ROLE, graft.ROLE
    cases = {}
    for name, item in plan["cases"].items():
        old_x, old_scores, _ = observed[before][name]
        new_x, new_scores, _ = observed[after][name]
        focus = [ROW, item["competitor"], *plan["stops"]]
        double_before, double_after = old_x.double(), new_x.double()
        context = {"hidden_bitwise_equal_between_packages": torch.equal(old_x.view(torch.int16), new_x.view(torch.int16)),
                   "hidden_fp64_cosine_between_packages": float(torch.nn.functional.cosine_similarity(double_before, double_after, dim=0)),
                   "hidden_l2": float(double_before.norm()), "changed_full_logits": int((old_scores != new_scores).sum())}
        details = {}
        for role in (before, after):
            _, scores, notes = observed[role][name]
            details[role] = notes | {"top": int(scores.argmax()), "scores": public_diagnostic.observed_scores(scores, observed["tokenizer"], focus),
                                     "gap_320_minus_fixed_competitor": float(scores[ROW] - scores[item["competitor"]])}
        dots = {}
        for token in focus:
            delta = weights[after][token] - weights[before][token]
            norm = float(delta.norm())
            dot = float(double_before @ delta)
            dots[token] = {"delta_row_l2": norm, "fp64_old_hidden_dot_bf16_delta_row": dot,
                           "fp64_new_hidden_dot_bf16_delta_row": float(double_after @ delta),
                           "epsilon_between_native_delta_and_fp64_with_old_hidden": float(new_scores[token] - old_scores[token]) - dot,
                           "cosine_old_hidden_and_delta_row": dot / (context["hidden_l2"] * norm) if norm else None}
        cases[name] = {"context": context, "roles": details, "weights": dots}
    two = [observed[before][name][0].double() for name in plan["cases"]]
    return {"pins": {str(LOCK): sha(LOCK)}, "gpu": plan["gpu"], "shape": 4, "cases": cases,
            "archive_context_cosine_vs_known_loop_context": float(torch.nn.functional.cosine_similarity(*two, dim=0))}


@torch.inference_mode()
def run(plan, natural=False):
    before, after = projection.ROLE, graft.ROLE
    rows = sorted({ROW, *plan["stops"], *(item["competitor"] for item in plan["cases"].values())})
    weights = {role: dict(zip(rows, prior.head_rows(spec, rows).double(), strict=True)) for role, spec in plan["models"].items()}
    observed = {}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role in (before, after):
            net, tok = prior.model(plan, role, device)
            observed["tokenizer"] = tok
            observed[role] = {name: generate(net, item, plan, hold=True) for name, item in plan["cases"].items()}
            print(role, {name: float(scores[ROW] - scores[plan["cases"][name]["competitor"]])
                         for name, (_, scores, _) in observed[role].items()}, flush=True)
            if role == before:
                del net
        result = summarize(plan, observed, weights)
        write_json(MATCHED, result)
        print(MATCHED, flush=True)
        if natural:
            item = plan["cases"]["mbpp488_exposed_loop"]
            result = generate(net, item, plan, hold=False)
            write_json(NATURAL, {"pins": {str(path): sha(path) for path in (LOCK, MATCHED)},
                                 "old_projection_tokens": item["old_projection_cap"], "graft": result})
            print(NATURAL, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural-488", action="store_true")
    cli = parser.parse_args()
    run(freeze(), natural=cli.natural_488)
