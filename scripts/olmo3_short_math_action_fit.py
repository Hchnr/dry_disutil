"""Run exact-cache arithmetic counterfactuals and write one bounded physical candidate."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_short_math_action_transfer as trial
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK, BENCH = trial.REPORT, trial.WORK, trial.bench
SOLVER = trial.solver
DISCOVERY_LOCK = REPORT / "discovery.json"
DISCOVERY_RAW = WORK / "discovery.json"
DISCOVERY_FRAMES = WORK / "discovery_frames.pt"
RECEIPT = REPORT / "paired_results.json"


class NativeStep:
    """Capture the residual entering the actual BF16 head and the real logits."""

    def __init__(self, net):
        self.net = net
        self.hidden = None
        self.watched = net.lm_head.register_forward_pre_hook(self.capture)

    def capture(self, _module, arguments):
        self.hidden = arguments[0][0,-1].detach()

    def close(self):
        self.watched.remove()

    def __call__(self, tokens, cache=None):
        ids = torch.tensor([tokens], device=self.net.device)
        return self.net(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def frame(self, state, token):
        return self.hidden.cpu(), state.logits[0,-1].cpu(), token


@contextmanager
def steppable(net):
    step = NativeStep(net)
    try:
        with olmo_layer_rope(net):
            yield step
    finally:
        step.close()


def scores_by_id(plan, role):
    path = trial.path_for("support", role, 0)
    value = BENCH.read(path)
    verify(trial.LOCK, value["protocol_sha256"])
    if value["model_sha256"] != BENCH.object_hash(trial.spec_for(plan, role)):
        raise ValueError(f"Wrong support model for {role}")
    return {r["id"]: r for r in value["rows"]}


def greedy_trace(step, tok, case, plan, capture=False):
    state = step(case["input_ids"])
    tokens, traces, frames = [], [], []
    for _ in range(plan["cap"]):
        logits = state.logits[0,-1]
        target = int(logits.argmax())
        values, indices = logits.float().topk(plan["selection"]["max_rank"])
        traces.append((indices.tolist(), values.tolist()))
        tokens.append(target)
        if capture:
            frames.append(step.frame(state, target))
        if target in plan["stops"] or len(tokens) == plan["cap"]:
            break
        state = step([target], state.past_key_values)
    return trial.score(tok, case, tokens), traces, frames


def source_top(model, case, suffix):
    ids = torch.tensor([case["input_ids"]+suffix[:-1]], device=model.device)
    positions = torch.arange(len(suffix), device=model.device) + len(case["input_ids"]) - 1
    with olmo_layer_rope(model):
        return model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits[0].argmax(-1).tolist()


def proposals(case, strict_teachers, teachers, native, traces, plan):
    if not native["tokens"]:
        return []
    suffix = native["tokens"] + ([native["terminal"]] if native["terminal"] is not None else [])
    actions = {role: source_top(teachers[role], case, suffix) for role in strict_teachers}
    success = {}
    for offset, (ranked, scores) in enumerate(traces):
        native_token = suffix[offset]
        runner = next(t for t in ranked if t != native_token)
        for role, sequence in actions.items():
            token = sequence[offset]
            aliases = set(plan["alias_ids"][role])
            if token == native_token or token not in ranked or token in aliases or aliases.intersection(suffix[:offset]):
                continue
            margin = max(scores)-scores[ranked.index(token)]
            if margin > plan["selection"]["max_gap"]:
                continue
            item = success.setdefault((offset, token), {"offset": offset, "token": token, "native": native_token,
                                                       "runner_up": runner, "gap": margin, "sources": []})
            item["sources"].append(role)
    ranked = sorted(success.values(), key=lambda p: (-len(p["sources"]), p["gap"], -p["offset"], p["token"]))
    return ranked[:plan["selection"]["max_proposals"]]


def continue_from(step, state, tok, case, plan, prefix, token, capture=False):
    cache = deepcopy(state.past_key_values)
    hidden = step.hidden
    tokens = prefix + [token]
    frames = [step.frame(state, token)] if capture else []
    while token not in plan["stops"] and len(tokens) < plan["cap"]:
        next_step = step([token], cache)
        cache = next_step.past_key_values
        token = int(next_step.logits[0,-1].argmax())
        if capture:
            frames.append(step.frame(next_step, token))
        tokens.append(token)
    step.hidden = hidden
    return trial.score(tok, case, tokens), frames


def witness(step, tok, case, plan, native, possible):
    if not possible:
        return [], None, []
    by_offset = {}
    for proposal in possible:
        by_offset.setdefault(proposal["offset"], []).append(proposal)
    state = step(case["input_ids"])
    prefix, parent_frames, contrasts = [], [], []
    suffix = native["tokens"] + ([native["terminal"]] if native["terminal"] is not None else [])
    for offset, expected in enumerate(suffix[:max(by_offset)+1]):
        actual = int(state.logits[0,-1].argmax())
        if actual != expected:
            contrasts.append({"prefix_diverged": offset, "observed_token": expected, "replayed_token": actual})
            break
        if offset in by_offset:
            native_control, _ = continue_from(step, state, tok, case, plan, prefix, actual)
            for proposal in by_offset[offset]:
                candidate, candidate_frames = continue_from(step, state, tok, case, plan, prefix, proposal["token"], True)
                runner = proposal["runner_up"]
                matching_runner = runner == proposal["token"]
                r_control = candidate if matching_runner else continue_from(step, state, tok, case, plan, prefix, runner)[0]
                contrasts.append({"proposal": proposal, "native_control": native_control, "teacher": candidate,
                                  "runner_up": r_control, "runner_up_same_action": matching_runner,
                                  "exact_native_suffix": native_control == native})
                if candidate["strict"] and not native_control["strict"]:
                    return contrasts, proposal | {"result": candidate}, parent_frames + candidate_frames
        if offset < max(by_offset):
            parent_frames.append(step.frame(state, actual))
            prefix.append(actual)
            state = step([actual], state.past_key_values)
    return contrasts, None, []


@torch.inference_mode()
def discover(plan, gpu):
    if DISCOVERY_RAW.exists():
        register = BENCH.read(DISCOVERY_RAW)
        verify(DISCOVERY_LOCK, register["discovery_sha256"])
        verify(DISCOVERY_FRAMES, register["frames_sha256"])
        return
    roles = ("student", "math31", "think")
    support = {role: scores_by_id(plan, role) for role in roles}
    receipt = {"protocol_sha256": sha(trial.LOCK), "implementation_sha256": sha(Path(__file__)),
               "support_sha256": {role: sha(trial.path_for("support", role, 0)) for role in roles}, "gpu": gpu}
    if DISCOVERY_LOCK.exists() and BENCH.read(DISCOVERY_LOCK) != receipt:
        raise ValueError("A different discovery implementation or GPU was already sealed")
    write_json(DISCOVERY_LOCK, receipt)
    device = torch.device(f"cuda:{gpu}")
    net, tok = trial.open_role(plan, "student", device)
    teachers = {role: trial.open_role(plan, role, device)[0] for role in roles[1:]}
    result, witness_frames = {}, {}
    with steppable(net) as step:
        for case in plan["support"]:
            key = case["id"]
            successes = [role for role in roles[1:] if support[role][key]["strict"]]
            details = {"teacher_strict": successes, "batched_student_strict": support["student"][key]["strict"]}
            result[key] = details
            if len(witness_frames) >= plan["selection"]["max_witnesses"] or not successes or details["batched_student_strict"]:
                continue
            native, traces, _ = greedy_trace(step, tok, case, plan)
            details["native"] = native
            if native["strict"]:
                continue
            possible = proposals(case, successes, teachers, native, traces, plan)
            details["proposals"] = possible
            compared, release, frames = witness(step, tok, case, plan, native, possible)
            details["contrasts"] = compared
            if release is not None:
                details["release"] = release
                witness_frames[key] = frames
            print("probe", key, "teacher", successes, "proposals", len(possible), "tried", len(compared),
                  "strict_release", release is not None, flush=True)
    torch.save(witness_frames, DISCOVERY_FRAMES)
    write_json(DISCOVERY_RAW, {"discovery_sha256": sha(DISCOVERY_LOCK), "frames_sha256": sha(DISCOVERY_FRAMES),
                              "cases": result})
    print("discovery finished", len(witness_frames), flush=True)


def frame_for(key, kind, offset, frame, edited, config):
    hidden, observed, desired = frame
    logits = observed.float()
    native = int(logits.argmax())
    fixed, fixed_id = logits.scatter(0, edited, -torch.inf).max(0)
    rivals = logits.clone()
    rivals[desired] = -torch.inf
    gap = float(logits[desired]-rivals.max())
    floor = config["margin"] if kind == "fork" else max(0.0, min(gap, config["guard"]))
    return SOLVER.Frame(key, kind, offset, desired, hidden, logits[edited], int(fixed_id), float(fixed), native, floor)


def physical_write(plan, net, edited, weights, artifact):
    source = Path(plan["models"]["student"]["path"])
    core = trial.PANEL.prior.CORE
    physical = load_file(source / "model.safetensors")
    parents = [load_file(source / leaf) for leaf in core.AUX]
    original = physical[trial.HEAD][edited].clone()
    if not torch.equal(original, net.lm_head.weight.detach().cpu()[edited]):
        raise ValueError("Logical loaded output rows do not match the physical model coordinates")
    changed = (original != weights).any(dim=1)
    if not changed.any():
        raise ValueError("No physical weight edit rounded to BF16")
    ids = edited[changed]
    physical[trial.HEAD].index_copy_(0, ids, weights[changed])
    scope = {"changed_tensors": [trial.HEAD], "changed_readout_rows": ids.tolist(),
             "changed_coordinates": int((original != weights).sum()), "gradient_updates": 0,
             "discovery_receipt_sha256": sha(DISCOVERY_RAW), "physical_fit_sha256": BENCH.object_hash(artifact),
             "text_tokens": sum(len(q["input_ids"]) for q in plan["support"]), "generation_included": True}
    with patch.multiple(core, REPORT=REPORT, WORK=WORK, LOCK=trial.LOCK):
        core.record_package("candidate", physical, parents, BENCH.read(source/"config.json"),
                            BENCH.read(source/"mapping.json"), source, scope,
                            {"compressed_parameters": BENCH.PARAMETERS})


@torch.inference_mode()
def fit(plan, gpu):
    if trial.FIT.exists():
        prior = BENCH.read(trial.FIT)
        verify(trial.LOCK, prior["protocol_sha256"])
        return
    discovery = BENCH.read(DISCOVERY_RAW)
    verify(DISCOVERY_LOCK, discovery["discovery_sha256"])
    verify(DISCOVERY_FRAMES, discovery["frames_sha256"])
    trial_scope = BENCH.read(DISCOVERY_LOCK)
    verify(Path(__file__), trial_scope["implementation_sha256"])
    verify(trial.LOCK, trial_scope["protocol_sha256"])
    hits = {key: row["release"] for key, row in discovery["cases"].items() if "release" in row}
    receipt = {"protocol_sha256": sha(trial.LOCK), "discovery_sha256": sha(DISCOVERY_RAW), "gpu": gpu,
               "witnesses": hits, "outcome": "no strict cloned-cache release"}
    if not hits:
        write_json(trial.FIT, receipt)
        return
    edited = torch.tensor(sorted({p["token"] for p in hits.values()}))
    device = torch.device(f"cuda:{gpu}")
    config = plan["fit_config"]
    net, tok = trial.open_role(plan, "student", device)
    states = torch.load(DISCOVERY_FRAMES, weights_only=True)
    frames = []
    for key, records in states.items():
        for offset, frame in enumerate(records):
            kind = "fork" if offset == hits[key]["offset"] else "witness"
            frames.append(frame_for(key, kind, offset, frame, edited, config))
    preserved = []
    with steppable(net) as step:
        for case in plan["support"]:
            key = case["id"]
            if not discovery["cases"][key]["batched_student_strict"]:
                continue
            natural, _, records = greedy_trace(step, tok, case, plan, capture=True)
            if natural["strict"]:
                preserved.append(key)
                frames.extend(frame_for(key, "guard", i, x, edited, config) for i,x in enumerate(records))
    receipt["preserved_math_supports"] = preserved
    past_guards = []
    for case in plan["code_guards"]:
        guarded = SOLVER.capture(net, tok, {"cap": 768, "stops": plan["stops"]}, config, case, None, edited.to(device))
        if guarded:
            frames.extend(guarded)
            past_guards.append(case["id"])
    receipt["code_guards"] = past_guards
    if len(past_guards) != len(plan["code_guards"]):
        receipt["outcome"] = "at least one preexisting native code guard did not reproduce before any edit"
        write_json(trial.FIT, receipt)
        return
    try:
        weights, passes = SOLVER.fit_frames(frames, net.lm_head.weight[edited].detach(), edited.to(device), config)
    except ValueError as error:
        receipt["outcome"] = str(error)
        write_json(trial.FIT, receipt)
        return
    receipt["passes"] = passes
    receipt["outcome"] = "physical candidate"
    physical_write(plan, net, edited, weights, receipt)
    receipt["candidate_sha256"] = sha(trial.CANDIDATE)
    write_json(trial.FIT, receipt)


def measure(rows):
    return {"n": len(rows), "strict": sum(r["strict"] for r in rows), "correct": sum(r["correct"] for r in rows),
            "eos": sum(r["terminal"] is not None for r in rows),
            "mean_new_tokens": float(np.mean([len(r["tokens"])+(r["terminal"] is not None) for r in rows]))}


def summarize(plan):
    fit_receipt = BENCH.read(trial.FIT)
    verify(trial.LOCK, fit_receipt["protocol_sha256"])
    support = {role: measure(list(scores_by_id(plan, role).values())) for role in ("student", "math31", "think")}
    result = {"protocol_sha256": sha(trial.LOCK), "fit_sha256": sha(trial.FIT), "outcome": fit_receipt["outcome"],
              "support": support, "heldout": {}, "raw_sha256": {}}
    role_rows = {}
    for role in trial.ROLES:
        files = [trial.path_for("holdout", role, gpu) for gpu in (3,4)]
        if not all(p.exists() for p in files):
            continue
        records = []
        for gpu, path in zip((3,4), files, strict=True):
            scored = BENCH.read(path)
            verify(trial.LOCK, scored["protocol_sha256"])
            if scored["model_sha256"] != BENCH.object_hash(trial.spec_for(plan, role)) or scored["gpu"] != gpu:
                raise ValueError(f"Invalid scoring role or GPU in {path}")
            expected = [q["id"] for q in plan["holdout"][gpu-3::2]]
            if [r["id"] for r in scored["rows"]] != expected:
                raise ValueError(f"Frozen holdout order changed for {path}")
            records.extend(scored["rows"])
            result["raw_sha256"][str(path)] = sha(path)
        role_rows[role] = {r["id"]: r for r in records}
        result["heldout"][role] = {"all": measure(records)}
        for stratum in sorted({q["stratum"] for q in plan["holdout"]}):
            result["heldout"][role][stratum] = measure([role_rows[role][q["id"]] for q in plan["holdout"]
                                                     if q["stratum"] == stratum])
    if "student" in role_rows and "candidate" in role_rows:
        edits, strata = [], {}
        for q in plan["holdout"]:
            a, b = (role_rows[role][q["id"]] for role in ("student", "candidate"))
            delta = int(b["strict"])-int(a["strict"])
            strata.setdefault(q["stratum"], []).append(delta)
            if delta:
                edits.append({"id": q["id"], "delta": delta, "student": a["answer"], "candidate": b["answer"]})
        rng = np.random.default_rng(31047)
        samples = sum(rng.choice(x, (20_000,len(x))).sum(axis=1) for x in strata.values()) / len(plan["holdout"])
        result["paired"] = {"strict_changes": edits, "paired_ci95": np.quantile(samples, [0.025,0.975]).tolist(),
                            "wins": sum(x["delta"] > 0 for x in edits), "losses": sum(x["delta"] < 0 for x in edits)}
    write_json(RECEIPT, result)
    print(result, flush=True)
