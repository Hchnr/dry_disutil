"""Try teacher-supported single-token arithmetic releases on fixed support prompts."""

import fcntl
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file
import torch
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_reciprocal_numeric_holdout as bench
from scripts import fit_olmo3_reciprocal_teacher_readout as guarded
from scripts import olmo3_execution_panel_fit as solver
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts.ifeval_run import sha, verify, write_json


OUT = bench.REPORT / "math_release_fit.json"
RAW = bench.WORK / "math_release_oracles.json"
DRAFT = bench.REPORT / "math_intervention_protocol.json"
HEAD = "lm_head.weight"
GPU = 4
RANK_LIMIT = 8
MARGIN_LIMIT = 3.5
PROPOSALS_PER_CASE = 3


def freeze():
    if DRAFT.exists():
        protocol = bench.read(DRAFT)
        for f, digest in protocol["pins"].items():
            verify(Path(f), digest)
        return protocol
    bench.freeze()
    code_plan = panel.freeze()
    previous = bench.read(bench.ROOT / "fit_protocol.json")
    guards = guarded.old_guards() + [q for q in code_plan["cases"]["adapt"] if q["id"] in previous["selected_donors"]]
    if len(guards) != 6 or len({q["id"] for q in guards}) != 6:
        raise ValueError("Unexpected historical code guard inventory")
    files = (Path(__file__), bench.LOCK, panel.LOCK, Path(solver.__file__), Path(panel.oracle.__file__),
             bench.ROOT / "fit_protocol.json", panel.prior.LOCK, panel.prior.REPORT / "native_oracles.json")
    config = {"pins": {str(f): sha(f) for f in files}, "guards": guards, "code_cap": 768,
              "contrast": "Exact student failed prefix, Math3.1 top action vs distinct native student runner-up "
                          "at the same position. Both candidates are released after a single prescribed token. "
                          "Take one predeclared proposal from each equally spaced trajectory third, with absolute "
                          "student gap <=3.5 and student rank <=8. Use only native-exact successful donor releases; "
                          "first successful proposal per support. No holdout outcomes used.",
              "rank_limit": RANK_LIMIT, "margin_limit": MARGIN_LIMIT, "proposals_per_case": PROPOSALS_PER_CASE,
              "margin": 0.25, "guard": 0.125, "max_rounds": 16, "row_relative_limit": 0.08,
              "compressed_parameters": bench.PARAMETERS}
    write_json(DRAFT, config)
    return config


class Observe(LogitsProcessor):
    def __init__(self, patcher=None):
        self.patcher = patcher
        self.top = []
        self.scores = []

    def __call__(self, input_ids, scores):
        values, tokens = scores[0].float().topk(RANK_LIMIT)
        self.top.append(tokens.cpu().tolist())
        self.scores.append(values.cpu().tolist())
        return scores if self.patcher is None else self.patcher(input_ids, scores)


def math_generate(net, tok, q, observe=None):
    ids = torch.tensor([q["input_ids"]], device=net.device)
    settings = GenerationConfig(max_new_tokens=bench.CAP, do_sample=False, pad_token_id=net.config.pad_token_id,
                                eos_token_id=bench.STOPS, use_cache=True)
    options = {} if observe is None else {"logits_processor": LogitsProcessorList([observe])}
    with olmo_layer_rope(net):
        all_ids = net.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=settings,
                               **options)[0].tolist()
    if all_ids[:ids.shape[-1]] != q["input_ids"]:
        raise ValueError("Native math decoder changed the input")
    return bench.score(tok, q, all_ids[ids.shape[-1]:])


def proposals(teacher, q, failed, observe, aliases):
    tokens = failed["tokens"]
    if len(tokens) < PROPOSALS_PER_CASE:
        return []
    ids = torch.tensor([q["input_ids"] + tokens], device=teacher.device)
    positions = torch.arange(len(tokens), device=teacher.device) + len(q["input_ids"]) - 1
    with olmo_layer_rope(teacher):
        teacher_ids = teacher(input_ids=ids, logits_to_keep=positions, use_cache=False).logits[0].argmax(-1).tolist()
    if len(teacher_ids) != len(tokens) or len(observe.top) < len(tokens):
        raise ValueError("Teacher and student state counts differ")
    candidates = {}
    for i, teacher_id in enumerate(teacher_ids):
        tops, values = observe.top[i], observe.scores[i]
        if teacher_id == tokens[i] or teacher_id in aliases or teacher_id in bench.STOPS or teacher_id not in tops:
            continue
        rank = tops.index(teacher_id)
        gap = values[tops.index(tokens[i])] - values[rank] if tokens[i] in tops else float("inf")
        if gap > MARGIN_LIMIT:
            continue
        branch = {"offset": i, "teacher": teacher_id, "student_runner_up": next(t for t in tops if t != tokens[i]),
                  "gap": gap, "rank": rank+1, "student": tokens[i]}
        third = i*PROPOSALS_PER_CASE // len(tokens)
        key = (gap, -i)
        if third not in candidates or key < candidates[third][0]:
            candidates[third] = (key, branch)
    return [candidates[third][1] for third in sorted(candidates, reverse=True)]


def intervention(net, tok, q, native, proposal, token):
    i = proposal["offset"]
    branch = panel.oracle.BranchPatch(q["input_ids"], native["tokens"], native["tokens"][:i]+[token], i, 1)
    try:
        release = math_generate(net, tok, q, Observe(branch))
    except ValueError as error:
        if "Original action is not reproduced" not in str(error):
            raise
        return {"supported": False, "error": str(error)}
    return {"supported": bool(branch.steps), "action": branch.steps, "result": release}


def discover(plan, net, tok, teacher, t_tok, device):
    if RAW.exists():
        old = bench.read(RAW)
        verify(DRAFT, old["fit_protocol_sha256"])
        return old
    cases = plan["support"]
    native, dense = {}, {}
    for role, model, tokenizer, records in (("joint", net, tok, native), ("native_math", teacher,t_tok,dense)):
        with olmo_layer_rope(model):
            for i in range(0,len(cases),bench.BATCH):
                rows = bench.run_batch(model, tokenizer, cases[i:i+bench.BATCH], device)
                records.update((r["id"], r) for r in rows)
        print("support", role, sum(r["strict"] for r in records.values()), "of", len(records), flush=True)
    sampled, controls, releases = {}, {}, {}
    aliases = set(panel.freeze()["alias_ids"]["math31"])
    eligible = [q for q in cases if not native[q["id"]]["strict"] and dense[q["id"]]["strict"]]
    for q in eligible:
        key = q["id"]
        trace = Observe()
        baseline = math_generate(net, tok, q, trace)
        sampled[key] = baseline
        if baseline["strict"]:
            print("paired native B1 already solved", key, flush=True)
            continue
        for p in proposals(teacher, q, baseline, trace, aliases):
            candidate = intervention(net, tok, q, baseline, p, p["teacher"])
            if p["student_runner_up"] == p["teacher"]:
                runner = candidate
            else:
                runner = intervention(net, tok, q, baseline, p, p["student_runner_up"])
            controls.setdefault(key, []).append({"proposal": p, "teacher": candidate, "runner_up": runner})
            if candidate.get("supported") and candidate["result"]["strict"]:
                releases[key] = {"proposal": p, "natural": baseline, "released": candidate["result"],
                                 "action": candidate["action"], "runner_up_strict": bool(runner.get("result", {}).get("strict"))}
                break
        print("teacher proposal result", key, "released", key in releases, flush=True)
    result = {"fit_protocol_sha256": sha(DRAFT), "batched_joint": native, "teacher": dense,
              "native_reruns": sampled, "contrasts": controls, "releases": releases}
    write_json(RAW, result)
    return result


def capture_math(net, tok, q, witness, edited, config):
    frames = []
    p = None if witness is None else witness["proposal"]
    branch = None if p is None else panel.oracle.BranchPatch(q["input_ids"], witness["natural"]["tokens"],
        witness["natural"]["tokens"][:p["offset"]]+[p["teacher"]],p["offset"],1)

    def hook(_module,args,result):
        hidden = args[0].reshape(-1,net.config.hidden_size)[-1].detach()
        logits = result.reshape(-1,result.shape[-1])[-1].detach().float()
        step = len(frames)
        native = int(logits.argmax())
        wanted = p["teacher"] if p is not None and step == p["offset"] else native
        best, best_id = logits.scatter(0, edited, -torch.inf).max(0)
        rival_logits = logits.clone()
        rival_logits[wanted] = -torch.inf
        gap = float(logits[wanted]-rival_logits.max())
        kind = "fork" if p is not None and step == p["offset"] else "witness" if p is not None else "guard"
        floor = config["margin"] if kind == "fork" else max(0.0,min(gap,config["guard"]))
        frames.append(solver.Frame(q["id"],kind,step,wanted,hidden.cpu(),logits[edited].cpu(),
                                   int(best_id),float(best),native,floor))

    handle = net.lm_head.register_forward_hook(hook)
    try:
        actual = math_generate(net, tok, q, Observe(branch))
    finally:
        handle.remove()
    if witness is not None and (actual != witness["released"] or branch.steps != witness["action"]):
        raise ValueError(f"Teacher release did not replay on the same-card native path for {q['id']}")
    return frames if actual["strict"] else []


def realize(plan, config, net, tok, raw, device):
    hits = raw["releases"]
    if not hits:
        write_json(OUT, {"protocol_sha256": sha(DRAFT), "raw_sha256": sha(RAW), "outcome": "no strict native release"})
        return
    if bench.MATH.is_file():
        raise FileExistsError(bench.MATH)
    edited = torch.tensor(sorted({x["proposal"]["teacher"] for x in hits.values()}), device=device)
    frames = []
    for q in plan["support"]:
        if q["id"] in hits or raw["batched_joint"][q["id"]]["strict"]:
            captured = capture_math(net,tok,q,hits.get(q["id"]),edited,config)
            frames.extend(captured)
    for q in config["guards"]:
        captured = solver.capture(net,tok,{"cap":config["code_cap"],"stops":bench.STOPS},config,q,None,edited)
        if not captured:
            write_json(OUT, {"protocol_sha256": sha(DRAFT), "raw_sha256": sha(RAW), "outcome": f"base code guard failed: {q['id']}"})
            return
        frames.extend(captured)
    anchor = net.lm_head.weight.detach().index_select(0,edited)
    try:
        rows, passes = solver.fit_frames(frames,anchor,edited,config)
    except ValueError as e:
        write_json(OUT,{"protocol_sha256":sha(DRAFT),"raw_sha256":sha(RAW),"outcome":str(e)})
        return
    source = Path(plan["models"]["joint"]["path"])
    core = panel.prior.CORE
    physical = load_file(source / "model.safetensors")
    parents = [load_file(source / leaf) for leaf in core.AUX]
    current = physical[HEAD]
    ids = edited.cpu()
    old = current[ids].clone()
    if not torch.equal(old,anchor.cpu()):
        raise ValueError("Replayed output rows differ from the physical starting tensor")
    current.index_copy_(0,ids,rows)
    del net
    with patch.multiple(core,REPORT=bench.REPORT,WORK=bench.WORK,LOCK=DRAFT):
        core.record_package("math_release",physical,parents,bench.read(source/"config.json"),
                            bench.read(source/"mapping.json"),source,
                            {"fit_sha256":sha(RAW),"changed_readout_rows":ids.tolist(),"changed_tensors":[HEAD],
                             "changed_coordinates":int((old!=rows).sum()),"gradient_updates":0,
                             "text_tokens":sum(len(q["input_ids"]) for q in plan["support"]),
                             "generation_included":True},config)
    write_json(OUT,{"protocol_sha256":sha(DRAFT),"raw_sha256":sha(RAW),"outcome":"physical",
                    "passes":passes,"release_ids":list(hits),"output_receipt_sha256":sha(bench.MATH)})


@torch.inference_mode()
def main():
    plan, config = bench.freeze(), freeze()
    if OUT.exists():
        existing = bench.read(OUT)
        verify(DRAFT, existing["protocol_sha256"])
        print(existing, flush=True)
        return
    with (bench.WORK.parents[3] / f"cuda{GPU}.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device = torch.device(f"cuda:{GPU}")
        torch.cuda.set_device(GPU)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        net,tok = bench.open_model(plan,"joint",device)
        teacher,t_tok = bench.open_model(plan,"native_math",device)
        raw = discover(plan,net,tok,teacher,t_tok,device)
        del teacher
        realize(plan,config,net,tok,raw,device)


if __name__ == "__main__":
    main()
