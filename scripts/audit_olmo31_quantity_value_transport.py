"""Separate attended-value and later residual transport on the same ledger facts."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_quantity_retrieval_cases as design
from scripts import olmo31_quantity_retrieval_probe as query
from scripts.ifeval_run import sha, verify, write_json

REPORT = design.REPORT / "value_followup"
WORK = design.WORK / "value_followup"
LOCK, OUT = REPORT / "protocol.json", REPORT / "causal_prefill.json"
LAYERS = (16, 20, 24, 28, 30)
STRENGTHS = (.25, .5, 1.)
TYPES = ("attended_value", "layer_residual")


def freeze():
    if LOCK.exists():
        p = design.previous.data.read(LOCK)
        for key,digest in p["pins"].items():
            verify(Path(key), digest)
        return p
    design.freeze()
    refs = (Path(__file__), Path(query.__file__), design.LOCK)
    result = {"pins": {str(path): sha(path) for path in refs}, "layers": LAYERS, "kinds": TYPES,
              "doses": STRENGTHS, "scope": "Use no held or new source prompts. At equal BF16-space displacement, "
              "compare transplanting the average anchor state from both teachers for the right quantity against "
              "the same two teachers' wrong-quantity anchor and against the student itself explicitly retrieving "
              "the right value. Probe attention O input just before projection and complete decoder-layer residual "
              "at matching layer, changing only the final prefill token. Keep native Q/K, the causal prefix, and "
              "all later modules. Scan every initial-role source prompt, with both source formulations. Follow up "
              "only when right-state first-token gains exceed wrong and native anchors."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, result)
    return result


def modules(net, n):
    block = net.model.layers[n]
    return block.self_attn.o_proj, block


@contextmanager
def observe(net):
    state, handles = {}, []

    def attention_in(n):
        def keep(_module, args):
            state[n, "attended_value"] = args[0][:, -1, :].detach().float().cpu()
        return keep

    def residual_out(n):
        def keep(_module, args, value):
            state[n, "layer_residual"] = value[:, -1, :].detach().float().cpu()
        return keep

    for index in LAYERS:
        attention, block = modules(net, index)
        handles.extend((attention.register_forward_pre_hook(attention_in(index)),
                        block.register_forward_hook(residual_out(index))))
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


def load(role, split):
    r = design.previous.data.read(REPORT / f"{role}_{split}.json")
    verify(LOCK, r["protocol_sha256"])
    path = WORK / f"{role}_{split}.pt"
    verify(path, r["states_sha256"])
    return r["rows"], torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def collect(net, plan, items):
    traces = {}
    rows = []
    with olmo_layer_rope(net), observe(net) as seen:
        for at in range(0, len(items), plan["batch"]):
            batch = items[at:at+plan["batch"]]
            logit, _ = query.native_first(net, batch, plan)
            rows.extend(query.probe_rows(batch, logit))
            for k, value in seen.items():
                traces.setdefault(k, []).append(value)
    return rows, {k: torch.cat(v) for k,v in traces.items()}


def record(role, gpu):
    lock = freeze()
    plan = design.freeze()
    todo = ("anchor", "source") if role == "fixed_masked" else ("anchor",)
    native = design.previous.BASE.models
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, _ = native.open_role(plan, role, device)
        for split in todo:
            outfile = REPORT / f"{role}_{split}.json"
            if outfile.exists():
                load(role, split)
                continue
            rows, states = collect(net, plan, design.load_cases(plan, split))
            path = WORK / f"{role}_{split}.pt"
            torch.save(states, path)
            write_json(outfile, {"protocol_sha256": sha(LOCK), "states_sha256": sha(path), "rows": rows})
            print(role, split, sum(r["first_correct"] for r in rows), len(rows), flush=True)


def unit(value):
    return value / value.norm(dim=1, keepdim=True).clamp_min(1e-8)


def direction(k, source, donor, cases):
    live, right, wrong, self_right = [], [], [], []
    index = {r["id"]: i for i,r in enumerate(source[0])}
    by_anchor = {m: {r["id"]: i for i,r in enumerate(v[0])} for m,v in donor.items()}
    for q in cases:
        idx = index[q["id"]]
        peer = q["pair"]
        own = source[1][k][idx]
        live.append(own)
        for collection,name,indices in [(right, "base", ("code31", "math31")),
                                        (wrong, "net", ("code31", "math31")),
                                        (self_right, "base", ("fixed_masked",))]:
            key = f"{peer}/{name}"
            for model in indices:
                if not donor[model][0][by_anchor[model][key]]["first_correct"]:
                    raise ValueError(f"The canonical anchor {key} had no native {model} support")
            collection.append(torch.stack([donor[m][1][k][by_anchor[m][key]] for m in indices]).mean(dim=0))
    own = torch.stack(live)
    actual = torch.stack(right) - own
    mistaken = torch.stack(wrong) - own
    self_diff = torch.stack(self_right) - own
    norm = torch.stack([u.norm(dim=1) for u in (actual,mistaken,self_diff)]).min(dim=0).values[:, None]
    return {k: unit(v) * norm for k,v in zip(("teacher_right", "teacher_wrong", "receiver_right"),
                                             (actual,mistaken,self_diff), strict=True)}


@contextmanager
def intervene(net, layer, kind, move):
    attention, block = modules(net, layer)

    def revise(value):
        if value.ndim != 3 or value.size(0) != len(move):
            raise ValueError("Unexpected native BF16 generation batch")
        if value.size(1) == 1:
            return value
        result = value.clone()
        result[:, -1] = (value[:, -1].float() + move).bfloat16()
        return result

    if kind == "attended_value":
        def do_attn(_module, args):
            return (revise(args[0]),)
        handle = attention.register_forward_pre_hook(do_attn)
    elif kind == "layer_residual":
        def do_residual(_module, _args, value):
            return revise(value)
        handle = block.register_forward_hook(do_residual)
    else:
        raise ValueError(f"Unknown intervention {kind}")
    try:
        yield
    finally:
        handle.remove()


def virtual(net, plan, items, layer, kind, physical):
    rows = []
    with olmo_layer_rope(net):
        for start in range(0, len(items), plan["batch"]):
            group = items[start:start+plan["batch"]]
            with intervene(net, layer, kind, physical[start:start+len(group)].to(net.device)):
                scores, _ = query.native_first(net, group, plan)
            rows.extend(query.probe_rows(group, scores))
    return rows


def paired(base, intervention):
    before = {q["id"] for q in base if q["first_correct"]}
    after = {q["id"] for q in intervention if q["first_correct"]}
    common = sorted(after - before)
    loss = sorted(before - after)
    return {"base_wins": len(after), "gains": common, "losses": loss,
            "mean_margin": sum(q["target_minus_foil"] for q in intervention) / len(intervention)}


@torch.inference_mode()
def run(gpu):
    freeze()
    if OUT.exists():
        r = design.previous.data.read(OUT)
        verify(LOCK, r["protocol_sha256"])
        return r
    plan = design.freeze()
    source = load("fixed_masked", "source")
    donors = {m: load(m, "anchor") for m in design.MODELS}
    items = [r for r in design.load_cases(plan, "source") if r["role"] in design.BASE_ROLE]
    native = design.previous.BASE.models
    results = []
    seen = {}
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, _ = native.open_role(plan, "fixed_masked", device)
        cold, _ = collect(net, plan, items)
        for layer in LAYERS:
            for kind in TYPES:
                contrast = direction((layer,kind), source, donors, items)
                for dose in STRENGTHS:
                    arms = {k: paired(cold, virtual(net, plan, items, layer, kind, dose*v)) for k,v in contrast.items()}
                    results.append({"layer": layer, "kind": kind, "dose": dose, "arms": arms})
                    print(layer, kind, dose, {k: (x["base_wins"],len(x["gains"]),len(x["losses"]))
                                            for k,x in arms.items()}, flush=True)
                seen[f"{layer}/{kind}"] = {k: float(v.norm(dim=1).median()) for k,v in contrast.items()}
    result = {"protocol_sha256": sha(LOCK), "baseline": cold, "paths": results, "median_residual_dose": seen}
    write_json(OUT, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "record", "run"))
    parser.add_argument("--gpu", type=int, choices=(3,4))
    parser.add_argument("--role", choices=design.MODELS)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "record":
        if args.role is None or args.gpu is None:
            parser.error("record requires model role and GPU")
        record(args.role, args.gpu)
    else:
        if args.gpu is None:
            parser.error("run requires GPU")
        run(args.gpu)
