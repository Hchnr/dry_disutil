"""Check how sequential folding changes teacher agreement after the entire network."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from scripts import olmo3_fold_fused_compression_residual as fold
from scripts.ifeval_run import sha, verify, write_json

study, panel = fold.held, fold.panel
REPORT = fold.REPORT / "sequential_source"
WORK = fold.WORK / "sequential_source"
LOCK = REPORT / "protocol.json"
RECEIPT = REPORT / "candidate.json"
ROLE = "sequential"


def freeze():
    if LOCK.exists():
        x = panel.read(LOCK)
        for f, d in x["pins"].items():
            verify(Path(f), d)
        return x
    old = fold.freeze()
    c = panel.read(fold.CANDIDATE)
    source = fold.REPORT / "source_response.json"
    verify(source, c["same_state_check_sha256"])
    comparison_receipt = fold.fresh.SOURCE / "heldout_comparison" / "protocol.json"
    for f in (comparison_receipt, study.CASES):
        if not f.is_file():
            raise FileNotFoundError(f)
    refs = (Path(__file__), fold.LOCK, fold.CANDIDATE, source, comparison_receipt, study.CASES)
    result = {"pins": {str(p): sha(p) for p in refs}, "histories": old["histories"],
              "targets": panel.read(source)["selected_matrices"], "parallel": c["body"],
              "past_independent_casefile": str(study.CASES),
              "method": "Reuse only modules that passed the original source-only check. Evaluate padded histories "
              "as one batch, fitting each correction while the native graph visits the module and passing the "
              "real rounded update to downstream layers. Require both local check RMS errors to decrease. "
              "Commit only if full-vocabulary teacher KL falls in both source check histories relative to "
              "the unchanged compact parent, with lower equal-domain KL than the parallel physical fold. "
              "Only if this source-only admission passes, score on the separate 48/28 frozen inventory."}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    write_json(LOCK, result)
    return result


def make_batch(histories, model):
    width = max(len(q["input_ids"]) for q in histories)
    offsets = [width - len(q["input_ids"]) for q in histories]
    padding = model.config.pad_token_id
    if padding is None:
        raise ValueError("An explicit padding ID is required")
    ids = torch.tensor([[padding] * pad + q["input_ids"] for q, pad in zip(histories, offsets, strict=True)],
                       device=model.device)
    mask = torch.tensor([[0] * pad + [1] * len(q["input_ids"]) for q, pad in zip(histories, offsets, strict=True)],
                        device=model.device)
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    return {"input_ids": ids, "attention_mask": mask, "position_ids": positions, "use_cache": False}, offsets


def monitored_outputs(model, hidden, histories, offsets):
    outputs = {}
    for i, (q, start) in enumerate(zip(histories, offsets, strict=True)):
        if q["part"] != "check":
            continue
        indices = [j for j in q["positions"] if j + 1 < len(q["input_ids"])]
        x = hidden[i, [start + j for j in indices]]
        y = torch.tensor([q["input_ids"][j + 1] for j in indices], device="cpu")
        outputs[q["domain"]] = model.lm_head(x).cpu(), y
    return outputs


def read_model(model, histories):
    inputs, offsets = make_batch(histories, model)
    with olmo_layer_rope(model):
        out = model.model(**inputs).last_hidden_state
    return monitored_outputs(model, out, histories, offsets)


def attenuation(student, teacher, histories, selected, settings):
    inputs, offsets = make_batch(histories, student)
    sample_positions = [[off + j for j in q["positions"]] for off, q in zip(offsets, histories, strict=True)]
    batch_indexes = torch.tensor([i for i, columns in enumerate(sample_positions) for _ in columns],
                                 device=student.device)
    token_indexes = torch.tensor([j for columns in sample_positions for j in columns], device=student.device)
    sizes = [len(c) for c in sample_positions]
    supports, applied, records = {}, {}, {}

    def current(name):
        def pre(_, args):
            supports[name] = args[0]
        return pre

    def maybe_write(name, layer, branch, parent, target):
        features = supports.pop(name)
        original, norm = fold.parameters(student, layer, branch)
        samples = zip(features[batch_indexes, token_indexes].split(sizes),
                      parent[batch_indexes, token_indexes].split(sizes), target.split(sizes), strict=True)
        examples = {q["id"]: record for q, record in zip(histories, samples, strict=True)}
        # The first source fit performs a fresh solve before each subsequent layer sees its input.
        weight, evidence = fold.solve_one(original, norm, examples, histories, student.device,
                                          settings["rank"], settings["relative_ridge"], settings["relative_weight_cap"])
        records[name] = evidence
        if evidence["ranking"] <= 0 or evidence["relative_weight_change"] <= 0:
            return None
        applied[name] = weight
        original.copy_(weight)
        return F.linear(features, original)

    def attention_update(name, layer, dense):
        def revise(_, args, kwargs, out):
            exact, _ = dense(*args, **kwargs)
            corrected = maybe_write(name, layer, "o", out[0], exact[batch_indexes, token_indexes])
            return out if corrected is None else (corrected, out[1])
        return revise

    def ffn_update(name, layer, missing):
        def revise(_, args, out):
            hidden = args[0][batch_indexes, token_indexes]
            gate, up, down = missing
            dropped = F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down)
            target = out[batch_indexes, token_indexes].float() + dropped.float()
            result = maybe_write(name, layer, "ffn", out, target)
            return out if result is None else result
        return revise

    with olmo_layer_rope(student), ExitStack() as hooks:
        for name in selected:
            index = int(name.split(".")[2])
            reference = teacher.model.layers[index]
            block = student.model.layers[index]
            if ".self_attn." in name:
                h = block.self_attn.o_proj.register_forward_pre_hook(current(name))
                update = block.self_attn.register_forward_hook(attention_update(name, index, reference.self_attn),
                                                               with_kwargs=True)
            else:
                h = block.mlp.down_proj.register_forward_pre_hook(current(name))
                missing = fold.split_mlp_channels(student, teacher, index)
                update = block.mlp.register_forward_hook(ffn_update(name, index, missing))
            hooks.callback(h.remove)
            hooks.callback(update.remove)
        final = student.model(**inputs).last_hidden_state
    if set(records) != set(selected) or supports:
        raise ValueError("Sequential fit did not visit every registered module exactly once")
    return monitored_outputs(student, final, histories, offsets), applied, records


def metrics(snapshots):
    result = {}
    teacher = snapshots["teacher"]
    for role, states in snapshots.items():
        result[role] = {}
        for domain, (raw, target) in states.items():
            guide, labels = teacher[domain]
            if not torch.equal(target, labels):
                raise ValueError("Source labels differ between the three frozen trajectories")
            hypothesis = F.log_softmax(raw.float(), dim=-1)
            true = F.log_softmax(guide.float(), dim=-1)
            kl = ((true - hypothesis) * true.exp()).sum(-1)
            nll = F.nll_loss(hypothesis, labels)
            result[role][domain] = {"teacher_kl": float(kl.mean()), "actual_next_nll": float(nll),
                                    "n": len(labels), "matching_teacher_top": int((raw.argmax(-1) == guide.argmax(-1)).sum()),
                                    "actual_next_top": int((raw.argmax(-1) == labels).sum())}
    return result


@torch.inference_mode()
def build(gpu):
    plan = freeze()
    settings = fold.freeze()
    d = torch.device(f"cuda:{gpu}")
    dense = settings["source"][fold.DENSE]
    compact = settings["source"][fold.COMPACT]
    for model, keys in ((dense, dense["shards"]), (compact, compact["files"]), (plan["parallel"], plan["parallel"]["files"])):
        for name, digest in keys.items():
            verify(Path(model["path"]) / name, digest)
    histories = plan["histories"]
    teacher, _ = study.original_loader.native.load_model(dense, d)
    original = load_paired_parent_vocab(compact["path"], d)
    a = read_model(teacher, histories)
    print("dense source read", flush=True)
    b = read_model(original, histories)
    print("compact source read", flush=True)
    corrected, changes, evidence = attenuation(original, teacher, histories, plan["targets"], settings)
    print("sequential source read", len(changes), "/", len(plan["targets"]), flush=True)
    del teacher, original
    torch.cuda.empty_cache()
    naive = load_paired_parent_vocab(plan["parallel"]["path"], d)
    c = read_model(naive, histories)
    del naive
    observed = metrics({"teacher": a, "compact": b, "parallel": c, "sequential": corrected})
    old = observed["compact"]
    parallel = observed["parallel"]
    new = observed["sequential"]
    pass_ = bool(changes) and all(new[k]["teacher_kl"] < old[k]["teacher_kl"] for k in old) and (
        sum(q["teacher_kl"] for q in new.values()) < sum(q["teacher_kl"] for q in parallel.values())
    )
    summary = REPORT / "source_last_logits.json"
    write_json(summary, {"protocol_sha256": sha(LOCK), "source_patch_applied_in_current_forward": sorted(changes),
                         "layers": evidence, "full_vocab_check_metrics": observed, "held_admitted": pass_})
    print("source held gate", pass_, observed, flush=True)
    if pass_:
        with patch.multiple(fold, WORK=WORK, CANDIDATE_ROLE=ROLE):
            saved = fold.export(compact, changes)
        write_json(RECEIPT, {"protocol_sha256": sha(LOCK), "source_check_sha256": sha(summary), "model": saved})


def evaluate(role, gpu):
    plan = freeze()
    if role == "candidate":
        saved = panel.read(RECEIPT)
        verify(LOCK, saved["protocol_sha256"])
        verify(REPORT / "source_last_logits.json", saved["source_check_sha256"])
        model = saved["model"]
    else:
        model = fold.freeze()["source"][fold.COMPACT]
        model = model | {"shards": {f: h for f, h in model["files"].items() if f.endswith(".safetensors")}}
    config = panel.read(fold.fresh.SOURCE / "heldout_comparison" / "protocol.json")
    cases = Path(plan["past_independent_casefile"])
    name = f"{role}_card{gpu}"
    with (
        patch.multiple(study, REPORT=REPORT, WORK=WORK, CASES=cases, LOCK=LOCK, GPUS={name: gpu}),
        patch.object(study.original_loader.native, "load_model",
                     lambda brief, d: (load_paired_parent_vocab(Path(brief["path"]), d), None)),
    ):
        study.evaluate(config | {"models": {name: model}, "parameters": {name: model["parameters"]}}, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "evaluate"))
    parser.add_argument("--role", choices=("candidate", "original"), default="candidate")
    parser.add_argument("--gpu", type=int, choices=(4, 7), default=7)
    args = parser.parse_args()
    freeze()
    if args.action != "freeze":
        with (panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(args.gpu)
            torch.set_float32_matmul_precision("highest")
            if args.action == "build":
                build(args.gpu)
            else:
                evaluate(args.role, args.gpu)
