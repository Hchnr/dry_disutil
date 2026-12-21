"""Compare reconstructed and original projections at the same native BF16 inputs."""

import argparse
import fcntl
import math
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts import audit_olmo31_joint_gain_response as previous
from scripts import olmo31_rope_rank_reconstruction as experiment
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

OUT = experiment.REPORT / "native_response.json"
READ = experiment.READ
ROLE = experiment.NAME


def layer_inputs(model, index, x, rope, checkpoints, heads):
    native = model.model.layers[index].self_attn
    tables = rope[1] if native.attention_type == "sliding_attention" and rope[1] is not None else rope[0]
    stem = f"model.layers.{index}.self_attn."
    numbers = {}
    rms = {}
    for name, source in checkpoints.items():
        projection = tuple(torch.nn.functional.linear(x, source.tensor(stem + f"{r}_proj.weight").to(x.device))
                           for r in ("q", "k"))
        gains = tuple(source.tensor(stem + f"{r}_norm.weight").to(x.device) for r in ("q", "k"))
        numbers[name] = previous.attention_scores(*projection, gains, native.q_norm.variance_epsilon, tables, heads)
        if name in ("half", ROLE):
            rms[name] = tuple(v.double().square().mean(dim=-1).sqrt() for v in projection)
    return numbers, rms


def layer_stats(values, rms):
    device = values["half"].device
    causal = torch.ones((previous.WIDTH, previous.WIDTH), dtype=torch.bool, device=device).tril()
    code, math_score = values["code"], values["math31"]
    target = .5 * (code + math_score)
    target_log = torch.logaddexp(
        code.masked_fill(~causal, -torch.inf).log_softmax(-1),
        math_score.masked_fill(~causal, -torch.inf).log_softmax(-1),
    ) - math.log(2.)
    prob = target_log.exp()
    scores = {}
    for name in ("half", ROLE):
        difference = (values[name] - target)[..., causal]
        log = values[name].masked_fill(~causal, -torch.inf).log_softmax(-1)
        kl = prob * (target_log - log).masked_fill(~causal, 0.)
        scores[name] = {"score_sse": float(difference.square().sum()), "score_terms": difference.numel(),
                        "kl_sum": float(kl.sum()), "kl_rows": log.numel() // previous.WIDTH}
    scores["rms_relative"] = {
        role: float(((b - a).abs() / a.clamp_min(1e-30)).max())
        for role, a, b in zip(("q", "k"), rms["half"], rms[ROLE], strict=True)
    }
    return scores


def stored_geometry(base, candidate, changed, device):
    groups = dict.fromkeys(("q_proj", "k_proj", "q_norm", "k_norm"))
    for name in groups:
        groups[name] = {"elements": 0, "changed_elements": 0, "parent_squared_norm": 0.,
                        "displacement_squared_norm": 0.}
    for key in changed:
        a, b = (weights.tensor(key).to(device) for weights in (base, candidate))
        group = groups[key.split(".")[-2]]
        group["elements"] += a.numel()
        group["changed_elements"] += int(a.view(torch.int16).ne(b.view(torch.int16)).sum())
        original = a.double()
        group["parent_squared_norm"] += float(original.square().sum())
        group["displacement_squared_norm"] += float((b.double() - original).square().sum())
    for group in groups.values():
        group["relative_frobenius_shift"] = math.sqrt(
            group["displacement_squared_norm"] / group["parent_squared_norm"]
        )
    return groups


@torch.inference_mode()
def run(gpu):
    plan = experiment.freeze()
    physical = READ(experiment.CALC)
    verify(experiment.LOCK, physical["protocol_sha256"])
    if not physical["exported"]:
        raise ValueError("Only a qualifying physical reconstruction can enter this audit")
    _, fixed = previous.freeze()
    pins = {str(p): sha(p) for p in (Path(__file__), Path(previous.__file__), experiment.LOCK,
                                     experiment.CALC, previous.LOCK)}
    if OUT.exists():
        for name, digest in READ(OUT)["pins"].items():
            verify(Path(name), digest)
        return
    sources = plan["models"] | physical["models"]
    with (experiment.WORK.parent / f"cuda{gpu}.lease").open("a") as lease, ExitStack() as stack:
        fcntl.flock(lease, fcntl.LOCK_EX)
        torch.cuda.set_device(gpu)
        device = torch.device(f"cuda:{gpu}")
        checkpoints = {k: Checkpoint(stack, sources[k]) for k in ("half", ROLE, "code", "math31")}
        packed_geometry = stored_geometry(
            checkpoints["half"], checkpoints[ROLE], sources[ROLE]["changed_keys"], device
        )
        model = experiment.evaluation.panel.BASE.common.load_model(Path(sources["half"]["path"]), device)
        result = {}
        for domain, rows in fixed["documents"].items():
            x, rope = previous.capture(model, rows, device)
            stats = [layer_stats(*layer_inputs(model, i, x[i], rope, checkpoints, plan["heads"]))
                     for i in range(plan["layers"])]
            summary = {}
            for name in ("half", ROLE):
                summaries = [item[name] for item in stats]
                summary[name] = {
                    "score_mse": sum(row["score_sse"] for row in summaries) / sum(row["score_terms"] for row in summaries),
                    "attention_kl": sum(row["kl_sum"] for row in summaries) / sum(row["kl_rows"] for row in summaries),
                    "worst_relative_rms_drift": (
                        {r: max(s["rms_relative"][r] for s in stats) for r in ("q", "k")} if name == ROLE else None
                    ),
                }
            result[domain] = {"summary": summary, "layers": stats}
            print(domain, summary, flush=True)
    write_json(OUT, {"pins": pins, "domains": result, "stored_geometry": packed_geometry})

if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--gpu", type=int, default=0)
    run(command.parse_args().gpu)
