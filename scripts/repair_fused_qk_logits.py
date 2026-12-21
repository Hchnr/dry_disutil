"""Fit the same 576 energy scalars against attention scores after Q/K masking."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import lsq_linear
from tokenizers import Tokenizer
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from scripts import repair_fused_qk_energy as energy
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "math_delta_path_qk_logit_calibration"
REPORT = REPORTS / NAME
WORK = Path("results/ifeval_fusion") / NAME
TARGET = energy.previous.prior.ARTIFACTS / "directional-direct-qk-logits"
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
DEPLOY = REPORT / "deployment.json"
ROLES = ("dense", "original", "calibrated", "logit")


def freeze():
    setup = energy.freeze()
    records = energy.cohort.freeze()["cohorts"]["reserve"]
    paths = (Path(__file__), energy.LOCK, energy.FIT, energy.DEPLOY, energy.REPORT / "development_scores.json",
             Path(energy.engine.__file__), Path("src/drydistill/olmo_rope.py"),
             Path("src/drydistill/query_compact.py"))
    protocol = {
        "source_sha256": {str(p): sha(p) for p in paths}, "reserve": records, "settings": setup["settings"],
        "fit": "Same ten preselected success prefixes as the earlier energy-only fit. "
               "Fixed retention and rank; minimize linearized centered masked-score error under dense softmax "
               "weights, using one coupled 18-coefficient solve per layer. Ridge 0.03, coefficients in [0.5, 1.5].",
        "scope": "Unseen reserve of the previously frozen code-readout study. "
                 "The earlier new development results motivated the objective and are excluded from this confirmation.",
    }
    return energy.previous.seal(LOCK, protocol)


def rotate(q, k, attention, positional):
    size = (1, q.shape[1], attention.config.num_attention_heads, attention.head_dim)
    q, k = apply_rotary_pos_emb(q.view(size).transpose(1, 2), k.view(size).transpose(1, 2), *positional)
    return (q[0].float() @ k[0].float().mT) * attention.scaling


def center(values, distribution):
    return values - (values * distribution).sum(dim=-1, keepdim=True)


def coupled_stats(target, observed, q_deriv, k_deriv, probabilities, samples):
    error = center(target - observed, probabilities)[:, samples]
    score = observed[:, samples]
    p = probabilities[:, samples]
    q = score[..., None] * q_deriv[None, samples, None, :]
    k = score[..., None] * k_deriv[None, None, :, :]
    jac = torch.cat((q, k), dim=-1)
    jac = jac - (jac * p[..., None]).sum(dim=2, keepdim=True)
    weight = p.sqrt()
    jac = (jac * weight[..., None]).flatten(0, 2)
    response = (error * weight).flatten()
    return (jac.T @ jac / len(samples), jac.T @ response / len(samples))


def solve(gram, moment):
    diag = gram.diagonal()
    regularizer = (0.03 * diag + 1e-6 * diag.mean()).clamp_min(1e-12)
    factor = torch.linalg.cholesky(gram.double() + torch.diag(regularizer.double()))
    rhs = torch.linalg.solve_triangular(factor, moment[:, None].double(), upper=False).flatten()
    result = lsq_linear(factor.T.numpy(), rhs.numpy(), bounds=(-0.5, 0.5), tol=1e-10)
    if not result.success:
        raise ValueError(result.message)
    return 1 + torch.from_numpy(result.x).float()


def score_trace(teacher, students, records, *, fit):
    calls = []
    current = {}
    values = {i: {} for i in range(len(teacher.model.layers))}
    for i, layer in enumerate(teacher.model.layers):
        stash = {}
        attn = layer.self_attn

        def keep(role, state):
            def capture(_module, _args, output):
                state[role] = output

            return capture

        def audit(native, _args, kw, _out, *, i=i, stash=stash):
            hidden = kw["hidden_states"]
            positions = torch.arange(hidden.shape[1], device=hidden.device)
            distance = positions[:, None] - positions
            causal = distance >= 0
            if native.sliding_window is not None:
                causal &= distance < native.sliding_window
            rotation = kw["position_embeddings"]
            target = rotate(stash.pop("q"), stash.pop("k"), native, rotation)
            distribution = target.masked_fill(~causal, -torch.inf).softmax(-1)
            probe = current["positions"]
            state = {}
            for role, student in students.items():
                block = student.model.layers[i].self_attn
                q, k = [layer(hidden) for layer in (block.q_proj, block.k_proj)]
                observed = rotate(block.q_norm(q), block.k_norm(k), native, rotation)
                if fit:
                    deriv = []
                    for raw, projection, norm in ((q, block.q_proj, block.q_norm), (k, block.k_proj, block.k_norm)):
                        denominator = raw[0].float().square().sum(1, keepdim=True)
                        denominator += norm.variance_epsilon * raw.shape[-1]
                        deriv.append(-0.5 * energy.features(hidden[0], projection.weight[-9:]) / denominator)
                    gram, moment = coupled_stats(target, observed, *deriv, distribution, probe)
                    state[role] = (gram.cpu().double(), moment.cpu().double())
                else:
                    error = center((target - observed), distribution)[:, probe]
                    value = (error.square() * distribution[:, probe]).sum(-1).mean()
                    state[role] = float(value)
            values[i][current["id"]] = state

        calls.extend((attn.q_norm.register_forward_hook(keep("q", stash)),
                      attn.k_norm.register_forward_hook(keep("k", stash)),
                      attn.register_forward_hook(audit, with_kwargs=True)))
    try:
        with olmo_layer_rope(teacher):
            for record in records:
                current.update(record)
                teacher.model(torch.tensor([record["tokens"]], device=teacher.device), use_cache=False)
    finally:
        for handle in calls:
            handle.remove()
    return values


@torch.inference_mode()
def fit(device):
    plan = freeze()
    source = energy.freeze()
    energy.validate_base()
    torch.cuda.set_device(device)
    torch.manual_seed(plan["settings"]["seed"])
    torch.set_float32_matmul_precision("highest")
    teacher = energy.cohort.checkpoint("anchor", energy.cohort.freeze())
    compressed = load_checkpoint(energy.SOURCE, device)
    moments = score_trace(teacher, {"original": compressed}, source["fit"], fit=True)
    coefficient, modified = {}, {}
    for i, paths in moments.items():
        grams, grads = zip(*(items["original"] for items in paths.values()), strict=True)
        alpha = solve(torch.stack(grams).mean(0), torch.stack(grads).mean(0))
        coefficient[i] = alpha.tolist()
        block = compressed.model.layers[i].self_attn
        for j, (kind, projection) in enumerate((("q", block.q_proj), ("k", block.k_proj))):
            key = f"model.layers.{i}.self_attn.{kind}_proj.weight"
            old = projection.weight[-9:].clone()
            after = (old.float() * alpha[9 * j:9 * (j + 1)].sqrt().to(device)[:, None]).bfloat16()
            modified[key] = after.cpu()
    before = score_trace(teacher, {"original": compressed}, source["mechanism_only"], fit=False)
    verify(energy.TARGET / "model.safetensors", read_json(energy.DEPLOY)["weight_sha256"])
    with safe_open(energy.TARGET / "model.safetensors", framework="pt", device="cpu") as file:
        for key in modified:
            parent, _ = key.rsplit(".", 1)
            compressed.get_submodule(parent).weight[-9:].copy_(file.get_slice(key)[-9:])
    denominator_before = score_trace(teacher, {"calibrated": compressed}, source["mechanism_only"], fit=False)
    for key, rows in modified.items():
        parent, _ = key.rsplit(".", 1)
        compressed.get_submodule(parent).weight[-9:].copy_(rows)
    after = score_trace(teacher, {"logit": compressed}, source["mechanism_only"], fit=False)
    write_json(FIT, {"protocol_sha256": sha(LOCK), "energy_receipt_sha256": sha(energy.DEPLOY),
                     "fitting_tokens": sum(len(x["tokens"]) for x in source["fit"]), "backward_calls": 0,
                     "forward_calls": 40, "coefficients": coefficient,
                     "independent_before": before, "independent_energy_scaling": denominator_before,
                     "independent_after": after})
    state = {}
    with safe_open(energy.SOURCE / "model.safetensors", framework="pt", device="cpu") as file:
        keys = file.keys()
        for key in keys:
            original = file.get_tensor(key)
            if key in modified:
                original = original.clone()
                original[-9:] = modified[key]
            state[key] = original
    if sum(p.numel() for p in state.values()) != energy.previous.COUNT:
        raise ValueError("Budget changed during the fold")
    TARGET.mkdir(parents=True, exist_ok=True)
    final = TARGET / "model.safetensors"
    tmp = TARGET / "model.pending"
    save_file(state, tmp, metadata={"format": "pt"})
    tmp.replace(final)
    with safe_open(final, framework="pt", device="cpu") as checked:
        if any(not torch.equal(v.view(torch.int16), checked.get_tensor(k).view(torch.int16))
               for k, v in state.items()):
            raise ValueError("Frozen BF16 fold differs on reload")
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja"):
        copyfile(energy.SOURCE / name, TARGET / name)
    write_json(DEPLOY, {"protocol_sha256": sha(LOCK), "model_sha256": sha(final), "fit_sha256": sha(FIT),
                        "path": str(TARGET), "parameters": energy.previous.COUNT})
    print("logit fit saved", sha(DEPLOY), flush=True)


def receipt(role):
    return DEPLOY if role == "logit" else energy.receipt(role)


@torch.inference_mode()
def run(role, device):
    plan = freeze()
    out = WORK / f"{role}.json"
    if out.exists():
        data = read_json(out)
        verify(LOCK, data["protocol_sha256"])
        verify(receipt(role), data["checkpoint_sha256"])
        return
    torch.cuda.set_device(device)
    torch.manual_seed(plan["settings"]["seed"])
    if role == "dense":
        model = energy.cohort.checkpoint("anchor", energy.cohort.freeze())
    else:
        folder = {"original": energy.SOURCE, "calibrated": energy.TARGET, "logit": TARGET}[role]
        if role == "original":
            energy.validate_base()
        else:
            identity = read_json(receipt(role))
            verify(folder / "model.safetensors", identity["model_sha256" if role == "logit" else "weight_sha256"])
        model = load_checkpoint(folder, device)
        if sum(p.numel() for p in model.parameters()) != energy.previous.COUNT:
            raise ValueError("Unexpected physical parameter count")
    tok = Tokenizer.from_file(plan["settings"]["tokenizer"])
    rows, preflight = energy.engine.generate(model, plan["reserve"], tok, plan["settings"])
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(out, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
                     "preflight": preflight, "rows": rows})
    print("reserve", role, len(rows), sha(out), flush=True)


def report():
    plan = freeze()
    math = sorted(x["row"]["id"] for x in plan["reserve"] if x["row"]["task"] == "gsm_diag")
    code = sorted(x["row"]["id"] for x in plan["reserve"] if x["row"]["task"] == "mbpp_diag")
    raws = [read_json(WORK / f"{r}.json") for r in ROLES]
    for r, data in zip(ROLES, raws, strict=True):
        verify(LOCK, data["protocol_sha256"])
        verify(receipt(r), data["checkpoint_sha256"])
    table = [{x["id"]: x for x in u["rows"]} for u in raws]
    if any(set(u) != set(math + code) or len(u) != len(data["rows"]) for u, data in zip(table, raws, strict=True)):
        raise ValueError("Reserve records differ")
    word = np.array([[r[i]["correct"] for i in math] for r in table], dtype=float)
    complete = np.array([[r[i]["correct"] and r[i]["finish"] != "length" for i in math] for r in table], dtype=float)
    execution = np.array([[r[i]["correct"] for i in code] for r in table], dtype=float)
    comparisons = {}
    for label, metric in (("raw", word), ("completed", complete)):
        p, d = bootstrap({"math": metric, "code": execution}, 10_000, 20261219)
        comparisons[label] = {
            r: {m: paired(v[3] - v[j], d[m][3] - d[m][j]) for m, v in p.items()}
            for j, r in enumerate(ROLES[:-1])
        }
    out = {"protocol_sha256": sha(LOCK), "math_items": len(math), "code_items": len(code),
           "counts": {label: dict(zip(ROLES, map(int, v.sum(1)), strict=True))
                      for label, v in (("raw", word), ("completed", complete), ("code", execution))},
           "comparisons": comparisons, "code_ids": {r: [q for q in code if table[j][q]["correct"]]
                                                     for j, r in enumerate(ROLES)}}
    write_json(REPORT / "reserve_scores.json", out)
    print(out["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", "report", *ROLES))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "fit":
        fit(args.device)
    elif args.action == "report":
        report()
    else:
        run(args.action, args.device)
