"""Fuse independently initialized models via aligned, synthetic FFN residuals."""

from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from drydistill import independent
from scripts import eval_pythia_context_readout as scorer
from scripts import probe_pythia_output_transfer as statistics
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = Path("reports/weight_statistics/pythia_vocabulary_alignment/residual_transport")
WORK = Path("/tmp/dry_disutil_20261218/pythia_residual_transport")
LOCK = REPORT / "protocol.json"
CORPORA = {"wiki": Path("data/eval/wiki_validation.jsonl"),
           "web": Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl")}
SEED = 202612191318
ROLES = ("transport", "shuffled_dose")


def freeze():
    if LOCK.exists():
        p = read_json(LOCK)
        for path, digest in p["sources"].items():
            verify(Path(path), digest)
        return p
    teachers = independent.PAIRS["weight"]
    tokenizer = Path("data/models") / teachers[0] / "tokenizer.json"
    native = Tokenizer.from_file(str(tokenizer))
    held_out = {}
    for domain, corpus in CORPORA.items():
        entries = []
        for row in map(json.loads, corpus.read_text().splitlines()):
            ids = native.encode(row["text"], add_special_tokens=False).ids[:256]
            if len(ids) == 256:
                entries.append({"id": row["id"], "ids": ids})
        entries.sort(key=lambda row: sha256(f"{SEED}/{domain}/{row['id']}".encode()).digest())
        held_out[domain] = entries[:24]
        if len(held_out[domain]) != 24 or len({tuple(q["ids"]) for q in held_out[domain]}) != 24:
            raise ValueError(f"Insufficient distinct hold-out windows for {domain}")
    tree = Path("data/models")
    sources = (Path(__file__), Path(independent.__file__), Path(scorer.__file__), Path(statistics.__file__),
               *CORPORA.values(), *(tree / t / item for t in teachers for item in
                                   ("source.json", "config.json", "tokenizer.json", "checkpoint-manifest.json")))
    p = {"sources": {str(f): sha(f) for f in sources}, "teachers": teachers, "tests": held_out,
         "seed": SEED, "vocab": native.get_vocab_size(), "synth_sequences": 128, "sequence_length": 32,
         "fit_sequences": 96, "layers_zero_based": [4, 7, 10], "ridge": 0.18, "blend": 0.125,
         "temperature": 0.9, "physical_parameters": scorer.PARAMETERS,
         "fit": "Begin at EOS and sample from the geometric mean of both frozen teachers' native next-token "
                "probability distributions, restricting invalid IDs. On 96 shared generated sequences, solve the "
                "orthogonal map from donor to anchor post-layer residuals. Center and transport donor FFN output, "
                "normalize scale, then fit the fixed 1/8 residual correction into anchor down projections with "
                "ridge regression. Preserve the mean residual with the existing bias. For the matched-dose "
                "control, permute donor sequences without permuting token position; keep the same mapping, same "
                "layers, same norm and same originally deployed architecture. The final 32 synthetic contexts "
                "are used only to report residual agreement.",
         "gate": "Natural text used only for evaluation. A jointly positive transfer requires paired 95% intervals "
                 "entirely below zero versus both teachers and the matched-dose shuffle, separately in each domain."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def generate(p, models):
    gen = torch.Generator().manual_seed(p["seed"])
    eos = models[0].config.eos_token_id
    if eos != models[1].config.eos_token_id or not isinstance(eos, int):
        raise ValueError("The teacher EOS convention differs")
    cur = torch.full((p["synth_sequences"], 1), eos, dtype=torch.long)
    shards, states = [cur], [None, None]
    for _ in range(p["sequence_length"] - 1):
        logits = []
        for i, model in enumerate(models):
            step = model(input_ids=cur, use_cache=True, past_key_values=states[i])
            states[i] = step.past_key_values
            logits.append(step.logits[:, -1, :p["vocab"]].float())
        consensus = (logits[0] + logits[1]) / (2 * p["temperature"])
        consensus[:, eos] = float("-inf")
        cur = torch.multinomial(consensus.softmax(1), 1, generator=gen)
        shards.append(cur)
    return torch.cat(shards, dim=1)


@torch.inference_mode()
def collect(model, ids, layers):
    values = {i: [] for i in layers}
    anchors = {i: [] for i in layers}
    hooks = []
    for index in layers:
        layer = model.gpt_neox.layers[index]
        def pre_down(_, args, key=index):
            values[key].append(args[0][:, 1:].clone())
        def after_layer(_, _args, output, key=index):
            state = output if isinstance(output, torch.Tensor) else output[0]
            anchors[key].append(state[:, 1:].clone())
        hooks.append(layer.mlp.dense_4h_to_h.register_forward_pre_hook(pre_down))
        hooks.append(layer.register_forward_hook(after_layer))
    try:
        for part in ids.split(16):
            model.gpt_neox(input_ids=part, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {i: (torch.cat(values[i]), torch.cat(anchors[i])) for i in layers}


def l2(target):
    return float(target.square().sum(dtype=torch.float64))


def centered(rows, num):
    x = rows.flatten(0, 1).double()
    return x - x[:num].mean(0)


def rms(x):
    return float(x.square().mean().sqrt())


@torch.inference_mode()
def build(p, models, ids):
    a, b = models
    layers = p["layers_zero_based"]
    num = p["fit_sequences"] * (p["sequence_length"] - 1)
    src, dst = (collect(model, ids, layers) for model in models)
    permutation = torch.randperm(p["fit_sequences"], generator=torch.Generator().manual_seed(p["seed"] + 1))
    schemes, audit = {r: {} for r in ROLES}, {}
    for i in layers:
        x_a, post_a = src[i]
        x_b, post_b = dst[i]
        wa, wb = (model.gpt_neox.layers[i].mlp.dense_4h_to_h for model in (a, b))
        y_a, y_b = (centered(w(x), num) for w, x in ((wa, x_a), (wb, x_b)))
        post_a, post_b = (centered(values, num) for values in (post_a, post_b))
        u, singular, vt = torch.linalg.svd(post_b[:num].T @ post_a[:num], full_matrices=False)
        transport = u @ vt
        scale = rms(y_a[:num]) / rms(y_b[:num])
        target = y_b @ transport * scale
        rows = x_a.flatten(0, 1).double()
        mean = rows[:num].mean(0)
        reg = rows[:num] - mean
        cov = reg.T @ reg
        cov.diagonal().add_(p["ridge"] * cov.diagonal().mean().item())
        lhs = torch.linalg.cholesky(cov)
        unpaired = target[:num].reshape(p["fit_sequences"], -1, target.shape[-1])[permutation].flatten(0, 1)
        audit[i] = {"fit_residual_state_correlation": float(torch.nn.functional.cosine_similarity(
            post_a[:num], post_b[:num] @ transport).mean()),
            "synthetic_holdout_residual_state_correlation": float(torch.nn.functional.cosine_similarity(
                post_a[num:], post_b[num:] @ transport).mean()),
            "synthetic_holdout_ffn_response_correlation": float(torch.nn.functional.cosine_similarity(
                y_a[num:], target[num:]).mean()),
            "cross_covariance_smallest_singular": float(singular[-1]), "donor_ffn_scale": scale}
        target_delta = p["blend"] * (target - y_a)
        wanted_dose = None
        for role, synthesis in zip(ROLES, (target[:num], unpaired), strict=True):
            update = torch.cholesky_solve(reg.T @ (p["blend"] * (synthesis - y_a[:num])), lhs).T
            bias = -update @ mean
            raw_dose = l2(update) + l2(bias)
            factor = 1.0 if wanted_dose is None else (wanted_dose / raw_dose) ** .5
            w_new, b_new = (wa.weight.double() + update * factor).float(), (wa.bias.double() + bias * factor).float()
            dw, db = w_new.double() - wa.weight.double(), b_new.double() - wa.bias.double()
            dose = l2(dw) + l2(db)
            if wanted_dose is None:
                wanted_dose = dose
            elif abs(wanted_dose / dose - 1) > 2e-6:
                raise ValueError("Synthetic alignment control could not match physical displacement")
            hold = rows[num:] @ dw.T + db
            schemes[role][i] = (w_new, b_new)
            audit[i][role] = {"physical_displacement_squared": dose, "matching_multiplier": factor,
                              "heldout_approximation_rmse": rms(hold - target_delta[num:]),
                              "heldout_delta_correlation": float(torch.nn.functional.cosine_similarity(
                                  hold, target_delta[num:]).mean())}
        audit[i]["unmodified_heldout_response_rmse"] = rms(target_delta[num:])
    return schemes, audit


@torch.inference_mode()
def run():
    p = freeze()
    path = REPORT / "scores.json"
    if path.exists():
        a = read_json(path)
        verify(LOCK, a["protocol_sha256"])
        verify(REPORT / "per_document.json", a["raw_sha256"])
        return
    start = monotonic()
    models = []
    for name in p["teachers"]:
        root = Path("data/models") / name
        verify(root / "pytorch_model.bin", independent.FINAL_SHA256[name])
        models.append(independent.load_model(root))
    ids = generate(p, models)
    write_json(REPORT / "synthetic_ids.json", {"protocol_sha256": sha(LOCK), "ids": ids.tolist()})
    variants, audit = build(p, models, ids)
    a, b = models
    raw = {"anchor": scorer.score(p, a), "donor": scorer.score(p, b), "ensemble": scorer.score(p, a, b)}
    physical = {}
    for role, changes in variants.items():
        for i, (weight, bias) in changes.items():
            layer = a.gpt_neox.layers[i].mlp.dense_4h_to_h
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
        directory = WORK / role
        a.save_pretrained(directory, safe_serialization=True)
        checkpoint = directory / "model.safetensors"
        physical[role] = sha(checkpoint)
        net = independent.load_model(directory)
        assert sum(w.numel() for w in net.parameters()) == p["physical_parameters"]
        for i, tensors in changes.items():
            layer = net.gpt_neox.layers[i].mlp.dense_4h_to_h
            assert torch.equal(layer.weight, tensors[0]) and torch.equal(layer.bias, tensors[1])
        raw[role] = scorer.score(p, net)
        print(role, physical[role], flush=True)
    evidence = REPORT / "per_document.json"
    write_json(evidence, raw)
    metrics = {d: {ref: statistics.paired(raw["transport"][d], raw[ref][d])
                    for ref in ("anchor", "donor", "ensemble", "shuffled_dose")} for d in p["tests"]}
    good = all(rows[r]["paired_95_percent"][1] < 0 for rows in metrics.values()
               for r in ("anchor", "donor", "shuffled_dose"))
    write_json(path, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(evidence), "physical_sha256": physical,
                      "synthetic_corpus_sha256": sha(REPORT / "synthetic_ids.json"),
                      "layer_geometry": audit, "comparisons": metrics,
                      "construct_text_tokens": 0, "synth_input_positions_per_teacher": ids.numel(),
                      "qualified": good, "seconds": monotonic() - start})
    print(metrics, flush=True)


if __name__ == "__main__":
    run()
