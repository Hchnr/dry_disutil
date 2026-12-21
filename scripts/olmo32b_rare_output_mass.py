"""Measure a data-light, partition-preserving factorization of the rare output tail."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_vocab_context_metric as accepted
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F

base, work, shared, multi = accepted.base, accepted.work, accepted.shared, accepted.multi
PARENT = accepted.OUT / "static_refit"
REPORT = accepted.REPORT / "rare_output_mass"
OUT = accepted.OUT / "rare_output_mass"
TRAIN = work.REPORT / "observed_exposure_reallocation/protocol.json"
ROLES = "matching_logit_mean", "matching_probability_mass"
TAIL, RANK = 8192, 256
INDEX = "model.safetensors.index.json"
LAYOUT = "output_layout.safetensors"


class RareReadout(nn.Module):
    def __init__(self, weights, logical_rows):
        super().__init__()
        self.weight, self.basis, self.coefficients, self.bias = (
            nn.Parameter(weights["lm_head." + name], requires_grad=False)
            for name in ("weight", "basis", "coefficients", "bias")
        )
        self.register_buffer("logical_rows", logical_rows, persistent=False)

    def forward(self, hidden):
        kept = F.linear(hidden, self.weight)
        reduced = F.linear(F.linear(hidden, self.basis), self.coefficients).float()
        reduced = (reduced + self.bias.float()).to(kept.dtype)
        return torch.cat((kept, reduced), dim=-1).index_select(-1, self.logical_rows)


def freeze():
    manifest = base.read(PARENT / accepted.MANIFEST)
    cfg = base.read(PARENT / "config.json")
    exposure = base.read(TRAIN)["exposure"]
    books, wiki = exposure["pg19"], exposure["wikitext2"]
    if len(books) != 2 or len(wiki) != 6 or any(len(row["ids"]) != 2048 for row in books + wiki):
        raise ValueError("Expected the previous disjoint published training windows")
    if any("/train/" not in row["source"] for row in books):
        raise ValueError("PG-19 output calibration must use the published training split")
    files = (Path(__file__), Path(accepted.__file__), Path(multi.__file__), TRAIN,
             PARENT / accepted.MANIFEST, PARENT / INDEX, PARENT / "config.json",
             accepted.REPORT / "static_refit/holdout.json", accepted.GLOBAL / "protocol.json",
             accepted.GLOBAL / "teacher/fresh_c4.jsonl", shared.REPORT / "protocol.json")
    delta = TAIL * cfg["hidden_size"] - RANK * (TAIL + cfg["hidden_size"]) - TAIL
    plan = {"source_sha256": {str(p): shared.sha256(p) for p in files},
            "parameters": manifest["physical_parameters"] - delta, "rank": RANK, "rows": TAIL,
            "fit": {"pg19": books[:1], "wiki": wiki[:3]}, "check": {"pg19": books[1:], "wiki": wiki[3:]},
            "selection": "Select by equal-domain parent posterior for old input-tail IDs, exclude all fit target "
                         "IDs and tokenizer added symbols. Input factors and all body weights remain shared.",
            "factorization": "Centered two-domain covariance with an isotropic ridge at one quarter of its mean "
                             "diagonal. BF16 factors, frequency weights clipped to [1/4,4] before the shared basis.",
            "contrast": "Same physical rows, rank and factors. One arm matches mean logits; one matches mean "
                        "unnormalized probability after dividing by each position's original partition. "
                        "Fit biases independently before opening the diagnostic check.",
            "gate": "Paired 95% teacher-relative upper PPL <=+2% on the two original dev cohorts "
                    "and the previously sealed globally deduplicated C4 before any original holdout."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != plan:
        raise ValueError("The rare output experiment is already frozen")
    if not path.exists():
        shared.save(path, plan)
    return plan, manifest


def capture(model, domains):
    dev = model.get_input_embeddings().weight.device
    states, gold = {}, {}
    for domain, rows in domains.items():
        values, ids = [], []
        for row in rows:
            sequence = torch.tensor([row["ids"]], dtype=torch.long, device=dev)
            value = model.model(input_ids=sequence, use_cache=False).last_hidden_state[0, :-1]
            if value.dtype != torch.bfloat16 or value.device != dev:
                raise ValueError("The accepted native final states must remain BF16 on the head device")
            values.append(value)
            ids.append(sequence[0, 1:])
        states[domain], gold[domain] = torch.cat(values), torch.cat(ids)
        print(domain, "output calibration positions", len(states[domain]), flush=True)
    return states, gold


def posterior(states, weight):
    n = weight.size(0)
    scores, normalizers = {}, {}
    for domain, value in states.items():
        total = torch.zeros(n, device=weight.device)
        chunks = []
        for batch in value.split(256):
            logits = F.linear(batch, weight).float()
            z = logits.logsumexp(-1)
            total += (logits - z[:, None]).exp().sum(0)
            chunks.append(z)
        scores[domain] = total / len(value)
        normalizers[domain] = torch.cat(chunks)
    return scores, normalizers


def derive_factors(states, weight, probability):
    covariance = torch.zeros((weight.size(1), weight.size(1)), device=weight.device)
    for value in states.values():
        x = value.float() - value.float().mean(0)
        covariance.addmm_(x.T, x, alpha=1 / (len(value) * len(states)))
    covariance.diagonal().add_(0.25 * covariance.diagonal().mean().item())
    l = torch.linalg.cholesky(covariance)
    whitened = weight.float() @ l
    row_scale = (probability / probability.median().clamp_min(1e-30)).clamp(0.25, 4).sqrt()
    weighted = whitened * row_scale[:, None]
    _, directions = torch.linalg.eigh(weighted.T @ weighted)
    basis = torch.linalg.solve_triangular(l.T, directions[:, -RANK:].contiguous(), upper=True).T.bfloat16().contiguous()
    projected = basis.float() @ l
    factor = torch.linalg.cholesky(projected @ projected.T)
    coef = torch.cholesky_solve((whitened @ projected.T).T, factor).T.bfloat16().contiguous()
    return basis, coef


def raw_diagnostic(states, z, weight, basis, coefficient):
    moments = []
    for domain, values in states.items():
        original, projected = [], []
        for batch in values.split(256):
            original.append(F.linear(batch, weight).float())
            projected.append(F.linear(F.linear(batch, basis), coefficient).float())
        moments.append((torch.cat(original), torch.cat(projected), z[domain]))
    return moments


def correction(moments):
    count = len(moments)
    mean = sum((a - b).mean(0) for a, b, _ in moments) / count

    def log_mass(side):
        rows = [(pack[side] - pack[2][:, None]).logsumexp(0) - torch.log(pack[2].new_tensor(len(pack[2])))
                for pack in moments]
        return torch.stack(rows).logsumexp(0)

    return {ROLES[0]: mean.bfloat16(), ROLES[1]: (log_mass(0) - log_mass(1)).bfloat16()}


def mass_summary(moments, biases):
    results = []
    for a, b, z in moments:
        target = (a - z[:, None]).exp()
        result = {"positions": len(a), "parent_mass": float(target.sum(-1).mean())}
        for role, offset in biases.items():
            predicted = ((b + offset.float()).bfloat16().float() - z[:, None]).exp()
            result[role] = {"predicted_mass": float(predicted.sum(-1).mean()),
                            "mean_absolute_position_tail_mass_error": float((predicted.sum(-1) - target.sum(-1)).abs().mean()),
                            "mean_absolute_row_mass_error": float((predicted.mean(0) - target.mean(0)).abs().sum())}
        results.append(result)
    return results


def export(role, manifest, weights, layout, parameters):
    output = OUT / role
    output.mkdir(parents=True, exist_ok=True)
    body = base.read(PARENT / "overlay.json")
    index = base.read(PARENT / INDEX)
    head_shard = index["weight_map"]["lm_head.weight"]
    if {key for key, f in index["weight_map"].items() if f == head_shard} != {"lm_head.weight"}:
        raise ValueError("This physical OLMo head must occupy its own shard")
    changed = {head_shard, LAYOUT, INDEX, "overlay.json"}
    files = {name: digest for name, digest in manifest["files"].items() if name not in changed}
    for name in files:
        work.link(PARENT / name, output / name)
    expected = {k: t.cpu().contiguous() for k, t in weights.items()}
    save_file(expected, output / head_shard)
    with safe_open(output / head_shard, framework="pt") as stored:
        if set(stored.keys()) != set(expected) or any(not stored.get_tensor(k).equal(v) for k, v in expected.items()):
            raise ValueError("BF16 output factor file did not round trip")
    save_file({"output_logical_rows": layout.cpu().contiguous()}, output / LAYOUT)
    if not load_file(output / LAYOUT)["output_logical_rows"].equal(layout.cpu()):
        raise ValueError("Output layout changed on the physical file")
    index["weight_map"].update({k: head_shard for k in expected})
    index["metadata"]["total_size"] = 2 * parameters
    shared.save(output / INDEX, index)
    body["sha256"][head_shard] = shared.sha256(output / head_shard)
    shared.save(output / "overlay.json", body)
    files.update({name: shared.sha256(output / name) for name in changed})
    manifest = manifest | {"role": role, "physical_parameters": parameters, "files": files}
    shared.save(output / accepted.MANIFEST, manifest)
    released = (PARENT / head_shard).stat().st_size - (output / head_shard).stat().st_size - (output / LAYOUT).stat().st_size
    return {"manifest_sha256": shared.sha256(output / accepted.MANIFEST), "net_head_and_layout_bytes": released}


def load_readout(role, device):
    folder = OUT / role
    manifest = base.read(folder / accepted.MANIFEST)
    index = base.read(folder / INDEX)["weight_map"]
    names = (LAYOUT, index["lm_head.weight"])
    for name in names:
        if shared.sha256(folder / name) != manifest["files"][name]:
            raise ValueError("The on-disk output representation changed")
    layout = load_file(folder / LAYOUT, device=str(device))["output_logical_rows"]
    if layout.sort().values.tolist() != list(range(manifest["vocab_size"])):
        raise ValueError("Original output vocabulary IDs must be preserved")
    return RareReadout(load_file(folder / names[1], device=str(device)), layout.long()).eval()


def score(model, role, plan):
    tok = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    original = base.read(shared.REPORT / "protocol.json")
    case = {"mask": base.read(PARENT / accepted.MANIFEST)["tail_ids"],
            "fresh": base.read(accepted.GLOBAL / "protocol.json")["fresh"]}
    generation = work.generation_check(model, case)
    shared.save(REPORT / role / "generation.json", generation)
    parity = generation["native"] == generation["repeated_without_cache"] and generation["complete_id_count"] == len(tok.get_vocab())
    with patch.object(shared, "REPORT", REPORT), patch.object(work, "REPORT", REPORT):
        dev = shared.evaluate(model, tok, original, role, "development")
        work.fresh_results(model, case, role)
        fresh = shared.compare(accepted.GLOBAL / "teacher/fresh_c4.jsonl", REPORT / role / "fresh_c4.jsonl")
        eligible = parity and all(x["passes_2pct"] for x in dev.values()) and fresh["paired_ratio_95ci"][1] <= 1.02
        shared.save(REPORT / role / "admission.json", {"native_parity": parity, "development": dev,
                    "fresh": fresh, "admitted": eligible})
        if eligible:
            held = shared.evaluate(model, tok, original, role, "holdout")
            shared.save(REPORT / role / "holdout.json", held)


@torch.inference_mode()
def run(devices, build_only):
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    plan, manifest = freeze()
    with patch.object(multi, "ROLE", "static_refit"):
        model = multi.load_multi(PARENT, devices)
    with shared.olmo_layer_rope(model):
        if not (REPORT / "construction.json").exists():
            begin = monotonic()
            weight = model.get_output_embeddings().weight
            fit, gold = capture(model, plan["fit"])
            post, z = posterior(fit, weight)
            p = sum(post.values()) / len(post)
            potential = torch.tensor(manifest["tail_ids"], device=weight.device).sort().values
            excluded = torch.cat((*gold.values(), torch.tensor(
                [x["id"] for x in base.read(PARENT / "tokenizer.json")["added_tokens"]], device=weight.device)))
            potential = potential[~torch.isin(potential, excluded)]
            tail = potential[p[potential].argsort(stable=True)[:TAIL]].sort().values
            if len(tail) != TAIL:
                raise ValueError("Fit data leaves too few eligible rare output rows")
            dense = torch.ones(len(weight), dtype=torch.bool, device=weight.device)
            dense[tail] = False
            order = torch.cat((dense.nonzero().flatten(), tail)).argsort().int()
            head = weight[tail]
            basis, coefficient = derive_factors(fit, head, p[tail])
            moments = raw_diagnostic(fit, z, head, basis, coefficient)
            bias = correction(moments)
            if any(not value.isfinite().all() for value in bias.values()):
                raise ValueError("Output calibration produced nonfinite corrections")
            weights = {"lm_head.weight": weight[dense], "lm_head.basis": basis, "lm_head.coefficients": coefficient}
            receipts = {}
            for name in ROLES:
                tensors = weights | {"lm_head.bias": bias[name]}
                if sum(t.numel() for t in tensors.values()) + manifest["physical_parameters"] - weight.numel() != plan["parameters"]:
                    raise ValueError("Parameter count no longer matches frozen physical budget")
                receipts[name] = export(name, manifest, tensors, order, plan["parameters"])
            fit_result = mass_summary(moments, bias)
            del moments, fit
            check, target = capture(model, plan["check"])
            _, z = posterior(check, weight)
            diagnostics = mass_summary(raw_diagnostic(check, z, head, basis, coefficient), bias)
            for row, name in zip(diagnostics, check, strict=True):
                row["domain"] = name
                row["target_hits"] = int(torch.isin(target[name], tail).sum())
            shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                        "parameters": plan["parameters"], "output_tail": tail.tolist(), "roles": receipts,
                        "fit": dict(zip(post, fit_result, strict=True)), "check": diagnostics,
                        "seconds_after_loading": monotonic() - begin})
            print("Physically exported equal-count head factors", receipts, "diagnostics", diagnostics, flush=True)
        elif base.read(REPORT / "construction.json")["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("The current output factors belong to another frozen protocol")
        if not build_only:
            for role in ROLES:
                model.set_output_embeddings(load_readout(role, devices[0]))
                if sum(t.numel() for t in model.parameters()) != plan["parameters"]:
                    raise ValueError("The physical output module does not match the certified parameter count")
                score(model, role, plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices", nargs=2, type=int, default=(0, 2))
    cli.add_argument("--build-only", action="store_true")
    args = cli.parse_args()
    if len(set(args.devices)) != 2:
        cli.error("Two distinct device indices are required")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            lease = locks.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{gpu}") for gpu in args.devices], args.build_only)
