"""Trade three global embedding directions for a second exact ancestor per tail token."""

import argparse
import fcntl
import gc
import gzip
import hashlib
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_vocab_branch_metric as work
import torch
from open_olmo32b_vocab_branch import MANIFEST, load_bundle
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

base, shared = work.base, work.shared
REPORT = work.REPORT / "joint_anchors"
OUT = work.OUT / "joint_anchors"
BODY = work.OUT / "shared_metric"
ROLE = "joint_anchors"
DROP, TOP, CHUNK, DOCUMENTS = 3, 16, 256, 96


class JointInput(work.FoldedInput):
    def __init__(self, exact, basis, coefficients, layout, parents, gain, second):
        super().__init__(exact, basis, coefficients, layout, parents, gain)
        self.register_buffer("second", second, persistent=False)

    def forward(self, input_ids):
        rows = self.logical_rows[input_ids.flatten()]
        boundary = len(self.weight)
        output = F.embedding(rows.clamp_max(boundary - 1), self.weight)
        positions = (rows >= boundary).nonzero().flatten()
        selected = rows[positions] - boundary
        coef = self.coefficients[selected]
        residual = F.linear(coef[:, :-1], self.basis.T).float()
        first = self.gain[selected, None].float() * F.embedding(self.parents[selected], self.weight).float()
        second = coef[:, -1:].float() * F.embedding(self.second[selected], self.weight).float()
        output.index_copy_(0, positions, (residual + first + second).to(output.dtype))
        return output.view(*input_ids.shape, self.weight.shape[-1])


def new_c4(tok, old):
    from eval_olmo_vocab_tail_sides import RAW, host, old_c4_hosts_and_texts

    hosts, texts, pins = old_c4_hosts_and_texts()
    paths = sorted(shared.REPORT.parent.glob("*/plan.json")) + [work.REPORT / "protocol.json"]
    for p in paths:
        inventory = old if p == work.REPORT / "protocol.json" else base.read(p)
        before = len(hosts), len(texts)
        for entry in inventory.values():
            for row in entry.get("records", []) if isinstance(entry, dict) else []:
                if isinstance(row, dict) and row.get("host"):
                    hosts.add(row["host"])
                    if mark := row.get("text_sha256") or row.get("source_text_sha256"):
                        texts.add(mark)
        if (len(hosts), len(texts)) != before:
            pins[str(p)] = shared.sha256(p)
    excluded = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"32b-joint-anchor-confirm/{i}".encode()).digest())
    records = []
    for i in order:
        row = rows[i]
        site, mark = host(row), hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not site or site in hosts or mark in texts:
            continue
        ids = tok.encode(row["text"], add_special_tokens=False).ids[:1536]
        if len(ids) >= 1024:
            records.append({"id": f"joint-anchor-c4-{i:06d}", "host": site, "text_sha256": mark, "ids": ids})
            hosts.add(site)
            texts.add(mark)
        if len(records) == DOCUMENTS:
            return {"records": records, "excluded_hosts": excluded}, pins | {str(RAW): shared.sha256(RAW)}
    raise ValueError("Missing independent C4 hosts")


def locked():
    name = REPORT / "protocol.json"
    if name.is_file():
        plan = base.read(name)
        for path, mark in plan["source_sha256"].items():
            if shared.sha256(Path(path)) != mark:
                raise ValueError(f"Changed frozen input {path}")
        return plan
    prior = work.REPORT / "protocol.json"
    old = base.read(prior)
    tokenfile = BODY / "tokenizer.json"
    fresh, pins = new_c4(Tokenizer.from_file(str(tokenfile)), old)
    n, d = len(old["mask"]), old["hidden_size"]
    released = DROP * (n + d) - n
    refs = (Path(__file__), Path(work.__file__), prior, work.REPORT / "construction.json",
            shared.REPORT / "protocol.json", BODY / MANIFEST, tokenfile)
    plan = {"source_sha256": pins | {str(ref): shared.sha256(ref) for ref in refs}, "fresh": fresh,
            "mask": old["mask"], "vocab_size": old["vocab_size"], "rank": old["rank"] - DROP,
            "parameters": old["parameters"] - released, "removed_from_previous": released,
            "net_bytes_saved_weights_and_indices": 2 * released - 4 * n,
            "old_fit_tokens": old["mask_inherited_calibration_tokens"], "new_fit_tokens": 0,
            "rules": "Keep the 381 strongest existing basis rays and old first ancestor identity. Rank exact "
                     "second-row candidates in the orthogonal complement of the retained basis and the first "
                     "ancestor. Rerank 16 by jointly solving two [0,1]-bounded gains in the row's shared metric. "
                     "Recompute only BF16 low-rank coefficients and both scalar gains. No model forward.",
            "gates": "The two original 32B development suites plus a fresh heldout C4 must have teacher-paired PPL "
                     "upper bounds <= +2% before the three original independent long and short holdouts are run."}
    shared.save(name, plan)
    return plan


def bounded_gains(u, v, a, b, c):
    """Return BF16-rounded [0,1] gains minimizing the two-vector quadratic over candidates."""
    u, v, a, b, c = torch.broadcast_tensors(u, v, a, b, c)
    det = a * b - c.square()
    interior = torch.stack(((u * b - v * c) / det.clamp_min(1e-20),
                            (v * a - u * c) / det.clamp_min(1e-20)), dim=-1)
    interior_ok = interior.ge(0).all(-1) & interior.le(1).all(-1) & det.gt(0)
    z, o = torch.zeros_like(interior_ok, dtype=u.dtype), torch.ones_like(interior_ok, dtype=u.dtype)
    corners = torch.stack((interior.clamp(0, 1), torch.stack((z, (v / b).clamp(0, 1)), -1),
                           torch.stack((o, ((v - c) / b).clamp(0, 1)), -1),
                           torch.stack(((u / a).clamp(0, 1), z), -1),
                           torch.stack((((u - c) / a).clamp(0, 1), o), -1)), dim=-2).to(torch.bfloat16).float()
    x, y = corners.unbind(-1)
    savings = 2 * (x * u[..., None] + y * v[..., None] - x * y * c[..., None]) - (
        x.square() * a[..., None] + y.square() * b[..., None])
    savings[..., 0].masked_fill_(~interior_ok, -torch.inf)
    choice = savings.argmax(dim=-1, keepdim=True)
    return corners.gather(-2, choice[..., None].expand(*choice.shape, 2)).squeeze(-2), savings.gather(-1, choice).squeeze(-1)


def ancestors(target, dictionary, existing):
    lengths = dictionary.square().sum(-1).clamp_min(1e-20)
    unit = (dictionary / lengths.sqrt()[:, None]).to(torch.bfloat16)
    indices, gains = [], []
    for t, ids in zip(target.split(CHUNK), existing.split(CHUNK), strict=True):
        p = dictionary[ids]
        n = lengths[ids, None]
        dot = (p * t).sum(-1, keepdim=True)
        perpendicular = t - (dot / n) * p
        numerator = perpendicular.to(torch.bfloat16) @ unit.T
        alignment = (p / n.sqrt()).to(torch.bfloat16) @ unit.T
        score = numerator.float() / (1 - alignment.float().square()).clamp_min(1e-3).sqrt()
        score.scatter_(1, ids[:, None], -torch.inf)
        candidates = score.topk(TOP, dim=1).indices
        vectors = dictionary[candidates]
        second = (vectors * t[:, None]).sum(-1)
        cross = (vectors * p[:, None]).sum(-1)
        pairs, savings = bounded_gains(dot, second, n, lengths[candidates], cross)
        selected = savings.argmax(-1, keepdim=True)
        indices.append(candidates.gather(1, selected).flatten())
        gains.append(pairs.gather(1, selected[..., None].expand(-1, 1, 2)).squeeze(1).to(torch.bfloat16))
    return torch.cat(indices), torch.cat(gains)


def export(plan, old_manifest, changed):
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, digest in old_manifest["files"].items():
        if name == "model.safetensors.index.json":
            index = base.read(BODY / name)
            index["metadata"]["total_size"] = 2 * plan["parameters"]
            shared.save(OUT / name, index)
            files[name] = shared.sha256(OUT / name)
        elif name in changed:
            payload = {key: tensor.cpu().contiguous() for key, tensor in changed[name].items()}
            save_file(payload, OUT / name)
            with safe_open(OUT / name, framework="pt", device="cpu") as checked:
                if set(checked.keys()) != set(payload) or any(not checked.get_tensor(k).equal(v) for k, v in payload.items()):
                    raise ValueError(f"Physical factor did not survive disk round trip {name}")
            files[name] = shared.sha256(OUT / name)
        else:
            work.link(BODY / name, OUT / name)
            files[name] = digest
    before = sum((BODY / name).stat().st_size for name in files if name.endswith(".safetensors"))
    after = sum((OUT / name).stat().st_size for name in files if name.endswith(".safetensors"))
    if before - after < plan["net_bytes_saved_weights_and_indices"] - 512:
        raise ValueError("The joint anchors must cost no additional physical weight and index bytes")
    shared.save(OUT / MANIFEST, old_manifest | {"files": files, "role": ROLE, "physical_parameters": plan["parameters"]})
    return {"tensor_file_bytes_old": before, "tensor_file_bytes_new": after,
            "net_tensor_file_bytes_saved": before - after, "manifest_sha256": shared.sha256(OUT / MANIFEST)}


@torch.inference_mode()
def build(plan, device):
    timer = monotonic()
    manifest = base.read(BODY / MANIFEST)
    names = "embedding_common.safetensors", "embedding_indices.safetensors", "embedding_coefficients.safetensors"
    for name in names:
        if shared.sha256(BODY / name) != manifest["files"][name]:
            raise ValueError("An ancestor factor differs from the physical reference")
    common, ints, coeffs = (load_file(BODY / name, device=str(device)) for name in names)
    old_weight, prev_basis, old_gain = (common[work.PREFIX + key] for key in ("weight", "basis", "gain"))
    primary, layout = ints["parents"].long(), ints["layout"]
    basis = prev_basis[DROP:].contiguous()
    config = base.read(work.PARENT / "config.json")
    overlay = base.read(work.PARENT / "overlay.json")
    with work.loader.TensorShards(work.PARENT, work.loader.source_index(work.PARENT)) as shards:
        tail = shards.weight(work.PREFIX + "weight")[sorted(plan["mask"])].to(device=device, dtype=torch.float32)
        metric, *_ = work.first_metric(shards, config, overlay["projections"], device)
    lf = torch.linalg.cholesky(metric)
    target = tail @ lf
    exact_weighted = old_weight.float() @ lf
    basis_weighted = basis.float() @ lf
    q, _ = torch.linalg.qr(basis_weighted.T)
    second, gain = ancestors(target - (target @ q) @ q.T, exact_weighted - (exact_weighted @ q) @ q.T, primary)
    if (second == primary).any() or not gain.isfinite().all():
        raise ValueError("Need a distinct trained reference with finite gains for every row")
    a, b = gain.unbind(-1)
    residual = target - a[:, None].float() * exact_weighted[primary] - b[:, None].float() * exact_weighted[second]
    chol = torch.linalg.cholesky(basis_weighted @ basis_weighted.T)
    coef = torch.cholesky_solve((residual @ basis_weighted.T).T, chol).T.to(torch.bfloat16).contiguous()
    original_approx = F.linear(coeffs[work.PREFIX + "coefficients"], prev_basis.T).float() + old_gain[:, None].float() * old_weight[primary].float()
    joint_approx = F.linear(coef, basis.T).float() + a[:, None].float() * old_weight[primary].float() + b[:, None].float() * old_weight[second].float()
    before = ((tail - original_approx.to(torch.bfloat16).float()) @ lf).square().sum(dim=-1)
    after = ((tail - joint_approx.to(torch.bfloat16).float()) @ lf).square().sum(dim=-1)
    assets = export(plan, manifest, {names[0]: common | {work.PREFIX + "basis": basis, work.PREFIX + "gain": a},
                                      names[1]: {"layout": layout, "parents": ints["parents"], "second": second.to(torch.int32)},
                                      names[2]: {work.PREFIX + "coefficients": torch.cat((coef, b[:, None]), dim=-1)}})
    result = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "physical": assets,
              "parameters": plan["parameters"], "nonzero_second": int(b.ne(0).sum()),
              "rows_improved": int((after < before).sum()), "static_weighted_before": float(before.sum()),
              "static_weighted_after": float(after.sum()), "construction_seconds": monotonic() - timer}
    shared.save(REPORT / "construction.json", result)
    print(result, flush=True)


def load_joint(folder, devices):
    manifest = base.read(folder / MANIFEST)
    index = folder / "embedding_indices.safetensors"
    if manifest["role"] != ROLE or shared.sha256(index) != manifest["files"][index.name]:
        raise ValueError("Invalid joint input checkpoint metadata")
    data = load_file(index, device=str(devices[0]))
    parents, second, layout = data["parents"], data["second"], data["layout"]
    boundary = manifest["vocab_size"] - len(manifest["tail_ids"])
    if (second.shape != parents.shape or second.dtype != torch.int32 or second.min().item() < 0
            or second.max().item() >= boundary or (second == parents).any() or len(layout) != manifest["vocab_size"]):
        raise ValueError("Invalid second ancestor or logical row layout")
    with patch.object(work, "FoldedInput", side_effect=lambda *a: JointInput(*a, second)):
        return load_bundle(folder, devices)


@torch.inference_mode()
def score(plan, role, devices):
    original = base.read(shared.REPORT / "protocol.json")
    tok = Tokenizer.from_file(str(work.PARENT / "tokenizer.json"))
    if role == "teacher":
        model = work.load_sharded(base.SOURCE, list(map(str, devices)), 32)
    elif role == "shared_metric":
        model = load_bundle(BODY, devices)
    else:
        result = base.read(REPORT / "construction.json")
        if result["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("The physical factors do not match the frozen protocol")
        model = load_joint(OUT, devices)
    with shared.olmo_layer_rope(model), patch.object(work, "REPORT", REPORT), patch.object(shared, "REPORT", REPORT):
        if role == ROLE:
            parity = work.generation_check(model, plan)
            if parity["native"] != parity["repeated_without_cache"] or parity["complete_id_count"] != plan["vocab_size"]:
                raise ValueError("The native independent package did not reproduce greedy generation")
            (REPORT / role).mkdir(exist_ok=True)
            shared.save(REPORT / role / "generation.json", parity)
            dev = shared.evaluate(model, tok, original, role, "development")
            shared.save(REPORT / role / "development.json", dev)
        work.fresh_results(model, plan, role)
        teacher = REPORT / "teacher" / "fresh_c4.jsonl"
        if role == ROLE and teacher.exists():
            fresh = shared.compare(teacher, REPORT / ROLE / "fresh_c4.jsonl")
            if all(x["passes_2pct"] for x in dev.values()) and fresh["paired_ratio_95ci"][1] <= 1.02:
                holdout = shared.evaluate(model, tok, original, role, "holdout")
                shared.save(REPORT / role / "holdout.json", holdout)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "score"))
    parser.add_argument("--role", choices=(ROLE, "shared_metric", "teacher"))
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / f"{args.role or args.stage}.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = locked()
        if args.stage != "freeze":
            torch.cuda.set_device(args.devices[0])
            torch.set_float32_matmul_precision("highest")
        if args.stage == "build":
            build(plan, torch.device(args.devices[0]))
        elif args.stage == "score" and args.role:
            score(plan, args.role, args.devices)
        elif args.stage == "score":
            parser.error("score requires --role")
