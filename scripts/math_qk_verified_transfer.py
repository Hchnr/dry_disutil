"""Use only executable Code rollouts and completed Math rollouts for a static Q/K map."""

import argparse
import gc
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.generation import CODE_END as SIGNED_END
from drydistill.generation import early_stop, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_anchored_residual_map as packing
from scripts import math_attention_phase_map as decode
from scripts import math_code_revision as sources
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_qk_teacher_transfer as original
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

STEM = "math_qk_verified_transfer"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
ROUTES = REPORTS / f"{STEM}_selection.json"
FIT = REPORTS / f"{STEM}_fit.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = Path(f"results/ifeval_fusion/{STEM}")
ART = Path(f"/tmp/dry_disutil_20261218/{STEM}")
MATH, CODE = "olmo-math31", "olmo-code"
CODE_END = re.compile(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)")


class RecordedTokenizer:
    def __init__(self, path):
        self.inner = Tokenizer.from_file(path)
        self.last = None

    def decode(self, tokens, **kwargs):
        self.last = list(tokens)
        return self.inner.decode(tokens, **kwargs)


def frozen_rows(cfg, split, tokenizer, math_tk, gen):
    rows = [{"id": i, "question": q, "answer": a, "task": "gsm_diag"} for i, q, a in cfg[f"{split}_math"]]
    for style in ("raw", "signed"):
        for e in cfg[f"{split}_{style}"]:
            sig, desc = e["signature"], e["description"]
            question = f"Implement {sig}. {desc}" if style == "raw" else f'def {sig}:\n    """{desc}"""\n'
            rows.append(
                {
                    "id": e["id"],
                    "question": question,
                    "signature": sig,
                    "task": "mbpp_diag" if style == "raw" else "humaneval",
                    "tests": e["tests"],
                }
            )
    items = []
    for row in rows:
        text, budget = prompt(row, gen)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if ids != math_tk.encode(text, add_special_tokens=False).ids:
            raise ValueError(f"tokenizer mismatch for {row['id']}")
        items.append({"row": row, "ids": ids, "budget": budget})
    return items


def lock_protocol(cfg):
    config = sources.baseline.GENERATION
    locked_previous = original.lock_protocol(read_json(original.PLAN))
    gen = read_json(config)
    for name, digest in cfg["sources"].items():
        verify(sources.MODELS / name / "source.json", digest)
    paths = [
        PLAN,
        Path(__file__),
        original.LOCK,
        Path(original.__file__),
        Path(packing.__file__),
        Path(decode.__file__),
        Path("src/drydistill/generation.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path(gen["tokenizer"]),
        config,
    ]
    fixed = {
        "source_sha256": cfg["sources"],
        "engine_sha256": {str(path): sha(path) for path in paths},
        "selection": (
            "use only successful exact greedy Code trajectories where greedy Math fails and both have "
            "a concrete first different token; use only Math's nontruncated numeric-correct greedy math; "
            "take minimum per-stratum counts by shortest teacher path then stable ID, add shortest remaining as budget permits"
        ),
        "admission": locked_previous["admission"],
    }
    if LOCK.exists():
        saved = read_json(LOCK)
        if any(saved[k] != v for k, v in fixed.items()):
            raise ValueError("verified Q/K protocol has changed after freeze")
        return saved
    code_tk = Tokenizer.from_file(gen["tokenizer"])
    math_tk = Tokenizer.from_file(str(sources.MODELS / MATH / "tokenizer.json"))
    partitions = {
        s: frozen_rows(cfg, s, code_tk, math_tk, gen) for s in ("pool", "development", "independent")
    }
    prior = [e["row"] for s in ("development", "independent") for e in locked_previous["evaluation"][s]]
    prior.extend(e["row"] for e in locked_previous["fit"])
    audit = {
        f"{a}_versus_{b}": diagnostic.overlap_audit([i["row"] for i in left], [i["row"] for i in right])
        for k, (a, left) in enumerate(partitions.items())
        for b, right in list(partitions.items())[k + 1 :]
    }
    audit.update(
        {
            f"original_{name}": diagnostic.overlap_audit(prior, [e["row"] for e in rows])
            for name, rows in partitions.items()
        }
    )
    ids = [d["row"]["id"] for part in partitions.values() for d in part]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item identifiers")
    lock = {
        **fixed,
        "pool": partitions["pool"],
        "evaluation": {k: partitions[k] for k in ("development", "independent")},
        "overlap": audit,
        "cache_length": gen["cache_length"],
        "stop_ids": gen["stops"],
    }
    write_json(LOCK, lock)
    return lock


def raw_launch(row, output):
    name = row.get("signature", "").partition("(")[0]
    cut = CODE_END.split(output, maxsplit=1)[0]
    return bool(re.search(rf"(?m)^\s*def\s+{re.escape(name)}\s*\(", cut))


@torch.inference_mode()
def screen(cfg, name, device):
    locked = lock_protocol(cfg)
    if name not in cfg["sources"]:
        raise ValueError("screening only applies to unmodified teachers")
    output = ROOT / f"pool_{name}.json"
    if output.exists():
        raise FileExistsError(output)
    model = load_model(sources.MODELS / name, device)
    gen = read_json(sources.baseline.GENERATION)
    tk = RecordedTokenizer(gen["tokenizer"])
    entries = [e for e in locked["pool"] if name == MATH or e["row"]["task"] != "gsm_diag"]
    packet = sorted(((e["row"], e["ids"], e["budget"]) for e in entries), key=lambda e: len(e[1]))
    results = []
    with decoder_layer_rope():
        engine = Decoder(model, batch=cfg["batch"], context=locked["cache_length"])
        check = engine.verify(packet[0][1][:40])
        for row, text, tokens, finish in engine.generate(packet, locked["stop_ids"], tk, early_stop):
            if len(tk.last) != tokens:
                raise ValueError("freely emitted token IDs were not captured")
            results.append(
                {
                    "id": row["id"],
                    "task": row["task"],
                    "tokens": tokens,
                    "token_ids": tk.last,
                    "text": text,
                    "finish": finish,
                    "def_before_cut": raw_launch(row, text) if row["task"] == "mbpp_diag" else None,
                    **score(row, text),
                }
            )
    if {r["id"] for r in results} != {e["row"]["id"] for e in entries}:
        raise ValueError("an original teacher failed to produce its full pool")
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(
        output,
        {"lock_sha256": sha(LOCK), "model_sha256": cfg["sources"][name], "check": check, "rows": results},
    )
    print(
        "pool",
        name,
        len(results),
        {
            k: sum(r["correct"] for r in results if r["task"] == k)
            for k in ("mbpp_diag", "humaneval", "gsm_diag")
        },
        flush=True,
    )


def select(cfg):
    locked = lock_protocol(cfg)
    archive, digests = {}, {}
    for name in (MATH, CODE):
        file = ROOT / f"pool_{name}.json"
        info = read_json(file)
        verify(LOCK, info["lock_sha256"])
        if info["model_sha256"] != cfg["sources"][name] or not all(info["check"]["top1"]):
            raise ValueError("wrong discovery teacher")
        archive[name] = {r["id"]: r for r in info["rows"]}
        digests[name] = sha(file)
    if ROUTES.exists():
        old = read_json(ROUTES)
        if old["base_lock_sha256"] != sha(LOCK) or old["source_trajectories_sha256"] != digests:
            raise ValueError("natural discovery trajectories changed after selection")
        return old

    tokenizer = Tokenizer.from_file(read_json(sources.baseline.GENERATION)["tokenizer"])

    def path(group, pos, neg=None):
        want = pos["token_ids"]
        ids = group["ids"]
        g = group["row"]
        if neg is not None:
            pattern = CODE_END if g["task"] == "mbpp_diag" else SIGNED_END
            scored_prefix = pattern.split(pos["text"], maxsplit=1)[0]
            if scored_prefix != pos["text"]:
                for n in range(len(want) - 1, 0, -1):
                    text = tokenizer.decode(want[:n], skip_special_tokens=False)
                    if scored_prefix.startswith(text) and score(g, text)["correct"]:
                        want = want[:n]
                        break
                else:
                    return None
        start = len(ids)
        reference = ids + want
        item = {
            "row": g,
            "ids": ids,
            "def_before_cut": pos["def_before_cut"],
            "source_stop": pos["finish"],
            "teacher_emitted_tokens": len(want),
        }
        if neg is None:
            # The final current state has a real teacher distribution. Padding only supplies a
            # dummy index for this distribution, and is not a target token or part of the fitting budget.
            reference.append(locked["stop_ids"][0])
            points = sorted(
                {start, *range(start + 1, len(reference), cfg["body_stride"]), len(reference) - 1}
            )
            item.update(ref_ids=reference, points=[points], cost=len(reference) - 1)
        else:
            bad = neg["token_ids"]
            cut = next((i for i, (a, b) in enumerate(zip(want, bad)) if a != b), None)
            if cut is None:
                return None
            head = sorted(
                set(range(start, min(start + cfg["head_positions"], len(reference)))) | {start + cut}
            )
            tail = [
                i
                for i in range(start + cfg["head_positions"], len(reference), cfg["body_stride"])
                if i not in head
            ]
            if not tail:
                return None
            item.update(
                ref_ids=reference,
                points=[head, tail],
                cost=len(reference),
                branch={
                    "at": start + cut,
                    "accepted": want[cut],
                    "rejected": bad[cut],
                    "relative": cut,
                    "rejected_echo": g["task"] == "mbpp_diag" and not neg["def_before_cut"],
                },
            )
        return item

    candidates = {k: [] for k in ("gsm_diag", "mbpp_diag", "humaneval")}
    decisions = []
    for entry in locked["pool"]:
        row = entry["row"]
        k, key = row["task"], row["id"]
        anchor = archive[MATH][key]
        donor = archive[CODE].get(key)
        if donor is None:
            eligible = path(entry, anchor) if anchor["correct"] and anchor["finish"] != "length" else None
        else:
            eligible = (
                path(entry, donor, anchor)
                if donor["correct"]
                and donor["finish"] != "length"
                and not anchor["correct"]
                and (k != "mbpp_diag" or donor["def_before_cut"])
                else None
            )
        decisions.append(
            {
                "id": key,
                "task": k,
                "eligible": eligible is not None,
                "anchor_correct": bool(anchor["correct"]),
                "anchor_finish": anchor["finish"],
                "donor_correct": bool(donor["correct"]) if donor else None,
                "donor_finish": donor["finish"] if donor else None,
            }
        )
        if eligible is not None:
            candidates[k].append(eligible)
    min_n = {k: cfg["math_min"] if k == "gsm_diag" else cfg["per_code_style_min"] for k in candidates}
    max_n = {k: cfg["math_max"] if k == "gsm_diag" else cfg["per_code_style_max"] for k in candidates}
    for rows in candidates.values():
        rows.sort(key=lambda r: (r["cost"], r["row"]["id"]))
    keep = {k: rows[: min_n[k]] for k, rows in candidates.items()}
    total = sum(r["cost"] for rows in keep.values() for r in rows)
    feasible = total <= cfg["calibration_token_cap"] and all(len(keep[k]) == n for k, n in min_n.items())
    if feasible:
        optional = sorted(
            (r["cost"], r["row"]["id"], k, r)
            for k, data in candidates.items()
            for r in data[min_n[k] : max_n[k]]
        )
        for cost, _, k, r in optional:
            if cost + total <= cfg["calibration_token_cap"]:
                keep[k].append(r)
                total += cost
    selected = [r for rows in keep.values() for r in rows] if feasible else []
    discovered = {k: len(v) for k, v in candidates.items()}
    selection = {
        "base_lock_sha256": sha(LOCK),
        "source_trajectories_sha256": digests,
        "decisions": decisions,
        "eligible_pool_count": discovered,
        "feasible": feasible,
        "fit": selected,
        "screened_inputs": {n: len(rs) for n, rs in archive.items()},
        "screened_total_generated_tokens": {
            n: sum(r["tokens"] for r in rs.values()) for n, rs in archive.items()
        },
        "selected_tokens": sum(e["cost"] for e in selected),
        "minimum_path_cost": total if not feasible else None,
    }
    write_json(ROUTES, selection)
    print(
        "selected",
        feasible,
        discovered,
        {k: len(v) for k, v in keep.items()},
        selection["selected_tokens"],
        flush=True,
    )
    return selection


def fit(cfg, model, packets, targets, branches, *, with_teacher):
    torch.manual_seed(cfg["seed"])
    pairs, handles = original.allocate_adapters(cfg, model)
    factors = [p for pair in pairs.values() for p in pair]
    opt = torch.optim.AdamW(factors, lr=cfg["learning_rate"])
    track = []
    try:
        with olmo_layer_rope(model):
            for epoch in range(cfg["epochs"]):
                opt.zero_grad(set_to_none=True)
                metrics = {}
                for task, group in packets.items():
                    logp = original.projected(model, group)
                    if task == "gsm_diag":
                        loss = cfg["math_weight"] * original.dl(logp, targets[task]).mean()
                    else:
                        nll = -logp.gather(-1, group["labels"][:, None]).squeeze(1)
                        if with_teacher:
                            frac = cfg["source_fraction"]
                            nll = (1 - frac) * nll + frac * original.dl(logp, targets[task])
                        pos, good, bad = branches[task].T
                        margin = logp[pos, good] - logp[pos, bad]
                        loss = torch.stack(
                            [nll[group["roles"] == r].mean() for r in group["roles"].unique()]
                        ).mean()
                        loss = loss + cfg["branch_weight"] * F.softplus(cfg["branch_margin"] - margin).mean()
                        metrics[task + "_margin"] = float(margin.detach().mean())
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite objective")
                    loss.backward()
                    metrics[task] = float(loss.detach())
                torch.nn.utils.clip_grad_norm_(factors, 1.0)
                opt.step()
                track.append(metrics)
                if epoch in (0, 5, 11, cfg["epochs"] - 1):
                    print("fit", with_teacher, epoch + 1, metrics, flush=True)
    finally:
        for h in handles:
            h.remove()
    return {k: cfg["adapter_scale"] * b.detach() @ a.detach() for k, (a, b) in pairs.items()}, track


@torch.no_grad()
def construct(cfg, device):
    selection = select(cfg)
    if not selection["feasible"]:
        print("fixed feasibility gate failed", flush=True)
        return
    lock = lock_protocol(cfg)
    torch.set_float32_matmul_precision("highest")
    rows = selection["fit"]
    packets = original.batches({"fit": rows}, device)
    branches = {}
    for task in ("mbpp_diag", "humaneval"):
        offsets = []
        i = 0
        for e in (r for r in rows if r["row"]["task"] == task):
            points = e["points"][0] + e["points"][1]
            t = e["branch"]
            offsets.append((i + points.index(t["at"]), t["accepted"], t["rejected"]))
            i += len(points)
        branches[task] = torch.tensor(offsets, device=device)
        x, y, _ = branches[task].T
        if not torch.equal(packets[task]["labels"][x], y):
            raise ValueError("paired divergence indexing is wrong")
    donor = load_model(sources.MODELS / CODE, device)
    targets = original.teacher_outputs(
        donor, {k: v for k, v in packets.items() if k != "gsm_diag"}, cfg["top_k"]
    )
    del donor
    gc.collect()
    torch.cuda.empty_cache()
    model = load_model(sources.MODELS / MATH, device).requires_grad_(False)
    targets.update(original.teacher_outputs(model, {"gsm_diag": packets["gsm_diag"]}, cfg["top_k"]))
    with torch.enable_grad():
        teacher, main_trace = fit(cfg, model, packets, targets, branches, with_teacher=True)
        plain, ce_trace = fit(cfg, model, packets, targets, branches, with_teacher=False)
    arms = {cfg["candidate"]: {}, cfg["control"]: {}}
    physics = {}
    for (i, tag), change in teacher.items():
        key = f"model.layers.{i}.self_attn.{tag}.weight"
        w = original.matrix_module(model, (i, tag)).weight
        first = w.float()
        a = (first + change).to(w.dtype)
        d = a.float() - first
        energy = float(d.square().sum())
        b, scale = packing.apply_energy(w, plain[i, tag], energy, 12)
        v = b.float() - first
        arms[cfg["candidate"]][key], arms[cfg["control"]][key] = a.cpu(), b.cpu()
        physics[key] = {
            "teacher_E": energy,
            "ce_E": float(v.square().sum()),
            "teacher_changed": int(d.count_nonzero()),
            "ce_changed": int(v.count_nonzero()),
            "cosine": float(F.cosine_similarity(d.flatten(), v.flatten(), dim=0)),
            "scale": scale,
        }
    write_json(
        FIT,
        {
            "lock_sha256": sha(LOCK),
            "selection_sha256": sha(ROUTES),
            "physics": physics,
            "teacher": main_trace,
            "ce": ce_trace,
            "sampled_positions": {k: int(batch["labels"].numel()) for k, batch in packets.items()},
        },
    )
    packing.ROOT, packing.ART, packing.LOCK = ROOT, ART, LOCK
    packing.export(cfg, {**lock, "fit_unique_tokens": selection["selected_tokens"]}, arms)


def evaluate(cfg, name, device):
    lock_protocol(cfg)
    decode.ROOT, decode.ART, decode.LOCK = ROOT, ART, LOCK
    decode.lock_protocol = lock_protocol
    decode.evaluate(cfg, name, device)


def report(cfg):
    lock_protocol(cfg)
    original.ROOT, original.ART, original.LOCK, original.SCORES = ROOT, ART, LOCK, SCORES
    original.lock_protocol = lock_protocol
    original.report(cfg)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=("freeze", "screen", "select", "construct", "evaluate", "report"))
    a.add_argument("name", nargs="?")
    a.add_argument("--device", default="cuda:4")
    args = a.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        locked = lock_protocol(cfg)
        print("frozen", sha(LOCK), "screening cohort", len(locked["pool"]), flush=True)
    elif args.action == "screen":
        screen(cfg, args.name, args.device)
    elif args.action == "select":
        select(cfg)
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "evaluate":
        evaluate(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
