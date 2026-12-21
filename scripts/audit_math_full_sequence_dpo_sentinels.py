"""Preserve counterfactual outputs when Flash and SDPA choose different near-tied tokens."""

import argparse

import numpy as np
import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_math_full_sequence_dpo_holdout as holdout
from scripts import math_full_sequence_dpo as experiment
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


class ArchivedSentinel(Exception):
    """The generator's complete trace has been archived with its real sentinel flags."""


@torch.inference_mode()
def margins(model, records, settings, tokenizer):
    tokens = records[0]["input"][:40]
    cache = max(
        settings["cache_length"], (max(len(x["input"]) + x["limit"] for x in records) + 63) // 64 * 64
    )
    with decoder_layer_rope():
        d = Decoder(model, batch=min(settings["batch_size"], len(records)), context=cache)
        with olmo_layer_rope(model, enabled=d.layer_rope):
            x = torch.tensor(tokens, device=model.device)[None, :]
            a = model(x, use_cache=False, logits_to_keep=1).logits[0, 0].float()
            b = d.prefill([tokens], [0])[0].float()
            next_token = int(b.argmax())
            merged = torch.cat([x, x.new_tensor([[next_token]])], dim=1)
            c = model(merged, use_cache=False, logits_to_keep=1).logits[0, 0].float()
            offset = torch.tensor([len(tokens)], device=model.device, dtype=torch.int32)
            e = d.forward(x.new_tensor([[next_token]]), d.slots[:1], offset)[0].float()

    def top_two(v):
        p, z = v.topk(2)
        ids = z.tolist()
        return {
            "token_ids": ids,
            "text": [tokenizer.decode([i]) for i in ids],
            "logits": p.tolist(),
            "margin": float(p[0] - p[1]),
        }

    return {
        "ids": tokens,
        "first_case": records[0]["row"]["id"],
        "incremental_given_flash_token": next_token,
        "prefill": {"sdpa": top_two(a), "flash": top_two(b)},
        "incremental": {"sdpa": top_two(c), "flash": top_two(e)},
    }


def run(cfg, name, device):
    path = holdout.ROOT / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    published = holdout.counter.generate

    def archive(model, records, tok, settings):
        rows, sentinels = published(model, records, tok, settings)
        if all(sentinels["top1"]):
            return rows, sentinels
        ref = holdout.checkpoint(cfg, name)
        meta = read_json(ref)
        shards = (
            meta["shards"]
            if name not in cfg["sources"]
            else {x["path"]: x["lfs"]["oid"] for x in meta["entries"] if x["path"].endswith(".safetensors")}
        )
        detail = margins(model, records, settings, tok)
        holdout.ROOT.mkdir(parents=True, exist_ok=True)
        write_json(
            path,
            {
                "external_protocol_sha256": sha(holdout.LOCK),
                "preexisting_external_lock_sha256": holdout.COHORT_SHA,
                "checkpoint_sha256": sha(ref),
                "shards_sha256": shards,
                "sentinels": sentinels,
                "sentinel_top_two": detail,
                "sentinel_archiver_sha256": sha(__file__),
                "parameters": sum(p.numel() for p in model.parameters()),
                "rows": rows,
            },
        )
        print(name, len(rows), sha(path), "sentinel disagreement preserved", sentinels, detail, flush=True)
        raise ArchivedSentinel

    holdout.counter.generate = archive
    try:
        holdout.run(cfg, name, device)
    except ArchivedSentinel:
        pass
    finally:
        holdout.counter.generate = published


def report(cfg):
    frozen, hold, _, _ = holdout.protocol(cfg)
    baseline = list(cfg["sources"])
    models = [*baseline, cfg["candidate"], cfg["control"]]
    expected = {e["row"]["id"]: e["row"]["task"] for e in hold}
    data, receipt = {}, {}
    for n in models:
        p = holdout.ROOT / f"{n}.json"
        z = read_json(p)
        verify(holdout.LOCK, z["external_protocol_sha256"])
        verify(holdout.checkpoint(cfg, n), z["checkpoint_sha256"])
        sentinels = z["sentinels"]
        if not all(0 <= x < 0.06 for x in sentinels["relative_logits"]):
            raise ValueError("the original Decoder.verify error threshold must pass")
        if not all(sentinels["top1"]) and "sentinel_top_two" not in z:
            raise ValueError("require a top-two record for any tie or first-token discrepancy")
        if z["parameters"] != 7_298_011_136 or z["checkpoint_sha256"] != frozen["models_sha256"][n]:
            raise ValueError("the native checkpoint changed")
        data[n] = {a["id"]: a for a in z["rows"]}
        if len(z["rows"]) != 88 or {i: a["task"] for i, a in data[n].items()} != expected:
            raise ValueError("different official 64+24 holdout")
        receipt[n] = {"sha256": sha(p), "checkpoint_sha256": z["checkpoint_sha256"], "sentinels": sentinels}
        if "sentinel_top_two" in z:
            receipt[n]["sentinel_top_two"] = z["sentinel_top_two"]
    math = [i for i, t in expected.items() if t == "gsm_diag"]
    code = [i for i, t in expected.items() if t == "mbpp_diag"]
    rng = np.random.default_rng(holdout.SEED)
    mi = rng.integers(0, len(math), size=(holdout.DRAWS, len(math)))
    ci = rng.integers(0, len(code), size=(holdout.DRAWS, len(code)))
    arrays = {
        "raw_math": np.asarray([[d[i]["correct"] for i in math] for d in data.values()], dtype=np.int8),
        "completed_math": np.asarray(
            [[d[i]["correct"] and d[i]["finish"] != "length" for i in math] for d in data.values()],
            dtype=np.int8,
        ),
        "executed": np.asarray([[d[i]["correct"] for i in code] for d in data.values()], dtype=np.int8),
    }
    out = {}
    for metric, a in arrays.items():
        points = a.mean(1) * 100
        draws = a[:, ci if metric == "executed" else mi].mean(2) * 100
        out[metric] = {
            "count": dict(zip(models, a.sum(1).tolist(), strict=True)),
            "n": a.shape[1],
            "dpo_vs_each": {
                n: {
                    "delta_pp": float(points[2] - points[j]),
                    "paired_95_pp": np.quantile(draws[2] - draws[j], [0.025, 0.975]).tolist(),
                    "gains": int((a[2] > a[j]).sum()),
                    "losses": int((a[2] < a[j]).sum()),
                }
                for j, n in enumerate(models)
                if j != 2
            },
        }
    raw, done, exc = (arrays[k] for k in ("raw_math", "completed_math", "executed"))
    macro = 50 * (raw.mean(1) + exc.mean(1))
    draws = 50 * (raw[:, mi].mean(2) + exc[:, ci].mean(2))
    best = np.quantile(draws[2] - draws[:2].max(axis=0), [0.025, 0.975]).tolist()
    dpo_vs_sft = np.quantile(draws[2] - draws[3], [0.025, 0.975]).tolist()
    out["macro_equal_raw_math_execution"] = {
        "percentage": dict(zip(models, macro.tolist(), strict=True)),
        "dpo_vs_best_teacher_pp": float(macro[2] - macro[:2].max()),
        "dpo_vs_best_teacher_paired_95_pp": best,
        "dpo_vs_sft_pp": float(macro[2] - macro[3]),
        "dpo_vs_sft_paired_95_pp": dpo_vs_sft,
    }
    qualifies = bool(
        raw[2].sum() > raw[:2].sum(1).max()
        and done[2].sum() > done[:2].sum(1).max()
        and exc[2].sum() >= exc[:2].sum(1).max()
        and best[0] > 0
    )
    write_json(
        holdout.SCORES,
        {
            "seal_sha256": sha(holdout.LOCK),
            "prior_external_sha256": holdout.COHORT_SHA,
            "receipts": receipt,
            "analysis_sha256": sha(__file__),
            "qualification": frozen["qualification"],
            "qualifies_progressive_diagnostic": qualifies,
            "metrics": out,
            "scored_rows": {
                n: [{k: v for k, v in row.items() if k not in ("text", "generated")} for row in d.values()]
                for n, d in data.items()
            },
        },
    )
    print(
        "external qualifies",
        qualifies,
        {k: v["count"] for k, v in out.items() if "count" in v},
        out["macro_equal_raw_math_execution"],
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("run", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(experiment.PLAN)
    if args.action == "run":
        run(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
