"""Apply the prespecified readout transport to the physical compact/dense pair."""

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_guarded_code_readout as dense_study
from scripts import eval_olmo31_protected_qk_output_swap_formal as compact_study
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = compact_study.swap.REPORT / "guarded_readout"
LOCK = REPORT / "protocol.json"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_compact_guarded_readout")
ART = WORK / "checkpoint"
RAW = compact_study.RAW / "guarded_readout"
PROBE, RECEIPT = REPORT / "shadow.json", REPORT / "checkpoint.json"
ARM_SLOTS = {"compact": "fixed_masked", "dense": "code31"}
ARMS = ("readout", "compact", "dense")


def freeze():
    if LOCK.exists():
        return checked()
    original = dense_study.checked()
    compact_ref, dense_ref = (
        compact_study.swap.RECEIPT,
        (compact_study.swap.REPORT.parents[1] / "uniform_reciprocal.json"),
    )
    previous = compact_study.freeze()
    compact, dense = dense_study.prior.read(compact_ref), dense_study.prior.read(dense_ref)
    if dense["weights_sha256"] != previous["same_full_fused"]["weights_sha256"]:
        raise ValueError("Wrong full-size parent for compact restoration")
    slots = {"fixed_masked": compact, "code31": dense}
    models = {
        role: {
            "path": row["path"],
            "shards": {"model.safetensors": row["weights_sha256"]},
            "parameters": row["parameters"],
        }
        for role, row in slots.items()
    }
    sources = (
        Path(__file__),
        dense_study.LOCK,
        Path(dense_study.__file__),
        compact_study.LOCK,
        compact_ref,
        dense_ref,
        dense_study.prior.LOCK,
        *(
            Path(model["path"]) / file
            for model in models.values()
            for file in ("config.json", "tokenizer.json")
        ),
    )
    p = original | {
        "sources": original["sources"] | {str(x): sha(x) for x in sources},
        "models": models,
        "capture_roles": ARM_SLOTS,
        "scope": "Run the same training states, readout rank, gain, ridge and prelocked shadow criteria on compact versus its full-size parent. "
        "No official outputs or LBPP examples used to fit. Execute all three physical models on the inherited LBPP questions.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("frozen same-readout transfer to compact source", sha(LOCK), flush=True)
    return p


def checked():
    p = dense_study.prior.read(LOCK)
    for file, digest in p["sources"].items():
        verify(Path(file), digest)
    return p


def reuse(stage, role, device):
    p = checked()
    slot = ARM_SLOTS[role] if role else ARM_SLOTS["compact"]
    with (
        patch.multiple(
            dense_study, LOCK=LOCK, REPORT=REPORT, WORK=WORK, ART=ART, RECEIPT=RECEIPT, PROBE=PROBE
        ),
        patch.object(dense_study.prior, "PARAMETERS", p["models"][slot]["parameters"]),
    ):
        if stage == "capture":
            dense_study.capture(slot, device)
        else:
            dense_study.build(device)


@torch.inference_mode()
def execute(role, device):
    plan = checked()
    archive = dense_study.prior.checked()
    path = RAW / f"{role}.json"
    if path.exists():
        raise FileExistsError(path)
    if role == "readout":
        model_spec = dense_study.prior.read(RECEIPT)
        verify(LOCK, model_spec["protocol_sha256"])
        verify(PROBE, model_spec["shadow_sha256"])
        checkpoint = ART
        digest, parameters = model_spec["weights_sha256"], model_spec["parameters"]
    else:
        model_spec = plan["models"][ARM_SLOTS[role]]
        checkpoint = Path(model_spec["path"])
        digest, parameters = model_spec["shards"]["model.safetensors"], model_spec["parameters"]
    verify(checkpoint / "model.safetensors", digest)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    model = load_checkpoint(checkpoint, device)
    if sum(t.numel() for t in model.parameters()) != parameters:
        raise ValueError("Reloaded model doesn't match its physical count")
    tokenizer = Tokenizer.from_file(archive["tokenizer"])
    witness = WitnessTokenizer(tokenizer)
    inputs = [(case["row"], case["input"], archive["caps"]["code"]) for case in archive["cohorts"]["code"]]
    results = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=archive["batch"], context=archive["context"])
        preflight = decoder.verify(inputs[0][1][:48])
        if not all(preflight["top1"]):
            raise ValueError("Native LBPP preflight failed")
        for case, text, _, finish in decoder.generate(
            inputs, archive["stops"], witness, lambda _r, _t: False
        ):
            source = case["prompt"] + dense_study.prior.CODE_SUFFIX.split(text, maxsplit=1)[0]
            verdict = check(source, case["tests"])
            results.append(
                {
                    "id": case["id"],
                    "verdict": verdict,
                    "finish": finish,
                    "text": text,
                    "ids": list(witness.ids),
                }
            )
            if not len(results) % 16:
                print(role, len(results), len(inputs), flush=True)
    if Counter(row["id"] for row in results) != Counter(case[0]["id"] for case in inputs):
        raise ValueError("Incomplete LBPP evaluation")
    RAW.mkdir(parents=True, exist_ok=True)
    write_json(
        path,
        {
            "protocol_sha256": sha(LOCK),
            "role": role,
            "weights_sha256": digest,
            "preflight": preflight,
            "rows": results,
        },
    )
    print(role, sha(path), flush=True)


def report():
    plan = checked()
    archive = dense_study.prior.checked()
    order = [case["row"]["id"] for case in archive["cohorts"]["code"]]
    outputs = {}
    paths = {role: RAW / f"{role}.json" for role in ARMS}
    for role, path in paths.items():
        data = dense_study.prior.read(path)
        verify(LOCK, data["protocol_sha256"])
        expected = (
            dense_study.prior.read(RECEIPT)["weights_sha256"]
            if role == "readout"
            else plan["models"][ARM_SLOTS[role]]["shards"]["model.safetensors"]
        )
        if data["role"] != role or data["weights_sha256"] != expected:
            raise ValueError("A role was scored from an unregistered checkpoint")
        outputs[role] = {row["id"]: row["verdict"] == "pass" for row in data["rows"]}
        if Counter(row["id"] for row in data["rows"]) != Counter(order):
            raise ValueError("Unmatched LBPP observations")
    values = np.array([[outputs[role][i] for i in order] for role in ARMS], dtype=float)
    point, samples = bootstrap({"code": values}, 10_000, 20261219)
    summary = {
        "protocol_sha256": sha(LOCK),
        "raw_sha256": {role: sha(path) for role, path in paths.items()},
        "count": len(order),
        "correct": dict(zip(ARMS, values.sum(axis=1).astype(int).tolist(), strict=True)),
        "readout_vs": {
            role: {
                "difference_pp": float(point["code"][0] - point["code"][i]),
                "ci95_pp": np.quantile(samples["code"][0] - samples["code"][i], [0.025, 0.975]).tolist(),
                "new_passes": int(((values[0] == 1) & (values[i] == 0)).sum()),
                "lost_passes": int(((values[0] == 0) & (values[i] == 1)).sum()),
            }
            for i, role in enumerate(ARMS)
            if i
        },
    }
    write_json(REPORT / "lbpp_scores.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "capture", "build", "code", "report"))
    parser.add_argument("--role", choices=ARMS)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.stage == "capture" and args.role not in ARM_SLOTS:
        parser.error("capture needs the compact or dense role")
    if args.stage == "code" and args.role is None:
        parser.error("code needs a role")
    if args.stage in ("capture", "build"):
        reuse(args.stage, args.role, args.device)
    elif args.stage == "code":
        execute(args.role, args.device)
    else:
        {"freeze": freeze, "report": report}[args.stage]()
