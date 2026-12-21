"""Make fixed SwiGLU action features insensitive to measured prompt changes."""

import argparse
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_causal_decision_transfer as family
from scripts import olmo31_relocate_retired_channel as base

fold, recording, authors, native = base.fold, base.recording, base.authors, base.native
io, trial, reach = base.io, base.trial, base.reach
REPORT = base.REPORT.parent / "prompt_invariant_channel_map"
WORK = base.WORK.parent / "olmo31_prompt_invariant_channel_map"
LOCK = REPORT / "protocol.json"
TRAIN_WRAPPERS = {
    "math": ("Read the problem below carefully.\n\n", "Use the requested final answer format for this problem.\n\n"),
    "code": ("# Complete the function described below.\n\n", "# Use the provided signature and follow the specification.\n\n"),
}
TEST_WRAPPERS = {
    "math": ("Here is a problem about exact arithmetic.\n\n", "Give an exact result for the following problem.\n\n"),
    "code": ("# Solve the following function-completion exercise.\n\n", "# Use Python and respect the given input and output contract.\n\n"),
}


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for path, digest in p["pins"].items():
            io.verify(path, digest)
        return p
    p = base.freeze()
    frozen_family = family.freeze()
    tokfile = Path(p["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokfile))
    positives = {row["id"]: row for row in p["positives"]}
    train = {d: [] for d in p["discovery"]}
    test = {d: list(frozen_family["stimuli"][d]) for d in p["discovery"]}
    source_tests = {q["family"]: q for q in frozen_family["stimuli"]["code"] if q["variant"] == "paraphrase"}
    for domain, originals in p["discovery"].items():
        for item in originals:
            key = item["id"]
            if key not in positives:
                continue
            for index, wrapper in enumerate(TRAIN_WRAPPERS[domain]):
                words = tok.encode(wrapper + item["prompt"], add_special_tokens=False).ids
                train[domain].append({"id": f"{key}/nuisance_{index}", "source": key, "input_ids": words,
                                      "forced_prefix": positives[key]["prefix"], "index": positives[key]["index"]})
            for index, wrapper in enumerate(TEST_WRAPPERS[domain]):
                message = wrapper + item["prompt"]
                query = item | {"id": f"{key}/unfitted_wrapper_{index}", "family": key,
                                "variant": "unfitted_wrapper", "prompt": message,
                                "input_ids": tok.encode(message, add_special_tokens=False).ids}
                if domain == "code":
                    query["extra_tests"] = source_tests[key]["extra_tests"]
                test[domain].append(query)
    if [len(train[d]) for d in ("math", "code")] != [2, 12] or [len(test[d]) for d in ("math", "code")] != [4, 24]:
        raise ValueError("Unexpected number of calibration and unseen variants")
    reports = [base.REPORT / f"{arm}.json" for arm in ("relocated", "removal_control")]
    pins = (Path(__file__), base.LOCK, family.LOCK, tokfile, base.REPORT / "fit.json", *reports,
            Path(fold.__file__), Path(recording.__file__), Path("src/drydistill/olmo_decode.py"))
    fit = trial.read(base.REPORT / "fit.json")
    io.verify(base.LOCK, fit["protocol_sha256"])
    incoming = p | {"pins": {str(f): io.sha(f) for f in pins}, "calibration_variants": train, "evaluation_variants": test,
                    "slots": fit["channels"], "retained_checkpoints": {f.stem: trial.read(f)["model"] for f in reports},
                    "fit_rule": "Take both registered fixed-prefix prompt changes for each original verified source. "
                    "Project the receiver residuals onto the orthogonal complement of all 14 perturbations. "
                    "Fit the same 7 maximum-margin features with the same original states and 7,211 guards. "
                    "Keep the donor up rows and solve the down columns to reproduce the original BF16 source effects. "
                    "Compare native zero forcing on 28 unfitted variants with the two existing dense arms and anchor. "
                    "Do not use unfitted variants, completion answers or generation outcomes for gate selection."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, incoming)
    return incoming


@torch.inference_mode()
def forced_frames(model, plan, domain):
    rows = plan["calibration_variants"][domain]
    width = max(len(r["input_ids"]) for r in rows) + native.CAPS[domain]
    context = ((width + 127) // 128) * 128
    output = {}
    with decoder_layer_rope():
        decoder = recording.LayerRecorder(model, next(model.parameters()).device, context, False)
        try:
            for start in range(0, len(rows), native.BATCH):
                block = rows[start:start + native.BATCH]
                anchors = [len(r["input_ids"]) for r in block]
                decoder.source_at = {s: i + r["index"] - 1 for s, (i, r) in enumerate(zip(anchors, block, strict=True))}
                decoder.witness.clear()
                decoder.prefill([r["input_ids"] for r in block], list(range(len(block))))
                for step in range(max(r["index"] for r in block)):
                    ids, positions = [0] * native.BATCH, [0] * native.BATCH
                    for slot, (r, first) in enumerate(zip(block, anchors, strict=True)):
                        if step < r["index"]:
                            ids[slot], positions[slot] = r["forced_prefix"][step], first + step
                    decoder.step(ids, positions)
                output.update({r["id"]: decoder.witness[s]["residual"] for s, r in enumerate(block)})
        finally:
            decoder.close()
    return output


@torch.inference_mode()
def materialize(plan, device):
    model, tok = native.load_model(plan["anchor"], device)
    _, protected, sources = fold.collect(model, tok, plan)
    rows = [sources[p["id"]]["residual"] for p in plan["positives"]]
    h_source = torch.stack(rows).float()
    h_old = {r["id"]: h for r, h in zip(plan["positives"], h_source, strict=True)}
    directions, hidden_new = [], []
    for domain, variants in plan["calibration_variants"].items():
        frames = forced_frames(model, plan, domain)
        for query in variants:
            h = frames[query["id"]].float()
            hidden_new.append(h)
            directions.append(h - h_old[query["source"]])
    perturbations = torch.stack(directions)
    _, spectrum, right = torch.linalg.svd(perturbations.double(), full_matrices=False)
    keep = spectrum > spectrum[0] * 1e-6
    axes = right[keep].float()

    def project(rows):
        return rows - (rows @ axes.T) @ axes

    guard = protected[:, :h_source.shape[1]].float()
    gate, diagnostics, _, _ = fold.latent_gates(project(h_source), project(guard))
    ref = plan["retained_checkpoints"]["relocated"]
    path = Path(ref["path"]) / "model.safetensors"
    io.verify(path, ref["shards"][path.name])
    indices = torch.tensor(plan["slots"])
    with safe_open(path, framework="pt", device="cpu") as f:
        gate_old, up = [f.get_tensor(k).index_select(0, indices).to(device) for k in fold.MATRICES[:2]]
        prior_down = f.get_tensor(fold.MATRICES[-1]).index_select(1, indices).to(device)
    previous = base.activation(h_source.bfloat16(), gate_old, up).double()
    updated = base.activation(h_source.bfloat16(), gate, up).double()
    target = previous @ prior_down.double().T
    down = torch.linalg.solve(updated, target).T.bfloat16().contiguous()
    new_rows = torch.stack(hidden_new)
    gout = F.linear(new_rows.bfloat16(), gate).float()
    old_gout = F.linear(new_rows.bfloat16(), gate_old).float()
    pairs = [q["source"] for queries in plan["calibration_variants"].values() for q in queries]
    position = {p["id"]: i for i, p in enumerate(plan["positives"])}
    diagonal = torch.tensor([position[k] for k in pairs], device=device)
    at = torch.arange(len(new_rows), device=device)
    max_guard = F.linear(guard.bfloat16(), gate).float().amax(dim=0)
    diag = {"protocol_sha256": io.sha(LOCK), "nuisance_singular_values": spectrum.tolist(), "nuisance_rank": int(keep.sum()),
            "nuisance_span_max_bf16_gate_drift": float((perturbations @ gate.float().T).abs().max()),
            "old_calibration_own_gate": old_gout[at, diagonal].tolist(), "own_gate": gout[at, diagonal].tolist(),
            "max_guard_gate": max_guard.tolist(), "solver": diagnostics,
            "positives": [p["id"] for p in plan["positives"]],
            "source_response_residual_l2": (updated @ down.double().T - target).norm(dim=1).tolist()}
    io.write_json(REPORT / "fit.json", diag)
    print("invariance fit", diag, flush=True)
    if float(max_guard.max()) >= 0 or float(gout[at, diagonal].min()) <= 0:
        raise ValueError("Native storage did not preserve positive/negative gate separation")
    values = {}
    for axis, name, replacement in zip((0, 0, 1), fold.MATRICES, (gate, up, down), strict=True):
        value = model.get_parameter(name).detach().clone()
        value.index_copy_(axis, indices.to(device), replacement)
        values[name] = value.cpu()
    with patch.multiple(trial, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        trial.physical_copy("prompt_invariant", plan["anchor"], values, diag)


class GateDecoder(Decoder):
    def __init__(self, model, context, columns):
        device = next(model.parameters()).device
        self.columns = torch.tensor(columns, device=device)
        self.profile = torch.full((native.BATCH, context, len(columns)), float("nan"), dtype=model.dtype, device=device)
        self.hook = model.model.layers[-1].mlp.gate_proj.register_forward_hook(self.record)
        try:
            super().__init__(model, batch=native.BATCH, context=context)
        except BaseException:
            self.hook.remove()
            raise

    def record(self, _module, _inputs, output):
        self.gates = output.index_select(-1, self.columns)

    def prefill(self, seq, slots):
        z = super().prefill(seq, slots)
        for j, slot in enumerate(slots):
            self.profile[slot, len(seq[j])-1] = self.gates[j, len(seq[j])-1]
        return z

    def _step(self):
        z = self.forward(self.token, self.slots, self.position)
        return z.argmax(dim=-1), self.gates[:, 0]

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        actions, gates = self.output
        valid = torch.where(self.position > 0, self.position, self.context - 1).long()
        self.profile[self.slots.long(), valid] = gates
        return actions.tolist()


@torch.inference_mode()
def evaluate(plan, role, device):
    model_info = plan["retained_checkpoints"].get(role)
    if role == "anchor":
        model_info = plan["anchor"]
    elif role == "prompt_invariant":
        model_info = trial.read(REPORT / "prompt_invariant.json")["model"]
    model, tok = native.load_model(model_info, device)
    positions = {r["id"]: i for i, r in enumerate(plan["positives"])}
    output = {}
    for domain, cases in plan["evaluation_variants"].items():
        limit = native.CAPS[domain]
        context = ((max(len(r["input_ids"]) for r in cases) + limit + 127) // 128) * 128
        with decoder_layer_rope():
            decoder = GateDecoder(model, context, plan["slots"])
            try:
                for at in range(0, len(cases), native.BATCH):
                    block = cases[at:at + native.BATCH]
                    where = {r["id"]: i for i, r in enumerate(block)}
                    witness = native.external.WitnessTokenizer(tok)
                    items = [(r, r["input_ids"], limit) for r in block]
                    for item, text, n, finish in decoder.generate(items, plan["stops"], witness, lambda *_: False):
                        key = item["id"]
                        tokens = list(witness.ids)
                        if len(tokens) != n:
                            raise ValueError("The native emitted token count changed")
                        start = len(item["input_ids"]) - 1
                        decisions = n + (finish == "eos")
                        g = decoder.profile[where[key], start:start + decisions].float()
                        if not torch.isfinite(g).all():
                            raise ValueError(f"Incomplete gate trajectory for {role}/{key}")
                        own = g[:, positions[item["family"]]]
                        window = own[:9 if domain == "math" else 97]
                        path_gates = (g >= 3).nonzero().tolist()
                        hit = (window >= 3).nonzero().flatten().tolist()
                        outcome = family.evaluate_text(domain, item, text, finish)
                        output[key] = {"domain": domain, "family": item["family"], "variant": item["variant"],
                                       "tokens": tokens, "finish": finish, "sampled": n, "gate_own_max_in_window": float(window.max()),
                                       "own_early_gate_indices": hit, "all_gate_indices": path_gates, "text": text, **outcome}
            finally:
                decoder.hook.remove()
        print(role, domain, len(cases), sum(output[q["id"]]["primary"] for q in cases), flush=True)
    raw = WORK / f"{role}_raw.json"
    io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "rows": output})
    slim = {k: {field: value for field, value in row.items() if field not in ("text", "tokens", "all_gate_indices")}
            for k, row in output.items()}
    io.write_json(REPORT / f"{role}_outcomes.json", {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw), "rows": slim})
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--roles", nargs="*", default=[], choices=("anchor", "relocated", "removal_control", "prompt_invariant"))
    args = parser.parse_args()
    plan = freeze()
    print("frozen prompt invariant gate", io.sha(LOCK), flush=True)
    if not args.freeze_only:
        with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.build:
                materialize(plan, device)
            for role in args.roles:
                evaluate(plan, role, device)
