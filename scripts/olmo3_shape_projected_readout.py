"""Capture exact native B1/B8 head inputs and project an edit off their differences."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import save_file

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import fit_olmo3_prefix_posterior_readout as teacher
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts.ifeval_run import sha, verify, write_json

REPORT = exp.prior.REPORT / "shape_projected_readout"
WORK = exp.prior.WORK / "shape_projected_readout"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "construction.json"
SHAPES = (1, 8)
ROLES = ("paired", "projected")
LABELS = {role: f"shape_{role}" for role in ROLES}
RANK_TOL = 1e-9
MODEL_NAMES = {role: f"shape_invariant_{role}_readout" for role in ROLES}
READ = exp.prior.read


class LogitTapDecoder(Decoder):
    def _step(self):
        return self.forward(self.token, self.slots, self.position)

    def tape_step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        return self.output


def freeze():
    source = exp.freeze()
    recipe = teacher.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    paths = [Path(__file__), exp.LOCK, exp.CASES, teacher.LOCK, teacher.OUT, Path(teacher.__file__),
             Path(exp.__file__), Path(exp.physical.__file__), Path("src/drydistill/olmo_decode.py")]
    cases = READ(exp.CASES)
    archive_role = READ(teacher.OUT)
    p = {"pins": {str(f): sha(f) for f in paths}, "base": source["sources"]["mixed"],
         "parameters": source["parameters"], "model_shapes": list(SHAPES), "roles": list(ROLES),
         "prior_posterior": archive_role["artifacts"]["posterior"],
         "prior_squared_dose": archive_role["physical_fit"]["posterior"]["squared_dose"],
         "unsupported_alias_ids": recipe["unsupported_alias_ids"], "rank_relative_tolerance": RANK_TOL,
         "histories": len(cases), "positions_per_tape": sum(
             len(x["input_ids"]) + len(x["actions"]) for x in cases),
         "fit_prompt_paths": sum(c["cohort"] == "fit" for c in cases),
         "scope": "Reuse frozen exposed fit and monitor token histories and original prefix-posterior "
                  "teacher distributions. Record the complete native model at identical steps under "
                  "fixed B1 and B8 autoregressive graphs. Fit two equal-dose readout-only writebacks from "
                  "a shared averaged-student logit target and average hidden state. Project the second "
                  "arm from the span of observed B8-minus-B1 fit hidden differences. Keep all monitor, "
                  "archived held and unseen task outcomes out of the fit, and test previously unused "
                  "batch shape B4 separately. Real BF16 rounding is checked after physical export."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def captures(batch):
    return WORK / f"native_b{batch}.safetensors", REPORT / f"native_b{batch}.json"


def cohorts(cases, batch):
    for domain in exp.DOMAIN_NAMES:
        for split in ("fit", "monitor"):
            match = [q for q in cases if q["cohort"] == split and q["domain"] == domain]
            for pos in range(0, len(match), batch):
                yield match[pos:pos + batch]


@torch.inference_mode()
def capture(p, batch, gpu):
    path, receipt = captures(batch)
    if receipt.exists():
        old = READ(receipt)
        verify(LOCK, old["protocol_sha256"])
        verify(path, old["tape_sha256"])
        return
    root = Path(p["base"]["path"])
    for name, expected in p["base"]["shards"].items():
        verify(root / name, expected)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    data = {}
    verification = {"before_head_rescore_calls": 0, "bitwise_mismatched_logits": 0, "max_rescore_abs_error": 0.0}
    cases = READ(exp.CASES)
    captured = []

    def tap(_, args):
        captured.append(args[0])

    with ExitStack() as stack:
        lease = stack.enter_context((WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        model = exp.prior.common.load_model(root, device)
        if sum(t.numel() for t in model.parameters()) != p["parameters"]:
            raise ValueError("Student is physically different from the frozen checkpoint")
        stack.callback(model.lm_head.register_forward_pre_hook(tap).remove)
        with decoder_layer_rope():
            d = LogitTapDecoder(model, batch=batch, context=exp.MAX_CONTEXT)
        graph_hidden = captured[-1]
        captured.clear()

        def verify_rescore(h, logits):
            actual = torch.nn.functional.linear(h, model.lm_head.weight)
            delta = (actual.float() - logits.float()).abs()
            verification["before_head_rescore_calls"] += 1
            verification["bitwise_mismatched_logits"] += int((actual.view(torch.int16) != logits.view(torch.int16)).sum())
            verification["max_rescore_abs_error"] = max(verification["max_rescore_abs_error"], float(delta.max()))

        group_count = 0
        for group in cohorts(cases, batch):
            selections = [set(teacher.kept_positions(1 + len(q["actions"]), "cpu").tolist()) for q in group]
            logits_per_path = [[] for q in group]
            hidden_per_path = [[] for q in group]
            prompts = [q["input_ids"] for q in group]
            lengths = [len(row) for row in prompts]
            first = d.prefill(prompts, list(range(len(group))))
            state = captured.pop()
            verify_rescore(state, first)
            hidden0, logits0 = state.cpu(), first.cpu()
            for i in range(len(group)):
                logits_per_path[i].append(logits0[i])
                hidden_per_path[i].append(hidden0[i])
            paths = [q["actions"] for q in group]
            for j in range(max(map(len, paths))):
                tokens = [path[j] if j < len(path) else 0 for path in paths]
                positions = [size + j if j < len(path) else 0 for size, path in zip(lengths, paths, strict=True)]
                logits = d.tape_step(tokens + [0] * (batch - len(group)), positions + [0] * (batch - len(group)))
                if j == 0:
                    verify_rescore(graph_hidden, logits)
                selected = [i for i, positions in enumerate(selections) if j + 1 in positions]
                if selected:
                    h = graph_hidden[selected].cpu()
                    z = logits[selected].cpu()
                    for i, h_i, z_i in zip(selected, h, z, strict=True):
                        hidden_per_path[i].append(h_i)
                        logits_per_path[i].append(z_i)
            for q, ix, h, z in zip(group, selections, hidden_per_path, logits_per_path, strict=True):
                if len(h) != len(ix) or len(h) != len(z):
                    raise ValueError("Capture skipped a prescribed native step")
                key = q["path_id"]
                data[key + ".hidden"] = torch.stack(h)
                data[key + ".logits"] = torch.stack(z)
            group_count += 1
            print("native shape", batch, "captured group", group_count, "paths", len(data) // 2, flush=True)
    stage = path.with_suffix(".staged.safetensors")
    save_file(data, stage)
    stage.rename(path)
    write_json(receipt, {"protocol_sha256": sha(LOCK), "batch": batch, "tape_sha256": sha(path),
                         "groups": group_count, "captured_path_count": len(data) // 2, "verification": verification})
    print("native tape saved", batch, verification, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, choices=SHAPES)
    cli.add_argument("--gpu", type=int)
    a = cli.parse_args()
    p = freeze()
    if a.batch is not None:
        if a.gpu is None:
            cli.error("--gpu is required when capturing")
        capture(p, a.batch, a.gpu)
