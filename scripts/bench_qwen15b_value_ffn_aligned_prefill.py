"""Find whether padded physical GEMM shapes reduce Qwen's captured first-token latency."""

import argparse
import fcntl
import itertools
import os
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from hashlib import sha256 as digest
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.qwen_compact_value_decode_graph import CompactValueDecodeGraphs
from drydistill.qwen_gqa_value import CompactBiasedValues
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
from drydistill.value_compact import CompactOutput
from scripts import bench_qwen15b_value_ffn_capacity_runtime as runtime
from scripts.bench_qwen15b_value_ffn_matched_prefill import NativeTeacherInputs
from scripts.bench_qwen15b_value_ffn_prefill_graph import FixedPrefillReplay

REPORT = runtime.REPORT / "aligned_prefill"
ROLES = ("teacher_a", "teacher_b", "student_native", "ffn_aligned", "value_aligned", "screened")
ALIGNMENT = 128


class AlignedTrunkWeights:
    """Use one stream-local BF16 scratch allocation for all padded projection weights."""

    def __init__(self, model):
        self.entries = {}
        for i, layer in enumerate(model.model.layers):
            for name in ("gate_proj", "up_proj", "down_proj"):
                module = getattr(layer.mlp, name)
                column_axis = name == "down_proj"
                self.register(f"{i}.{name}", module, "ffn", column_axis)
            attn = layer.self_attn
            if isinstance(attn.v_proj, CompactBiasedValues):
                if not isinstance(attn.o_proj, CompactOutput):
                    raise ValueError("Compact values have no corresponding output layout")
                self.register(f"{i}.v_proj", attn.v_proj, "value", False)
                self.register(f"{i}.o_proj", attn.o_proj, "value", True)
        first = next(iter(self.entries.values()))[0].weight
        if any(m.weight.dtype != torch.bfloat16 or m.weight.device != first.device for m, *_ in self.entries.values()):
            raise ValueError("Only colocated native BF16 projections use the common scratch")
        self.scratch = first.new_empty(max(a*b for _, _, (a, b), _ in self.entries.values()))

    def register(self, name, module, family, columns):
        rows, inner = module.weight.shape
        a, b = (rows, (inner + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT) if columns else (
            (rows + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT, inner)
        if (rows, inner) != (a, b):
            self.entries[name] = module, family, (a, b), columns

    def apply(self, name, hidden):
        module, family, (a, b), columns = self.entries[name]
        nr, nc = module.weight.shape
        matrix = self.scratch[:a*b].view(a, b)
        matrix[:nr, :nc].copy_(module.weight)
        if columns:
            matrix[:, nc:].zero_()
            if family == "value":
                hidden = hidden.index_select(-1, module.keep)
            return F.linear(F.pad(hidden, (0, b - nc)), matrix, module.bias)
        matrix[nr:].zero_()
        bias = None if module.bias is None else F.pad(module.bias, (0, a - nr))
        padded = F.linear(hidden, matrix, bias)[..., :nr]
        if family == "ffn":
            return padded
        return padded.new_zeros((*padded.shape[:-1], module.full_width)).index_copy_(-1, module.keep, padded)

    @contextmanager
    def active(self, names):
        with ExitStack() as stack:
            for name in names:
                module = self.entries[name][0]
                stack.enter_context(patch.object(module, "forward", partial(self.apply, name)))
            yield


def freeze(device):
    original = runtime.REPORT / "protocol.json"
    rehearsal = runtime.REPORT / "matched_teacher_prefill/result.json"
    pinned = runtime.read(original)
    if not all(r["wall_ms"]["teacher_AA_qualified"] for r in runtime.read(rehearsal)["requests"].values()):
        raise ValueError("Need the earlier stable matched-teacher proof")
    source = Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl")
    tokenizer = Tokenizer.from_file(str(Path(pinned["candidate"]["experimental_model_directory"]) / "tokenizer.json"))
    banned = {str(d) for case in pinned["cases"] for d in case["documents"]}
    ordered = sorted(read_jsonl(source), key=lambda r: digest(f"drydistill-qwen-pad-preflight-s1/{r['id']}".encode()).digest())
    screening = []
    for row in ordered:
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if row["id"] not in banned and len(tokens) >= 1024:
            screening.append({"id": row["id"], "ids": tokens[:1024]})
            banned.add(row["id"])
        if len(screening) == 4:
            break
    if len(screening) != 4:
        raise ValueError("Expected four separate fully independent original-text shape probes")
    boot, = runtime.placements_snapshot([device])
    if boot["used_mib"] >= 2048 or boot["gpu_util_pct"] > 5:
        raise ValueError("Use a low-load GPU before freezing timing evidence")
    sources = (Path(__file__), original, rehearsal, source, Path("scripts/bench_qwen15b_value_ffn_prefill_graph.py"))
    plan = {"device": str(device), "gpu_before": boot, "teacher": pinned["teacher"], "candidate": pinned["candidate"],
            "cases": pinned["cases"], "screening_fixtures": screening, "alignment": ALIGNMENT,
            "ordered_roles": [[ROLES[(i + shift) % 6] for i in (0, 1, 5, 2, 4, 3)] for shift in range(6)] * 2,
            "sha256": {str(p): sha256(p) for p in sources},
            "method": "Compare complete FFN padding, compact V/O padding, or the per-shape subset surviving two "
                      "strict local BF16 probes. Same physical checkpoint. 128-grid scratch uses the original weights "
                      "and is copied/zeroed in its GPU capture. Predict first ID as part of real-host delivery. "
                      "Report numerical stress separately. For any new candidate claiming same output, require "
                      "bitwise full BF16 logits, true ID and native K/V over all 32 greedy steps on each original "
                      "held deployment fixture. Equal matched teacher A/A controls and identical prefill graphs for all arms."}
    REPORT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists():
        raise FileExistsError(lock)
    save(lock, plan)
    return plan


def screen(model, workspace, vocab, docs, original, device):
    b, length = len(original["ids"]), original["context"]
    stats = {name: [] for name in workspace.entries}

    def hook(name, _module, inputs, expected):
        computed = workspace.apply(name, inputs[0])
        stats[name].append(int((expected.view(torch.int16) != computed.view(torch.int16)).sum()))

    with ExitStack() as stack:
        for name, (module, *_) in workspace.entries.items():
            stack.callback(module.register_forward_hook(partial(hook, name)).remove)
        for i in range(2):
            host = [row["ids"][:length] for row in docs[i*b:(i+1)*b]]
            embeds = vocab.original.prefill(torch.tensor(host, device=device), host, vocab.dispatch.logical_rows)
            model.model(inputs_embeds=embeds, use_cache=True)
    good = [key for key, trials in stats.items() if len(trials) == 2 and not any(trials)]
    return good, stats


def measure(graph, vocab, ids, case):
    torch.cuda.synchronize(ids.device)
    started = monotonic()
    with graph.active():
        embeds = vocab.original.prefill(ids, case["ids"], vocab.dispatch.logical_rows)
        output = graph.model(inputs_embeds=embeds, past_key_values=None, use_cache=True, logits_to_keep=1)
        first = output.logits[:, -1].argmax(-1).tolist()
    return {"ms": 1000*(monotonic()-started), "first": first}


def summary(rows):
    draws = np.random.default_rng(20261222).integers(len(rows), size=(10000, len(rows)))
    arms = {k: np.asarray([row["arms"][k]["ms"] for row in rows]) for k in ROLES}
    base = (arms["teacher_a"] + arms["teacher_b"]) / 2

    def paired(a, b):
        ratio = 100 * (a/b - 1)
        return {"median_pct": float(np.median(ratio)),
                "ci95_pct": np.quantile(np.median(ratio[draws], axis=1), [0.025, 0.975]).tolist()}

    return {"median_ms": {k: float(np.median(d)) for k, d in arms.items()},
            "teacher_aa": paired(arms["teacher_a"], arms["teacher_b"]),
            "vs_teacher": {n: paired(arms[n], base) for n in ROLES[2:]},
            "vs_native_student": {n: paired(arms[n], arms["student_native"]) for n in ROLES[3:]}}


@torch.inference_mode()
def run(device):
    plan = freeze(device)
    runtime.setup(device)
    checkpoint = Path(plan["teacher"]["path"])
    for name, value in plan["teacher"]["sha256"].items():
        runtime.verify(checkpoint / name, value)
    teacher = runtime.load_checkpoint(checkpoint, device)
    hybrid = load_qwen_rank128_compact_value(plan["candidate"]["experimental_model_directory"], str(device))
    source, vocab = NativeTeacherInputs(teacher), runtime.FastVocabulary(hybrid)
    variants, results = AlignedTrunkWeights(hybrid), {}
    for case in plan["cases"]:
        ids = torch.tensor(case["ids"], device=device)
        local, deltas = screen(hybrid, variants, vocab, plan["screening_fixtures"], case, device)
        selections = {"student_native": [], "screened": local}
        selections.update({f"{family}_aligned": [key for key, row in variants.entries.items() if row[1] == family]
                           for family in ("ffn", "value")})
        captured = {"teacher_a": FixedPrefillReplay(teacher, source.embedding(ids))}
        captured["teacher_b"] = captured["teacher_a"]
        initial = torch.cuda.memory_allocated(device)
        backup = vocab.original.prefill(ids, case["ids"], vocab.dispatch.logical_rows)
        work = {}
        for role, keys in selections.items():
            previous = torch.cuda.memory_allocated(device)
            with variants.active(keys):
                captured[role] = FixedPrefillReplay(hybrid, backup)
            work[role] = torch.cuda.memory_allocated(device) - previous
        decode = CompactValueDecodeGraphs(hybrid, len(ids))
        proof = {}
        with vocab.active(), decode.active():
            with captured["student_native"].active():
                _, golden = runtime.stream(hybrid, ids, case, vocab, audit=True)
            for role in ROLES[3:]:
                with captured[role].active():
                    _, actual = runtime.stream(hybrid, ids, case, vocab, audit=True)
                proof[role] = runtime.parity(golden, actual)
                del actual
            del golden
            eager = {role: measure(graph, source if role.startswith("teacher") else vocab, ids, case)
                     for role, graph in captured.items()}
            rows = []
            for order in plan["ordered_roles"]:
                out = {role: measure(captured[role], source if role.startswith("teacher") else vocab, ids, case)
                       for role in order}
                if any(value["first"] != eager[role]["first"] for role, value in out.items()):
                    raise ValueError("First greedy result changed during repeated same-shape timing")
                rows.append({"order": order, "arms": out})
        name = case["name"]
        save(REPORT / f"{name}_details.json", {"local_bit_differences": deltas, "selected_names": selections,
             "runtime_control_bytes": initial, "incremental_prefill_graph_bytes": work, "audits": proof, "rounds": rows})
        results[name] = {"measured": summary(rows), "exact": {role: runtime.check_parity(row) for role, row in proof.items()},
                         "number_of_aligned_modules": {key: len(row) for key, row in selections.items()}}
        print(name, results[name], flush=True)
        save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "requests": results,
                                     "shared_weight_scratch_bytes": variants.scratch.numel()*variants.scratch.element_size()})
        del captured, decode, backup
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))
