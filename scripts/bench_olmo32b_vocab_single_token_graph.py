"""Replay the real 32B four-anchor embedding codec at a fixed one-token decode shape."""

import argparse
import fcntl
import random
import statistics
from pathlib import Path
from time import perf_counter_ns

import olmo32b_vocab_multi_anchors as multi
import torch
from open_olmo32b_vocab_branch import MANIFEST
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

work, shared, base = multi.work, multi.shared, multi.base
REPORT = multi.REPORT / "single_token_codec_graph"
CORPUS = work.REPORT / "global_c4_anchor_confirmation" / "protocol.json"
STEPS, ROUNDS = 256, 12


def branchless_one_token(codec, ids):
    if ids.numel() != 1:
        raise ValueError("The fixed CUDA graph accepts exactly one token")
    rows = codec.logical_rows[ids.flatten()]
    edge = codec.weight.shape[0]
    exact = F.embedding(rows.clamp_max(edge - 1), codec.weight)
    tail = (rows - edge).clamp(0, codec.coefficients.shape[0] - 1)
    coefficients = codec.coefficients[tail]
    count = codec.extra.shape[-1]
    residual = F.linear(coefficients[:, :-count], codec.basis.T).float()
    first = F.embedding(codec.parents[tail], codec.weight).float() * codec.gain[tail, None].float()
    rest = (F.embedding(codec.extra[tail], codec.weight).float() * coefficients[:, -count:, None].float()).sum(dim=1)
    approximation = (residual + first + rest).to(exact.dtype)
    return torch.where(rows[:, None] >= edge, approximation, exact).reshape(*ids.shape, exact.shape[-1])


def load_codec(device):
    manifest = base.read(multi.OUT / MANIFEST)
    names = ("embedding_common.safetensors", "embedding_coefficients.safetensors", "embedding_indices.safetensors")
    for name in names:
        if shared.sha256(multi.OUT / name) != manifest["files"][name]:
            raise ValueError("The real four-anchor checkpoint changed")
    common, coef, indices = (load_file(multi.OUT / name, device=str(device)) for name in names)
    exact, basis, gain = (nn.Parameter(common[work.PREFIX + key], requires_grad=False)
                          for key in ("weight", "basis", "gain"))
    codec = multi.MultiInput(exact, basis, nn.Parameter(coef[work.PREFIX + "coefficients"], requires_grad=False),
                             indices["layout"].long(), indices["parents"], gain, indices["extra"])
    return manifest, codec


def verify(ids, sample, eager, static, captured):
    for i in range(len(sample)):
        ids.copy_(sample[i:i + 1])
        reference = eager()
        expected = reference.view(torch.int16)
        if not expected.equal(static().view(torch.int16)) or not expected.equal(captured().view(torch.int16)):
            raise ValueError(f"Non-bitwise BF16 embedding output at token {int(sample[i])}")


def replay_window(ids, sequence, call):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(ids.device)
    start = perf_counter_ns()
    begin.record()
    for i in range(len(sequence)):
        ids.copy_(sequence[i:i + 1])
        call()
    end.record()
    end.synchronize()
    return {"request_us_per_token": (perf_counter_ns() - start) / len(sequence) / 1000,
            "cuda_elapsed_us_per_token": begin.elapsed_time(end) * 1000 / len(sequence)}


@torch.inference_mode()
def run(device):
    manifest, codec = load_codec(device)
    corpus = base.read(CORPUS)["fresh"]["records"]
    ids = torch.zeros(1, dtype=torch.long, device=device)

    def eager():
        return codec(ids)

    def static():
        return branchless_one_token(codec, ids)

    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(8):
            static()
    torch.cuda.current_stream(device).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        saved = static()

    def captured():
        graph.replay()
        return saved

    prng = random.Random(13230)
    compressed = sorted(manifest["tail_ids"])
    tail_ids = set(compressed)
    intact = sorted(set(range(manifest["vocab_size"])) - tail_ids)
    test_ids = prng.sample(intact, 512) + prng.sample(compressed, 512)
    verify(ids, torch.tensor(test_ids, device=device), eager, static, captured)
    realistic = [r["ids"][64:128] for r in corpus[:4]]
    forced = list(zip(prng.sample(intact, STEPS // 2), prng.sample(compressed, STEPS // 2), strict=True))
    schedules = {"C4_ordinary": [x for chunk in realistic for x in chunk],
                 "half_real_tail": [x for pair in forced for x in pair]}
    arms = {"baseline_eager": eager, "fixed_shape_eager": static, "fixed_shape_graph": captured}
    measurements = {}
    for name, schedule in schedules.items():
        token_batch = torch.tensor(schedule, device=device)
        rows = {role: [] for role in arms}
        for _ in range(ROUNDS):
            order = list(arms)
            prng.shuffle(order)
            for role in order:
                rows[role].append(replay_window(ids, token_batch, arms[role]))
        medians = {role: {k: statistics.median([d[k] for d in runs]) for k in runs[0]}
                   for role, runs in rows.items()}
        measurements[name] = {"tokens": len(schedule), "tail_inputs": sum(x in tail_ids for x in schedule),
                              "rounds": rows, "median": medians}
    result = {"gpu": torch.cuda.get_device_name(device), "bitwise_verified_exact_rows": 512,
              "bitwise_verified_tail_rows": 512, "checkpoint_manifest_sha256": shared.sha256(multi.OUT / MANIFEST),
              "code_sha256": shared.sha256(Path(__file__)), "timing_corpus_sha256": shared.sha256(CORPUS),
              "scope": "Only the actual embedding codec. No full-model decode or cache timing is claimed.",
              "measurements": measurements}
    shared.save(REPORT / "result.json", result)
    print({name: detail["median"] for name, detail in measurements.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    device = torch.device(args.device)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (base.ROOT.parent / f"cuda{device.index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        run(device)
