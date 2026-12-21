"""Check already-delivered mixed B1/B2 input rows on the real released model."""

from pathlib import Path

import torch

import bench_qwen15b_input_complement_release as release
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import load_qwen_input_complement
from drydistill.qwen_streaming_input import DeliveredQwenInput
from score_qwen15b_vocab_subspace import read

REPORT = release.REPORT / "actual_streaming"


@torch.inference_mode()
def run():
    torch.set_num_threads(8)
    release.configure()
    plan = read(REPORT / "protocol.json")
    model = load_qwen_input_complement(Path(plan["student_directory"]), str(release.DEVICE))
    vocab = model.get_input_embeddings()
    router = DeliveredQwenInput(vocab)
    tokens = list(dict.fromkeys(x for c in plan["cases"] for row in c["ids"] for x in row))
    examples = {"exact": [x for x in tokens if router.logical_rows[x] < router.exact][:2],
                "approx": [x for x in tokens if router.logical_rows[x] >= router.exact][:2]}
    if any(len(v) != 2 for v in examples.values()):
        raise ValueError("The frozen actual prefixes do not include enough examples of both routes")
    exact0, exact1 = examples["exact"]
    near0, near1 = examples["approx"]
    groups = (("B1_exact", [exact0]), ("B1_near", [near0]), ("B2_exact_exact", [exact0, exact1]),
              ("B2_near_near", [near0, near1]), ("B2_exact_near", [exact0, near0]), ("B2_near_exact", [near0, exact0]))
    result = {}
    for scope, ids in groups:
        token = torch.tensor(ids, device=release.DEVICE)[:, None]
        delivered = token.flatten().tolist()
        reference = vocab(token)
        test = router(token, delivered)
        result[scope] = {"actual_ids": delivered, "bf16_elements": reference.numel(),
                         "bitwise": reference.view(torch.int16).equal(test.view(torch.int16))}
    if not all(got["bitwise"] for got in result.values()):
        raise ValueError("A real mixed already-delivered input pair changed BF16 embeddings")
    save(REPORT / "real_input_cases.json", {"source_sha256": sha256(Path(__file__)),
                                         "stream_protocol_sha256": sha256(REPORT / "protocol.json"), "cases": result})
    print(result, flush=True)


if __name__ == "__main__":
    run()
