"""Locate first divergent Qwen generation steps on registered real B2 requests."""

import argparse
from pathlib import Path

import torch
from bench_qwen15b_vocab_runtime import REPORT, plan
from compression_nll import load_checkpoint
from score_qwen15b_tied_tail import candidate, read
from transformers import GenerationConfig

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_logical_head_triton import TritonLogicalOutput


@torch.inference_mode()
def run(args):
    lock, sequences = plan(args)
    if read(args.report / "protocol.json") != lock:
        raise ValueError("Generation probe inputs differ from the registered benchmark")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    teacher = load_checkpoint(Path(lock["models"]["teacher"]), device)
    student = candidate(Path(lock["models"]["logical"]), device, "logical")
    default = student.lm_head
    optimized = TritonLogicalOutput(default)
    eos = teacher.config.eos_token_id
    cfg = GenerationConfig(max_new_tokens=32, min_new_tokens=32, pad_token_id=eos, eos_token_id=eos, do_sample=False,
                           cache_implementation="dynamic", output_scores=True, return_dict_in_generate=True)
    cases = []
    for deterministic in (False, True):
        torch.use_deterministic_algorithms(deterministic)
        for cohort, context in (("pg19", 512), ("c4", 2048)):
            prompt = torch.tensor([[eos, *ids[:context - 1]] for ids in sequences[cohort]], device=device)
            mask = torch.ones_like(prompt)
            paths = []
            for arm in ("teacher", "torch_a", "triton_a", "torch_b", "triton_b", "teacher_again"):
                student.set_output_embeddings(optimized if arm.startswith("triton") else default)
                model = teacher if arm.startswith("teacher") else student
                output = model.generate(input_ids=prompt, attention_mask=mask, generation_config=cfg)
                paths.append((arm, output.sequences[:, context:].cpu(), torch.stack(output.scores).cpu()))
            original = paths[1]
            rows = []
            for arm, ids, scores in paths:
                identifiers = []
                for example in range(ids.size(0)):
                    first = next((i for i, (a, b) in enumerate(zip(original[1][example], ids[example])) if a != b), None)
                    count = 32 if first is None else first + 1
                    a = original[2][:count, example]
                    b = scores[:count, example]
                    finite = torch.isfinite(a) & torch.isfinite(b)
                    pivot = -1 if first is None else first
                    pa, pb = a[pivot].topk(2), b[pivot].topk(2)
                    identifiers.append({"sequence": example, "first_different_generated_index": first,
                                        "different_ids": int(original[1][example].ne(ids[example]).sum()),
                                        "same_prefix_scores_identical": bool(a.equal(b)),
                                        "same_prefix_logits_max_absolute": float((a[finite] - b[finite]).abs().max()),
                                        "top2_original": {"ids": pa.indices.tolist(), "scores": pa.values.tolist()},
                                        "top2_current": {"ids": pb.indices.tolist(), "scores": pb.values.tolist()}})
                rows.append({"arm": arm, "relative_to": original[0], "sequences": identifiers})
            cases.append({"cohort": cohort, "context": context, "deterministic": deterministic, "arms": rows})
            save(args.report / "generation_diagnostic.json", {"protocol_sha256": sha256(args.report / "protocol.json"),
                 "script_sha256": sha256(__file__), "cases": cases})
            print("Qwen greedy diagnostic", cohort, context, deterministic,
                  {row["arm"]: [case["first_different_generated_index"] for case in row["sequences"]] for row in rows}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    run(parser.parse_args())
