"""Check the combined exact Qwen prefill and decode paths on four fixed native requests."""

import os
from pathlib import Path

import torch

from bench_qwen15b_compiled_subspace import GENERATED, parity
from bench_qwen15b_weight_parent_prefill import B1, B2, DEVICE, OUT, WORKSPACE
from bench_qwen15b_weight_parent_runtime import check_parity
from prepare_qwen15b_weight_parent_runtime import prepared_student
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_prefill_input import parent_prefill_embeddings
from drydistill.qwen_parent_residual_input_batch2_kernel import FusedBatchTwoParentInput
from drydistill.qwen_parent_residual_input_kernel import FusedSingleTokenParentInput
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_vocab_subspace_runtime import without_eos


def freeze():
    from_prefix = read(OUT / "protocol.json")
    from_b1 = read(B1 / "protocol.json")["archived_case"]
    from_b2 = read(B2 / "protocol.json")
    pairs = {f"b2_{x['name']}": x["ids"] for x in from_b2["timed_cases"]}
    mix, = [x for x in from_b2["parity_only_cases"] if x["name"] == "c4_ru_mixed"]
    full = {"b1_ru_320": [from_b1["ids"]], "b2_c4_ru_320_mixed": mix["ids"], **pairs}
    if not read(OUT / "result.json")["qualified"]:
        raise ValueError("This exact prefill candidate did not pass its own registered first-token stage")
    requests = []
    for c in from_prefix["cases"]:
        n = c["context"]
        ids = full[c["name"]]
        if [r[:n] for r in ids] != c["ids"] or any(len(r) != n + GENERATED - 1 for r in ids):
            raise ValueError("Combined replay does not reproduce the exact prior prefix and forced IDs")
        requests.append({**c, "request_ids": ids})
    sources = (Path(__file__), OUT / "protocol.json", OUT / "result.json", B1 / "protocol.json", B1 / "result.json",
               B2 / "protocol.json", B2 / "result.json", Path("src/drydistill/qwen_parent_prefill_input.py"),
               Path("src/drydistill/qwen_parent_residual_input_kernel.py"), Path("src/drydistill/qwen_parent_residual_input_batch2_kernel.py"))
    result = {"source_sha256": {str(p): sha256(p) for p in sources}, "cases": requests, "student": from_prefix["student"],
              "scope": "Fixed complete 32-step BF16 semantic parity only. Compare native student with optional host-derived prefix and "
                       "existing B1/B2 input and fused logical head, on the exact same physical artifact and CUDA policy."}
    lock = OUT / "combined_decode_protocol.json"
    if lock.exists() and read(lock) != result:
        raise ValueError("The combined exactness scope changed")
    if not lock.exists():
        save(lock, result)
    return result


def trajectory(net, prefix, forced, embedding=None):
    cache = None
    logits, ids = [], []
    for step in range(GENERATED):
        token = prefix if not step else (ids[-1] if forced is None else forced[step - 1])
        input_args = {"inputs_embeds": embedding} if step == 0 and embedding is not None else {"input_ids": token}
        out = net(**input_args, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        if (out.logits.shape != (prefix.size(0), 1, 151936) or out.logits.dtype != torch.bfloat16
                or cache.get_seq_length() != prefix.size(1) + step):
            raise ValueError("A combined trace changed output shape or occupied DynamicCache length")
        logits.append(out.logits)
        ids.append(without_eos(out.logits, net.config.eos_token_id))
    return torch.stack(logits), torch.stack(ids), cache


@torch.inference_mode()
def run():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the original deterministic workspace")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    plan = freeze()
    net = prepared_student(plan["student"], str(DEVICE))
    original_input, original_head = net.get_input_embeddings(), net.get_output_embeddings()
    single = FusedSingleTokenParentInput(original_input).eval()
    batch = FusedBatchTwoParentInput(original_input).eval()
    head = FusedParentResidualOutput(original_head, True).eval()
    logical = original_input.logical_rows.cpu().tolist()
    output = {}
    for case in plan["cases"]:
        length = case["context"]
        ids = torch.tensor(case["request_ids"], device=DEVICE)
        prefix = ids[:, :length].contiguous()
        force = ids[:, length:].T.contiguous().unsqueeze(-1)
        proof = {}
        for mode, suffix in (("forced", force), ("free", None)):
            net.set_input_embeddings(original_input)
            net.set_output_embeddings(original_head)
            reference = trajectory(net, prefix, suffix)
            embedding = parent_prefill_embeddings(original_input, prefix, case["ids"], logical)
            net.set_input_embeddings(single if prefix.size(0) == 1 else batch)
            net.set_output_embeddings(head)
            actual = trajectory(net, prefix, suffix, embedding)
            proof[mode] = parity(reference, actual)
        output[case["name"]] = proof
        print(case["name"], {k: check_parity(v) for k, v in proof.items()}, flush=True)
    passed = all(check_parity(m) for modes in output.values() for m in modes.values())
    save(OUT / "combined_decode_result.json", {"protocol_sha256": sha256(OUT / "combined_decode_protocol.json"),
                                             "passed": passed, "cases": output})


if __name__ == "__main__":
    run()
