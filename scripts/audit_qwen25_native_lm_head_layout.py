"""Compare Qwen2.5 native BF16 LM-head layout on fixed author prompts."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.ifeval_run import sha, write_json


PROMPTS = (
    "Write a function that counts the lowercase a characters in a string.",
    "A town map shows streets labeled Elm, Oak, Birch, and Ash. Sort these street names alphabetically.",
    "Explain in one sentence why a paper bookmark helps a reader pick up a book where they left off.",
    "Implement a Python function that takes a rectangular matrix of integers, returns a new list with each row reversed, and does not modify the input. Include a small example and handle the case of an empty matrix.",
    "What is twenty plus six?",
    "A museum receives five small boxes on Monday and nine more on Thursday. It puts twelve boxes in the archive. How many boxes remain outside the archive? Show the subtraction.",
    "Give three names of kitchen utensils.",
    "For a beginner learning Python, explain how the zero-based index of a list element differs from its ordinary position in a count starting at one. Illustrate the explanation with the second item in a three-item list.",
    "Complete this Python function: def middle_word(words):",
    "Summarize the purpose of a bicycle bell in one plain sentence, and then provide one safe situation in which a rider might use it.",
    "Write the number 42 in words.",
    "A library stores a basket of returned books by the entrance. Describe a simple way for a librarian to divide the books into fiction and nonfiction, record the totals on paper, and set aside any book whose category is unclear.",
)


def ranking(logits):
    return torch.argsort(logits, dim=-1, descending=True, stable=True)


def audit_call(module, hidden, native):
    stride_copy = torch.empty_strided(hidden.shape, hidden.stride(), device=hidden.device, dtype=hidden.dtype)
    variants = {
        "same_view": hidden.detach(),
        "contiguous_clone": hidden.clone(memory_format=torch.contiguous_format),
        "original_stride_copy": stride_copy.copy_(hidden),
    }
    native_order = ranking(native)
    comparisons = {}
    for name, tensor in variants.items():
        if not torch.equal(tensor, hidden):
            raise ValueError(f"Hidden values changed for {name}")
        observed = module.forward(tensor)
        delta = observed.float() - native.float()
        order = ranking(observed)
        flips = []
        for index in (order[..., 0] != native_order[..., 0]).reshape(-1).nonzero().flatten().tolist():
            native_token = int(native_order[index, 0, 0])
            observed_token = int(order[index, 0, 0])
            flips.append({"row": index, "native_token": native_token, "alternative_token": observed_token,
                          "native_scores": native[index, 0, [native_token, observed_token]].float().tolist(),
                          "alternative_scores": observed[index, 0, [native_token, observed_token]].float().tolist()})
        nonzero = delta.ne(0).sum(dim=-1)
        comparisons[name] = {
            "stride": list(tensor.stride()),
            "storage_offset": tensor.storage_offset(),
            "changed_logits": int(nonzero.sum()),
            "changed_logits_per_row": nonzero.flatten().tolist(),
            "max_abs": float(delta.abs().max()),
            "mean_abs": float(delta.abs().mean()),
            "greedy_flips": flips,
            "changed_top5_order_rows": int((order[..., :5] != native_order[..., :5]).any(-1).sum()),
            "changed_top20_order_rows": int((order[..., :20] != native_order[..., :20]).any(-1).sum()),
            "changed_full_rank_positions": int(order.ne(native_order).sum()),
        }
        if name == "contiguous_clone" and nonzero.any():
            row, _, token = [int(i) for i in torch.unravel_index(delta.abs().argmax(), delta.shape)]
            weights = module.weight[token].detach().cpu().double()
            hidden_row = hidden[row, 0].detach().cpu().double()
            comparisons[name]["largest_difference_reference"] = {
                "row": row, "token": token, "native": float(native[row, 0, token]),
                "alternative": float(observed[row, 0, token]),
                "fp64_dot_on_the_same_bf16_operands": float(hidden_row @ weights),
            }
    return {"shape": list(hidden.shape), "stride": list(hidden.stride()), "logits": native.numel(),
            "logit_dtype": str(native.dtype), "comparisons": comparisons}


@torch.inference_mode()
def run(model_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    net = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device).eval()
    if net.lm_head.weight.dtype != torch.bfloat16:
        raise ValueError("Audit requires a BF16 output layer")
    results = []
    capture = []
    handle = net.lm_head.register_forward_hook(
        lambda module, args, output: capture.append(audit_call(module, args[0], output)),
    )
    try:
        for start in range(0, len(PROMPTS), 4):
            batch = tokenizer(list(PROMPTS[start:start + 4]), padding=True, return_tensors="pt").to(device)
            mask = batch.attention_mask
            positions = mask.long().cumsum(-1) - 1
            positions.masked_fill_(mask == 0, 1)
            past = net(**batch, position_ids=positions, use_cache=True, logits_to_keep=1)
            greedy = past.logits[:, -1, :].argmax(-1, keepdim=True)
            net(input_ids=greedy, attention_mask=torch.cat([mask, torch.ones_like(greedy)], dim=1),
                position_ids=mask.sum(-1, keepdim=True), past_key_values=past.past_key_values,
                use_cache=True, logits_to_keep=1)
            prefill, decode = capture
            capture.clear()
            results.append({"prompt_indices": list(range(start, start + 4)),
                            "prompt_lengths": mask.sum(-1).tolist(), "prefill": prefill, "cached_decode": decode})
    finally:
        handle.remove()
    return {"model_path": str(model_path), "config_sha256": sha(model_path / "config.json"),
            "tokenizer_sha256": sha(model_path / "tokenizer.json"), "architecture": type(net).__name__,
            "device": str(device), "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
            "prompts": PROMPTS, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1)
    cli = parser.parse_args()
    torch.cuda.set_device(cli.gpu)
    result = run(cli.model, torch.device(f"cuda:{cli.gpu}"))
    write_json(cli.output, result)
    for record in result["results"]:
        print(record["prompt_lengths"], {key: {v: row["changed_logits"] for v, row in record[key]["comparisons"].items()}
                                        for key in ("prefill", "cached_decode")}, flush=True)
