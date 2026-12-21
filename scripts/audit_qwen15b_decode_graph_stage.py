"""Locate the earliest byte difference in the original exact-decode capture probe."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from bench_qwen15b_compiled_subspace import REPORT, freeze, parity, read
from compression_nll import load_checkpoint

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_vocab_subspace import restore_subspace_vocabulary
from drydistill.qwen_vocab_subspace_runtime import LastOnlySubspaceOutput, SingleTokenSubspaceInput, cache_tensors


def register(model, sink):
    contexts = ExitStack()

    def value_hook(key, incoming=False):
        def hook(_module, args, result=None):
            actual = args[0] if incoming else result
            if isinstance(actual, tuple):
                sink[key] = tuple(v.clone() for v in actual if isinstance(v, torch.Tensor))
            else:
                sink[key] = (actual.clone(),)
        return hook

    contexts.callback(model.get_input_embeddings().register_forward_hook(value_hook("embed")).remove)
    contexts.callback(model.model.rotary_emb.register_forward_hook(value_hook("rotary")).remove)
    for i, layer in enumerate(model.model.layers[:2], 1):
        paths = {
            "input_norm": layer.input_layernorm,
            "q": layer.self_attn.q_proj, "k": layer.self_attn.k_proj, "v": layer.self_attn.v_proj,
            "attention_output_linear_input": layer.self_attn.o_proj,
            "attention_output": layer.self_attn.o_proj,
            "post_attention_norm": layer.post_attention_layernorm,
            "mlp_gate": layer.mlp.gate_proj, "mlp_up": layer.mlp.up_proj, "mlp_down": layer.mlp.down_proj,
            "layer_output": layer,
        }
        for name, module in paths.items():
            incoming = name == "attention_output_linear_input"
            attach = module.register_forward_pre_hook if incoming else module.register_forward_hook
            contexts.callback(attach(value_hook(f"layer_{i}.{name}", incoming)).remove)
    return contexts


def compare(a, b):
    output = {}
    for name in a:
        if len(a[name]) != len(b[name]) or any(x.size() != y.size() for x,y in zip(a[name], b[name], strict=True)):
            raise ValueError("Native and captured instrumented tensors must preserve original shapes")
        rows = []
        for left, right in zip(a[name], b[name], strict=True):
            d = left.float() - right.float()
            rows.append({"shape": list(left.shape), "exact_storage_values": bool(left.view(torch.int16).equal(right.view(torch.int16))),
                         "max": float(d.abs().max()), "relative_l2": float(d.norm() / left.float().norm().clamp_min(1e-20))})
        output[name] = rows
    return output


@torch.inference_mode()
def main(args, plan, tokens):
    model = restore_subspace_vocabulary(load_checkpoint(Path(plan["final_subspace"]), args.device), plan["final_subspace"])
    model.set_input_embeddings(SingleTokenSubspaceInput(model.get_input_embeddings()))
    model.set_output_embeddings(LastOnlySubspaceOutput(model.lm_head))
    callbacks = []
    for code, n in (("en", 64), ("ru", 320)):
        words = tokens[code]
        prompt = torch.tensor([words[:n]], device=args.device)
        forced = torch.tensor([[words[n]]], device=args.device)
        a, b = {}, {}
        source = model(input_ids=prompt, use_cache=True, logits_to_keep=1).past_key_values
        dest = model(input_ids=prompt, use_cache=True, logits_to_keep=1).past_key_values
        seed = cache_tensors(dest)
        with register(model, a):
            native = model(input_ids=forced, past_key_values=source, use_cache=True, logits_to_keep=1)
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=args.device)
        side.wait_stream(torch.cuda.current_stream(args.device))
        with register(model, b):
            with torch.cuda.graph(graph, stream=side):
                captured = model(input_ids=forced, past_key_values=dest, use_cache=True, logits_to_keep=1)
        prefix = model(input_ids=prompt, use_cache=True, logits_to_keep=1).past_key_values
        for first, second in zip(seed, cache_tensors(prefix), strict=True):
            for u, v in zip(first, second, strict=True):
                if not u.view(torch.int16).equal(v.view(torch.int16)):
                    raise ValueError("The original cached prefix already differed")
                u.copy_(v)
        graph.replay()
        result = compare(a, b)
        output = parity((native.logits.unsqueeze(0), native.logits.argmax(-1), native.past_key_values),
                        (captured.logits.unsqueeze(0), captured.logits.argmax(-1), captured.past_key_values))
        different = [name for name in result if not all(r["exact_storage_values"] for r in result[name])]
        callbacks.append({"language": code, "context": n, "earliest_difference": different[0] if different else None,
                          "stages": result, "full": output})
        print(code, n, different[:3], output["maximum_absolute_difference"], flush=True)
    save(args.report / "results.json", {"frozen_protocol_sha256": sha256(args.report / "protocol.json"), "cases": callbacks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT / "decode_stage_audit")
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    args = parser.parse_args()
    plan, sequences = freeze(args)
    if plan != read(REPORT / "protocol.json"):
        raise ValueError("The failed exactness case must remain fixed")
    args.report.mkdir(parents=True, exist_ok=True)
    record = {"parent_protocol_sha256": sha256(REPORT / "protocol.json"), "audit_shapes": [[1, 64], [1, 320]],
              "timed": False, "code_sha256": sha256(__file__)}
    path = args.report / "protocol.json"
    if path.exists() and read(path) != record:
        raise ValueError("Changed the fixed single-step audit")
    if not path.exists():
        save(path, record)
    torch.use_deterministic_algorithms(True)
    main(args, plan, sequences)
