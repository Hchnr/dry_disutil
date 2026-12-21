"""Load the physical cross-tokenizer and Qwen VisibleBPE exports from disk."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from drydistill.bpe_visibility import VisibleBPE
from scripts import eval_qwen05_smollm2_tokenizer_mapping as trial
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify


def load_visible_qwen(path):
    graph = trial.read(path / "merge_graph.json")
    original = Tokenizer.from_file(str(path / "merge_graph.json"))
    ids = trial.read(path / "visibility.json")["student_to_graph_ids"]
    vocab = graph["model"]["vocab"]
    graph["model"]["vocab"] = vocab | {q["content"]: q["id"] for q in graph["added_tokens"]}
    if graph["post_processor"]["type"] != "ByteLevel":
        raise ValueError("Unexpected original Qwen offsets post-processor")
    graph["post_processor"] = None
    return VisibleBPE(graph, ids), original


@torch.inference_mode()
def run(gpu):
    text = "The two sides agree. 中文句子。"
    source = trial.ROOT
    results = trial.read(source / "artifacts.json")
    verify(trial.LOCK, results["plan_sha256"])
    actual, device = {}, f"cuda:{gpu}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        for role in ("smol_mean", "qwen_visible"):
            ref = results["models"][role]
            path = Path(ref["path"])
            verify(path / "model.safetensors", ref["model_sha256"])
            if role == "smol_mean":
                verify(path / "tokenizer.json", ref["tokenizer_file_sha256"])
                tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
                ids = tok(text, add_special_tokens=False).input_ids
                expected = Tokenizer.from_file(str(path / "tokenizer.json")).encode(text, add_special_tokens=False).ids
                if ids != expected:
                    raise ValueError("Normal Smol tokenizer entry changed input coordinates")
                decoded = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            else:
                verify(path / "merge_graph.json", ref["tokenizer_file_sha256"])
                tok, teacher_tok = load_visible_qwen(path)
                ids = tok.encode(text, add_special_tokens=False).ids
                expected = teacher_tok.encode(text, add_special_tokens=False).ids
                if tok.graph_ids(text) != expected or (path / "tokenizer.json").exists():
                    raise ValueError("VisibleBPE must retain original Qwen encoding and expose the saved visible IDs")
                decoded = tok.decode(ids, skip_special_tokens=False)
            if decoded != text:
                raise ValueError("Loaded tokenizer did not reconstruct the synthetic probe exactly")
            net = load_checkpoint(path, device)
            a, b = net.get_input_embeddings().weight, net.get_output_embeddings().weight
            if a is not b or a.data_ptr() != b.data_ptr() or sum(w.numel() for w in net.parameters()) != ref["parameters"]:
                raise ValueError("Stock Qwen runtime did not restore the tied model")
            verify(trial.SOURCE / "model.safetensors", results["models"]["qwen_teacher"]["model_sha256"])
            checks = ("model.layers.0.self_attn.q_proj.weight", "model.layers.12.mlp.down_proj.weight", "model.norm.weight")
            with safe_open(trial.SOURCE / "model.safetensors", framework="pt") as teacher:
                live = dict(net.named_parameters())
                if any(not torch.equal(live[k].cpu().view(torch.int16), teacher.get_tensor(k).view(torch.int16)) for k in checks):
                    raise ValueError("Spot-checked restored body weights differ from original Qwen")
                original_end = teacher.get_slice(trial.EMBED)[151643:151644]
                if not torch.equal(a[ref["boundary_id"]:ref["boundary_id"]+1].cpu().view(torch.int16),
                                   original_end.view(torch.int16)):
                    raise ValueError("The document boundary row changed in the persisted export")
            tokens = torch.tensor([[ref["boundary_id"], *ids]], device=device)
            full = net(tokens, use_cache=False).logits
            prefix = net(tokens[:, :-1], use_cache=True)
            cached = net(tokens[:, -1:], use_cache=True, past_key_values=prefix.past_key_values).logits
            difference = float((full[:, -1:] - cached).float().abs().max())
            if (tuple(full.shape) != (1, tokens.shape[1], 49152) or not bool(torch.isfinite(full).all())
                    or not bool(torch.isfinite(cached).all()) or not torch.equal(full[:, -1:].argmax(-1), cached.argmax(-1))):
                raise ValueError("Normal Qwen cached decode failed shape or top-ID parity on the probe")
            actual[role] = {"model_sha256": ref["model_sha256"], "body_bitwise_restored_spot_checks": list(checks),
                            "boundary_id": ref["boundary_id"], "ids": ids, "decoded_text": decoded,
                            "base_graph_or_rust_ids": expected, "logit_shape": list(full.shape),
                            "native_cached_argmax": int(cached.argmax(-1).item()), "cached_absolute_max_logit_delta": difference,
                            "runtime_sharing_same_parameter": True}
            if role == "qwen_visible":
                actual[role]["saved_visibility_sha256"] = sha(path / "visibility.json")
            del net
            torch.cuda.empty_cache()
    trial.seal(source / "independent_reload.json", {"artifacts_sha256": sha(source / "artifacts.json"),
                "scored_corpus_items": 0, "synthetic_probe": text, "models": actual})
    print("independent physical reload", sha(source / "independent_reload.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=5)
    arg = p.parse_args()
    torch.set_num_threads(4)
    run(arg.gpu)
