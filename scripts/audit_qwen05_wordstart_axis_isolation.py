"""Verify independent physical input/readout placements at a common native state."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts import eval_qwen05_wordstart_input_geometry as study
from scripts.ifeval_run import sha, verify


@torch.inference_mode()
def audit(gpu):
    root = study.ROOT
    manifest = study.base.read(root / "construction.json")
    verify(study.LOCK, manifest["protocol_sha256"])
    run = study.base.read(root / "native_probe.json")
    verify(root / "construction.json", run["construction_sha256"])
    original = manifest["models"][study.NEUTRAL]
    base_path = Path(original["path"])
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    device = f"cuda:{gpu}"
    with study.parent.lease(gpu):
        model = study.load_orthogonal(base_path, device)
        token_code = model.get_input_embeddings().logical - study.EXACT
        targeted = (token_code >= 0) & (token_code < manifest["original_word_start_count"])
        archived = []
        for example in run["native_models"][study.NEUTRAL]:
            prompt = example["text"]
            x = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            state = model.model(x, use_cache=False).last_hidden_state
            archived.append((prompt, x, state, model.lm_head.unmodified_head(state)))
        del model
        results = {}
        for role in (study.CANDIDATE, study.READOUT):
            other = manifest["models"][role]
            path = Path(other["path"])
            verify(path / "wordstart_override.json", other["manifest_sha256"])
            model = study.load_orthogonal(path, device)
            details = []
            for prompt, x, original_state, original_raw in archived:
                actual_state = model.model(x, use_cache=False).last_hidden_state
                at_fixed_state = model.lm_head.unmodified_head(original_state)
                same_state = torch.equal(actual_state.view(torch.int16), original_state.view(torch.int16))
                same_head = torch.equal(at_fixed_state.view(torch.int16), original_raw.view(torch.int16))
                same_untargeted = torch.equal(at_fixed_state[..., ~targeted].view(torch.int16), original_raw[..., ~targeted].view(torch.int16))
                if not same_untargeted or (role == study.CANDIDATE and not same_head) or (role == study.READOUT and not same_state):
                    raise ValueError("A fixed-input or fixed-readout physical isolation invariant failed")
                details.append({"prompt": prompt, "actual_final_residual_identical": same_state,
                                "uncalibrated_head_at_same_frozen_state_identical": same_head,
                                "uncalibrated_untargeted_logits_at_same_frozen_state_identical": same_untargeted,
                                "final_residual_max_abs_difference": float((actual_state.float() - original_state.float()).abs().max()),
                                "changed_uncalibrated_targeted_logits_count": int((at_fixed_state[..., targeted] != original_raw[..., targeted]).sum())})
            results[role] = details
            del model
    out = root / "physical_axis_isolation.json"
    study.base.seal(out, {"construction_sha256": sha(root / "construction.json"), "native_probe_sha256": sha(root / "native_probe.json"),
                           "audit_source_sha256": sha(Path(__file__)), "no_weight_edits": True, "probes": results})
    print("Strict shared-factor input/readout physical-axis controls verified", sha(out), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    torch.set_num_threads(6)
    audit(args.gpu)
