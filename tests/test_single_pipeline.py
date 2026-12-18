"""End-to-end checks that need neither a downloaded model nor a corpus."""

import hashlib

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from drydistill.single_export import calibrated_students, common_state, dry_students, load_plans, partial
from drydistill.single_probe import capture


@torch.inference_mode()
def test_tiny_qwen_export_reload_calibration_and_partial(tmp_path):
    cfg = {
        "main_width": 24,
        "short_widths": [28, 20],
        "seed": 17,
        "near": 4,
        "random": 2,
        "order": 12,
        "lila": {"rank": 3, "iterations": 4},
        "fold_iterations": 3,
        "calibration": [2, 4],
        "sequence_length": 16,
        "ridge_relative": 0.01,
        "partial_layers": [[1], [1, 2]],
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = AutoModelForCausalLM.from_config(
            Qwen2Config(
                vocab_size=128,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=1,
                tie_word_embeddings=True,
            )
        ).eval()
        tokens = torch.randint(0, 128, (4, 16))
    base = model(tokens).logits
    common = common_state(model)
    source = tmp_path / "source"
    model.config.save_pretrained(source)
    exports = dry_students(model, cfg, "cpu")
    assert len(exports) == 10
    for tag in ("24_weight_weight", "24_norm"):
        info = exports[tag].save(tmp_path, common, cfg, source)
        directory = tmp_path / tag
        student = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True)
        assert info["parameters"] == sum(p.numel() for p in student.parameters())
        assert model.num_parameters() - student.num_parameters() == 3 * 3 * 16 * 8
        assert student.config.intermediate_size == 24
        assert torch.isfinite(student(tokens).logits).all()
        assert info["calibration_tokens"] == 0
        assert (
            info["model_sha256"]
            == hashlib.sha256((directory / "model.safetensors").read_bytes()).hexdigest()
        )
    plans = load_plans(tmp_path, 24, "cpu")
    hidden = capture(model, list(range(3)), tokens)
    for n, expected in ((2, 5), (4, 7)):
        partial_h = {k: v[: 16 * n] for k, v in hidden.items()}
        cal = calibrated_students(model, cfg, "cpu", n, partial_h, plans)
        assert len(cal) == expected
        assert all(v.budget == n for v in cal.values())
        meta = cal[f"24_cal_cal{n}"].save(
            tmp_path, common, cfg, source, {"batches": n // 2, "seconds": 1, "sha256": "test"}
        )
        assert meta["calibration_tokens"] == 16 * n
        assert meta["forward_passes"] == n // 2
        for i, (plan, _) in plans.items():
            assert cal[f"24_weight_cal{n}"].layers[i]["keep"] == plan.keep.tolist()
            assert cal[f"24_cal_weight{n}"].layers[i]["keep"] == cal[f"24_cal_cal{n}"].layers[i]["keep"]
    report = partial(model, cfg, tmp_path, tokens, 2, "cpu")
    assert set(report) == {"teacher", "layers_1_1", "layers_1_2", "all"}
    assert report["all"]["layers"][1]["input_rel_mse"] == 0
    assert report["all"]["layers"][3]["input_rel_mse"] > 0
    frozen = AutoModelForCausalLM.from_pretrained(tmp_path / "24_weight_weight", local_files_only=True)
    ref = torch.exp(
        torch.nn.functional.cross_entropy(frozen(tokens).logits[:, :-1].transpose(1, 2), tokens[:, 1:])
    )
    torch.testing.assert_close(torch.tensor(report["all"]["ppl"]), ref)
    torch.testing.assert_close(base, model(tokens).logits)
