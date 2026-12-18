import json

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, Olmo3Config, Qwen2Config

from drydistill.eval_data import example, wiki_documents, wiki_segments
from drydistill.eval_score import (batches, choice_tree, decode_batch, score_batch,
                                  score_task, wiki_windows)


def small_model(kind):
    torch.manual_seed(123)
    cfg = dict(vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
               num_attention_heads=4, num_key_value_heads=2, bos_token_id=1,
               eos_token_id=2, pad_token_id=0, rms_norm_eps=1e-6, max_position_embeddings=128)
    if kind == "olmo3":
        config = Olmo3Config(**cfg, sliding_window=64, layer_types=["sliding_attention", "full_attention"])
    else:
        config = Qwen2Config(**cfg)
    return AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()


@pytest.mark.parametrize("kind", ["olmo3", "qwen2"])
def test_packed_matches_individual(kind):
    model = small_model(kind)
    choices = [[19, 7, 21], [26, 33], [5], [2, 3, 5, 9, 2, 1, 8]]
    prompts = [[9, 6, 8, 37], [4, 7], [33, 2, 1, 21, 13]]
    rows = [choice_tree({"id": f"q{i}", "choices": [" x"] * 4, "label": i},
                        prompt, choices) for i, prompt in enumerate(prompts)]
    batch = list(batches(rows, 2048))[0]
    losses = score_batch(model, batch, chunk=5)
    expected = []
    with torch.no_grad():
        for row in batch.rows:
            p = prompts[row.label]
            for choice in choices:
                logits = model(torch.tensor([p + choice]), use_cache=False).logits
                nll = torch.nn.functional.cross_entropy(logits[0, len(p)-1:-1], torch.tensor(choice), reduction="none")
                expected.extend(nll.tolist())
    torch.testing.assert_close(losses, torch.tensor(expected), rtol=1e-5, atol=1e-6)


def test_wiki_per_document():
    model = small_model("qwen2")
    items = [("A", [6, 7, 8, 9, 6, 13, 1, 12, 6, 1]), ("B", [2, 3])]
    seqs = [seq for key, tokens in items for seq in wiki_windows(key, tokens, 4)]
    result = score_task(model, list(batches(seqs, 12)), 100, False)
    for (item, ids), record in zip(items, result):
        assert item == record["id"]
        assert record["tokens"] == len(ids) - 1
        with torch.no_grad():
            expected = 0.0
            for start in range(0, len(ids)-1, 3):
                window = torch.tensor([ids[start:start+4]])
                logits = model(window, use_cache=False).logits[:, :-1, :]
                expected += torch.nn.functional.cross_entropy(logits[0], window[0, 1:], reduction="sum").item()
            assert abs(record["nll"] - expected) < 1e-5


def test_length_normalized_choice():
    row = choice_tree({"id": "q", "choices": [" a", " long"], "label": 1}, [1, 2], [[3], [4, 5]])
    out, = decode_batch(next(batches([row], 8)), np.array([2., 1.4, 1.6]))
    assert out["correct"] == 1 and out["raw_correct"] == 0
    assert out["log_likelihoods"] == [-2., -3.]


def test_data_validation_and_split(tmp_path):
    rows = ["", " = Title = \n", "", " foo\n", " = Header = \n",
            " bar\n", "", " = = Subtitle = = \n", "", " = Other = \n", "", " End\n"]
    docs = list(wiki_documents(rows, "train"))
    assert len(docs) == 2
    assert "Header" in docs[0]["text"] and "Subtitle" in docs[0]["text"]
    (tmp_path / "wiki_train.jsonl").write_text("".join(json.dumps(x)+"\n" for x in docs))

    class Tok:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(text.encode())
    assert wiki_segments(Tok(), count=2, length=8, root=tmp_path)[:1] == wiki_segments(Tok(), count=1, length=8, root=tmp_path)
    with pytest.raises(ValueError):
        wiki_segments(Tok(), split="test", root=tmp_path)
    item = example("arc_easy", {"question": "?", "choices": {"label": ["A", "C"], "text": ["x", "y"]}, "answerKey": "C"}, 0)
    assert item["label"] == 1


def test_paired_resampling():
    from drydistill.eval_report import paired_accuracy, paired_ppl, combine, lower_is_bad, high_is_bad
    rng = np.random.default_rng(20261217)
    assert (paired_accuracy([0, 1], [0, 1], 128, rng) == 0).all()
    assert (paired_accuracy([1, 1], [0, 0], 128, rng) == 100).all()
    teacher = [{"tokens": 12, "nll": 15}, {"tokens": 18, "nll": 99}]
    student = [{"tokens": 12, "nll": 16.2}, {"tokens": 18, "nll": 100.8}]
    np.testing.assert_allclose(paired_ppl(student, teacher, 300, rng), np.exp(0.1))
    assert high_is_bad([1.01, 1.05], 1.05) == "pass"
    assert high_is_bad([1, 1.06], 1.05) == "inconclusive"
    assert lower_is_bad([-4, -3.5], -3) == "fail"
    assert combine(["inconclusive", "fail", "pass"]) == "fail"


def test_full_metrics():
    from drydistill.eval_report import metrics
    inputs = {"protocol": {"bootstrap_seed": 13, "bootstrap_reps": 500}, "family": "s",
              "num_parameters": 150, "weight_bytes": 300, "checkpoint_bytes": 1000,
              "speed": {"ttft_ms": 1, "tokens_per_second": 1, "peak_allocated_bytes": 1},
              "tasks": {}, "alias": "qwen", "tokenizer_sha256": "abc", "data": {},
              "nll_backend": "torch", "scorer_hashes": {}}
    recs = {task: [{"id": "x", "correct": 1, "raw_correct": 1}]
            for task in ("hellaswag", "arc_easy", "piqa")}
    recs["wiki_test"] = [{"id": "art", "nll": 2.0, "tokens": 1}]
    candidate = dict(inputs, num_parameters=120, alias="small")
    result = metrics((candidate, recs), (inputs, recs))
    assert result["s_joint"] == "pass" and result["macro_pp"] == 0
    assert result["ppl_ratio"] == pytest.approx(1)
    with pytest.raises(ValueError):
        metrics((dict(candidate, tokenizer_sha256="other"), recs), (inputs, recs))


def test_factorial_contrasts():
    from drydistill.eval_contrasts import contrast
    from drydistill.eval_data import COMMON
    runs = []
    # Outcome is correct exactly when pairing is calibrated.
    for correct in (0, 0, 1, 1):
        run = {t: [{"id": "0", "label": 0, "correct": correct}] for t in COMMON}
        run["wiki_test"] = [{"id": "0", "nll": (2-correct)*np.log(2), "tokens": 1}]
        runs.append(run)
    rng = np.random.default_rng(1)
    selection = contrast(runs, [-.5, -.5, .5, .5], rng, 50)
    coefficient = contrast(runs, [-.5, .5, -.5, .5], rng, 50)
    interaction = contrast(runs, [1, -1, -1, 1], rng, 50)
    assert selection["macro_pp_low"] == 100
    assert selection["ppl_ratio"] == pytest.approx(.5)
    for other in (coefficient, interaction):
        assert other["macro_pp"] == 0
        assert other["ppl_ratio"] == pytest.approx(1)
