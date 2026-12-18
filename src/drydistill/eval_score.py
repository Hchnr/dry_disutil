"""Teacher-forced scoring for Qwen2 / OLMo3 checkpoints, with no generation templates.

A question's candidates are branches of a tree. Their shared prefix is evaluated
once. The attention mask, position IDs and prediction indices reproduce isolated
causal forwards exactly in real arithmetic. See the isolated-sequence tests.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .eval_data import read_jsonl


@dataclass
class Sequence:
    item: str
    ids: list[int]
    branches: list[int]
    positions: list[int]
    predicted_from: list[int]
    targets: list[int]
    sizes: list[int]
    char_counts: list[int]
    label: int | None


def choice_tree(row, prefix, continuations):
    if not prefix or any(not x for x in continuations):
        raise ValueError("empty prompt or continuation")
    prompt_len = len(prefix)
    seq = Sequence(row["id"], list(prefix), [0] * prompt_len, list(range(prompt_len)),
                   [], [], [], [], row["label"])
    for branch, (choice, tokens) in enumerate(zip(row["choices"], continuations, strict=True), 1):
        # First target is predicted by the prefix's final position. The last
        # token in each continuation has no successor so needs no model input.
        start, extra = len(seq.ids), len(tokens) - 1
        seq.predicted_from.append(prompt_len - 1)
        seq.predicted_from.extend(range(start, start + extra))
        seq.ids.extend(tokens[:-1])
        seq.branches.extend([branch] * extra)
        seq.positions.extend(range(prompt_len, prompt_len + extra))
        seq.targets.extend(tokens)
        seq.sizes.append(len(tokens))
        seq.char_counts.append(len(choice.removeprefix(" ")))
    return seq


def wiki_windows(item, ids, context):
    if context < 2 or len(ids) < 2:
        raise ValueError("need >=2 tokens")
    for left in range(0, len(ids) - 1, context - 1):
        window = ids[left:left + context]
        n = len(window) - 1
        yield Sequence(item, window[:-1], [], [], list(range(n)), window[1:], [n], [], None)


def sequences(root, task, tokenizer, context, limit=None):
    rows = list(read_jsonl(Path(root) / f"{task}.jsonl"))[:limit]
    if task.startswith("wiki_"):
        for row in rows:
            ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
            yield from wiki_windows(row["id"], ids, context)
        return
    prompts = tokenizer.encode_batch([r["prompt"] for r in rows], add_special_tokens=False)
    joined = iter(tokenizer.encode_batch([r["prompt"] + c for r in rows for c in r["choices"]],
                                         add_special_tokens=False))
    for row, prompt in zip(rows, prompts, strict=True):
        prefix = prompt.ids
        choices = []
        for _ in row["choices"]:
            ids = next(joined).ids
            if ids[:len(prefix)] != prefix:
                raise ValueError(f"tokenization crossed answer boundary on {row['id']}")
            choices.append(ids[len(prefix):])
        yield choice_tree(row, prefix, choices)


@dataclass
class Batch:
    rows: list[Sequence]
    ids: torch.Tensor
    branches: torch.Tensor | None
    positions: torch.Tensor | None
    select: torch.Tensor
    labels: torch.Tensor


def collate(rows, width):
    is_tree = rows[0].label is not None
    n = len(rows)

    def padded(name):
        data = [getattr(row, name) + [0] * (width - len(row.ids)) for row in rows]
        return torch.tensor(data, dtype=torch.long)

    select = [k * width + t for k, row in enumerate(rows) for t in row.predicted_from]
    labels = [t for row in rows for t in row.targets]
    return Batch(rows, padded("ids"), padded("branches") if is_tree else None,
                 padded("positions") if is_tree else None, torch.tensor(select),
                 torch.tensor(labels))


def batches(seqs, max_tokens):
    rows, width = [], 0
    for row in sorted(seqs, key=lambda r: -len(r.ids)):
        if rows and (len(rows) + 1) * width > max_tokens:
            yield collate(rows, width)
            rows = []
        if not rows:
            width = ((len(row.ids) + 7) // 8) * 8
        rows.append(row)
    if rows:
        yield collate(rows, width)


def tree_attention(branches, positions):
    # Tokens see the prefix and their own branch, never other answers. Position
    # 0 in a padding slot must not be exposed as an extra prefix token.
    valid_key = (positions != 0)
    valid_key[:, 0] = True
    prefix = (branches == 0) & valid_key
    allowed = prefix[:, None, :] | ((branches[:, :, None] == branches[:, None, :])
                                    & valid_key[:, None, :])
    causal = torch.arange(branches.size(1), device=branches.device)
    return (allowed & (causal[:, None] >= causal[None, :]))[:, None]


@torch.inference_mode()
def score_batch(model, batch, chunk=4096, fused=False):
    device = model.get_input_embeddings().weight.device
    kwargs = {}
    if batch.branches is not None:
        positions = batch.positions.to(device)
        mask = tree_attention(batch.branches.to(device), positions)
        kwargs.update(position_ids=positions, attention_mask=mask)
    sliding = getattr(model.config, "sliding_window", None)
    if sliding is not None and batch.ids.size(1) > sliding:
        raise ValueError("packed context exceeds the native attention window")
    hidden = model.model(input_ids=batch.ids.to(device), use_cache=False, **kwargs).last_hidden_state
    # Right-padding is after every scored position. No hidden prefix labels.
    h = hidden.flatten(0, 1).index_select(0, batch.select.to(device))
    labels = batch.labels.to(device)
    losses = []
    for x, y in zip(h.split(chunk), labels.split(chunk), strict=True):
        logits = model.lm_head(x)
        if fused:
            from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
            loss = cross_entropy_loss(logits, y)[0]
        else:
            loss = F.cross_entropy(logits.float(), y, reduction="none")
        losses.append(loss)
        del logits
    return torch.cat(losses)


def decode_batch(batch, losses):
    import numpy as np

    losses = np.asarray(losses, dtype=np.float64)
    if losses.shape != (batch.labels.numel(),) or not np.isfinite(losses).all():
        raise ValueError("non-finite or incomplete scores")
    pos = 0
    for row in batch.rows:
        values = []
        for size in row.sizes:
            values.append(float(losses[pos:pos + size].sum()))
            pos += size
        if row.label is None:
            yield {"id": row.item, "tokens": row.sizes[0], "nll": values[0]}
            continue
        scores = [-v for v in values]
        pred = int(np.argmax(np.array(scores) / row.char_counts))
        raw_pred = int(np.argmax(scores))
        yield {"id": row.item, "label": row.label, "log_likelihoods": scores,
               "chars": row.char_counts, "tokens": row.sizes, "pred": pred,
               "raw_pred": raw_pred, "correct": int(pred == row.label),
               "raw_correct": int(raw_pred == row.label)}


def score_task(model, prepared, chunk, fused):
    """输出逐题或逐文档记录。最后同步一次，避免每个批次都阻塞主机。"""
    losses = [score_batch(model, batch, chunk, fused) for batch in prepared]
    outputs = torch.cat(losses).cpu().numpy()
    rows = {}
    start = 0
    for batch in prepared:
        end = start + batch.labels.numel()
        for result in decode_batch(batch, outputs[start:end]):
            key = result["id"]
            if key in rows:
                if "nll" not in result:
                    raise ValueError(f"duplicate item {key}")
                rows[key]["nll"] += result["nll"]
                rows[key]["tokens"] += result["tokens"]
            else:
                rows[key] = result
        start = end
    return [rows[k] for k in sorted(rows)]
