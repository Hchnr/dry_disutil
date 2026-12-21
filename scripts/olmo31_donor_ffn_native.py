"""Exact last-FFN witnesses and native B8 competition for donor writeback."""

from contextlib import ExitStack

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder

FEATURES = ("z", "u", "skip", "head")


def prefill_states(captured, prompts):
    groups = {}
    for i, prompt in enumerate(prompts):
        groups.setdefault((len(prompt) + 63) // 64, []).append(i)
    result = {}
    for name, pages in captured.items():
        if len(pages) != len(groups):
            raise ValueError(f"Prefill split differed from the captured {name} buckets")
        values = [None] * len(prompts)
        for ids, page in zip(groups.values(), pages, strict=True):
            page = page[:, None] if page.ndim == 2 else page
            for lane, i in enumerate(ids):
                values[i] = page[lane, len(prompts[i]) - 1 if page.shape[1] > 1 else 0]
        result[name] = torch.stack(values)
    return result


@torch.inference_mode()
def capture_code(model, shape, batch, stops, examples):
    """Replay the exact token history of each witnessed strict donor completion."""
    layer = model.model.layers[-1]
    captured = {name: [] for name in FEATURES}
    parts = {name: [] for name in (*FEATURES, "desired", "native", "edited", "prefill")}
    spans = []

    def before(name):
        def hook(_module, args):
            captured[name].append(args[0])
        return hook

    def down(_module, _args, value):
        captured["u"].append(value)

    with ExitStack() as stack:
        stack.enter_context(decoder_layer_rope())
        stack.enter_context(layer.mlp.register_forward_pre_hook(before("skip")))
        stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(before("z")))
        stack.enter_context(layer.mlp.down_proj.register_forward_hook(down))
        stack.enter_context(model.lm_head.register_forward_pre_hook(before("head")))
        dec = FixedShapeDecoder(model, batch, shape["context"], physical_batch=batch,
                                max_prompt=shape["prompt_width"])
        graph = {k: v[-1].reshape(batch, -1) for k, v in captured.items()}
        for start in range(0, len(examples), batch):
            packet = examples[start:start + batch]
            prompt = [r["input_ids"] for r in packet]
            tape = [r["tokens"] for r in packet]
            edit = [{int(x["step"]): x for x in r["interventions"]} for r in packet]
            columns = [[] for _ in packet]
            for p in captured.values():
                p.clear()
            scores = dec.prefill(prompt, list(range(len(packet))))
            state = prefill_states(captured, prompt)
            limit = max(map(len, tape))
            for t in range(limit + 1):
                native = scores.argmax(1).tolist()
                for lane, row in enumerate(packet):
                    tokens = tape[lane]
                    if t > len(tokens) or (t == len(tokens) and row["finish"] != "eos"):
                        continue
                    if t == len(tokens):
                        if native[lane] not in stops:
                            raise ValueError("A witnessed EOS does not replay")
                        target = native[lane]
                    else:
                        target = tokens[t]
                    is_edit = t in edit[lane]
                    if is_edit:
                        item = edit[lane][t]
                        if target != item["selected"] or native[lane] != item["native"] or target == native[lane]:
                            raise ValueError("A recorded model-versus-teacher fork does not replay")
                    elif target != native[lane]:
                        raise ValueError("A supposedly free continuation token does not replay")
                    columns[lane].append((*[state[name][lane].clone() for name in FEATURES],
                                          target, native[lane], is_edit, t == 0))
                if t == limit:
                    break
                moves = [seq[t] if t < len(seq) else 0 for seq in tape]
                positions = [len(ids) + t if t < len(seq) else 0 for ids, seq in zip(prompt, tape, strict=True)]
                padding = [0] * (batch - len(packet))
                dec.step(moves + padding, positions + padding)
                scores, state = dec.decode_logits[:len(packet)], graph
            for case, events in zip(packet, columns, strict=True):
                if not events:
                    raise ValueError("A donor case has no native states")
                spans.append({"id": case["id"], "states": len(events), "edits": len(case["interventions"])})
                for name, values in zip(parts, zip(*events, strict=True), strict=True):
                    if name in FEATURES:
                        parts[name].append(torch.stack(values))
                    else:
                        parts[name].append(torch.tensor(values, device=model.device))
    return {name: torch.cat(values) for name, values in parts.items()}, spans


def down_to_head(model, skip, raw):
    block = model.model.layers[-1]
    return model.model.norm(skip + block.post_feedforward_layernorm(raw))


def native_competition(model, original, parameters, bank, batch=8, *, check_zero=False):
    """Evaluate all vocabulary contenders after rebuilding both actual RMS operations."""
    results = {"gap": [], "rival": [], "winner": [], "head_identical": [], "raw_identical": []}
    for start in range(0, len(bank["z"]), batch):
        stop = min(start + batch, len(bank["z"]))
        padding = batch - (stop - start)
        z = F.pad(bank["z"][start:stop], (0, 0, 0, padding))
        skip = F.pad(bank["skip"][start:stop], (0, 0, 0, padding))
        actual = F.pad(bank["u"][start:stop], (0, 0, 0, padding))
        native = F.linear(z, original)
        if check_zero:
            raw = actual
        else:
            physical = F.linear(z, parameters)
            # For prefill rows whose original GEMM shape differs, anchor the response to the
            # exact archived raw state. The free-generation gate still uses original kernels.
            same_kernel_response = (native == actual).all(1, keepdim=True)
            rounded = (actual.float() + physical.float() - native.float()).to(actual.dtype)
            raw = torch.where(same_kernel_response, physical, rounded)
        head = down_to_head(model, skip, raw)
        logits = model.lm_head(head)[:stop-start].float()
        desired = bank["desired"][start:stop].long()
        best = logits.argmax(1)
        value = logits.gather(1, desired[:, None]).flatten()
        logits.scatter_(1, desired[:, None], -torch.inf)
        other, rival = logits.max(dim=1)
        results["gap"].append(value - other)
        results["rival"].append(rival)
        results["winner"].append(best)
        results["head_identical"].append((head[:stop-start] == bank["head"][start:stop]).all(1))
        results["raw_identical"].append((native == actual).all(1)[:stop-start])
    return {key: torch.cat(rows) for key, rows in results.items()}
