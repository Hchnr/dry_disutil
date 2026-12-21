"""Replay one normalized FFN contribution at a verified OLMo code history."""

from contextlib import ExitStack
from dataclasses import dataclass, field

import torch

from .olmo_prefix_splice import SpliceDecoder


@dataclass
class BranchSplice:
    common: tuple[int, ...] = ()
    hold_through: int = 0
    patches: dict[int, tuple[int, torch.Tensor]] = field(default_factory=dict)
    emitted: list[int] = field(default_factory=list)
    applied: list[int] = field(default_factory=list)
    margins: list[float] = field(default_factory=list)
    matched_at: list[int] = field(default_factory=list)
    first_agreed: bool = False

    def choose_patch(self):
        t = len(self.emitted)
        target = self.patches.get(t)
        if target is not None and tuple(self.emitted) == self.common[:t]:
            self.matched_at.append(t)
            return target
        return None

    def choice(self, winner, logits):
        t = len(self.emitted)
        if t == len(self.common):
            self.first_agreed = tuple(self.emitted) == self.common
        if t < self.hold_through:
            actual = self.common[t]
            self.applied.append(actual)
            self.margins.append(float(logits[actual].float() - logits[winner].float()))
            winner = actual
        self.emitted.append(winner)
        return winner


class BranchBuffers:
    """Static CUDA graph inputs for interventions at single-row decode positions."""

    def __init__(self, model, layers, batch):
        parameter = next(model.parameters())
        device = parameter.device
        size = model.config.hidden_size
        self.layers = tuple(layers)
        self.index = {depth: index for index, depth in enumerate(layers)}
        self.targets = torch.zeros((len(layers), batch, 1, size), dtype=parameter.dtype, device=device)
        self.mask = torch.zeros((len(layers), batch, 1, 1), dtype=torch.bool, device=device)

    def update(self, splices, lengths):
        self.mask.zero_()
        for row, (trial, active) in enumerate(zip(splices, lengths)):
            if active:
                record = trial.choose_patch()
                if record is not None:
                    layer, vector = record
                    index = self.index[layer]
                    self.targets[index, row, 0].copy_(vector)
                    self.mask[index, row, 0, 0] = True

    def bind(self, model, stack):
        for index, depth in enumerate(self.layers):
            module = model.model.layers[depth].post_feedforward_layernorm

            def substitute(_, args, output, layer=index):
                if output.shape[1] != 1:
                    return output
                return torch.where(self.mask[layer], self.targets[layer], output)

            stack.enter_context(module.register_forward_hook(substitute))


class BranchReplayDecoder(SpliceDecoder):
    """Original native decoding with an optional branch patch before one decision."""

    def __init__(self, model, *args, controls, **kwargs):
        self.controls = controls
        with ExitStack() as handles:
            self.controls.bind(model, handles)
            super().__init__(model, *args, **kwargs)

    def step(self, tokens, lengths):
        self.controls.update(self.splices, lengths)
        return super().step(tokens, lengths)


def record_branches(model, layers, handles):
    inputs, outputs = {}, {}
    for key in layers:
        module = model.model.layers[key]

        def before(_, args, layer=key):
            inputs[layer] = args[0]

        def after(_, args, output, layer=key):
            outputs[layer] = output

        handles.enter_context(module.mlp.register_forward_pre_hook(before))
        handles.enter_context(module.post_feedforward_layernorm.register_forward_hook(after))
    return inputs, outputs
