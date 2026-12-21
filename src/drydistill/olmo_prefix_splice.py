"""Replay a fixed native OLMo history and intervene on a finite decode splice."""

from dataclasses import dataclass, field

import torch

from .olmo_fixed_shape_decode import FixedShapeDecoder


@dataclass
class Splice:
    common: tuple[int, ...] = ()
    native_first: int | None = None
    forced_tokens: tuple[int, ...] = ()
    emitted: list[int] = field(default_factory=list)
    applied: list[int] = field(default_factory=list)
    margins: list[float] = field(default_factory=list)
    first_agreed: bool = False

    def choice(self, winner, logits):
        absolute = len(self.emitted)
        pivot = len(self.common)
        if absolute == pivot and self.forced_tokens:
            self.first_agreed = winner == self.native_first and tuple(self.emitted) == self.common
        continuation = absolute - pivot
        if self.first_agreed and 0 <= continuation < len(self.forced_tokens):
            target = self.forced_tokens[continuation]
            self.applied.append(target)
            self.margins.append(float(logits[target].float() - logits[winner].float()))
            winner = target
        self.emitted.append(winner)
        return winner


class SpliceDecoder(FixedShapeDecoder):
    """Apply frozen splice choices with the standard fixed-shape kernels."""

    def register_splices(self, splices):
        if len(splices) > self.batch:
            raise ValueError("Too many splice rows for this native batch")
        self.splices = splices

    def prefill(self, seq, slots):
        logits = super().prefill(seq, slots)
        native = logits.argmax(-1).tolist()
        overrides = []
        for i, (slot, winner) in enumerate(zip(slots, native, strict=True)):
            actual = self.splices[slot].choice(winner, logits[i])
            if actual != winner:
                overrides.append((i, actual))
        if overrides:
            logits = logits.clone()
            for row, token in overrides:
                logits[row, token] = torch.inf
        return logits

    def step(self, tokens, lengths):
        native = super().step(tokens, lengths)
        for i, position in enumerate(lengths[:len(self.splices)]):
            if position:
                native[i] = self.splices[i].choice(native[i], self.decode_logits[i])
        return native
