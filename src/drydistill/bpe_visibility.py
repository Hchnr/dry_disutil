"""Encode with a frozen BPE graph while exposing only a smaller model vocabulary."""

import json
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from tokenizers import Tokenizer


@dataclass(frozen=True)
class VisibleEncoding:
    ids: list[int]


class VisibleBPE:
    """Expand hidden final BPE tokens after encoding, leaving visible tokens intact."""

    def __init__(self, graph, student_to_graph_ids):
        self._tokenizer = Tokenizer.from_str(json.dumps(graph, ensure_ascii=False))
        model = graph["model"]
        if (model["type"] != "BPE" or model.get("continuing_subword_prefix")
                or model.get("end_of_word_suffix") or graph.get("post_processor") is not None
                or graph.get("padding") is not None or graph.get("truncation") is not None):
            raise ValueError("Expected a plain BPE graph without affixes, postprocessing, padding or truncation")
        vocab = model["vocab"]
        if set(vocab.values()) != set(range(len(vocab))):
            raise ValueError("BPE graph IDs must be contiguous")
        ids = tuple(student_to_graph_ids)
        if (not ids or len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < len(vocab) for i in ids)
                or any(row["id"] not in ids for row in graph.get("added_tokens", ()))):
            raise ValueError("Invalid visible IDs or a missing special token")
        self.student_to_graph_ids = ids
        expansions = [None] * len(vocab)
        for student_id, graph_id in enumerate(ids):
            expansions[graph_id] = (student_id,)
        alternatives = {}
        for merge in model["merges"]:
            left, right = merge.split(" ") if isinstance(merge, str) else merge
            if not left or not right:
                raise ValueError("BPE rules must have two nonempty operands")
            index = vocab[left + right]
            if expansions[index] is None:
                alternatives.setdefault(index, []).append((vocab[left], vocab[right]))
        for token, index in sorted(vocab.items(), key=lambda item: (len(item[0]), item[1])):
            if expansions[index] is not None:
                continue
            children = alternatives.get(index, ())
            choices = [expansions[a] + expansions[b] for a, b in children
                       if expansions[a] is not None and expansions[b] is not None]
            if not choices:
                raise ValueError(f"Hidden graph ID {index} has no visible derivation: {token!r}")
            # Shortest legal derivation. A tie keeps the original merge order.
            expansions[index] = min(choices, key=len)
        self._expansions = tuple(expansions)

    @classmethod
    def from_pretrained(cls, path):
        directory = Path(path)
        graph = json.loads((directory / "merge_graph.json").read_text(encoding="utf-8"))
        mapping = json.loads((directory / "visibility.json").read_text(encoding="utf-8"))
        return cls(graph, mapping["student_to_graph_ids"])

    @property
    def vocab_size(self):
        return len(self.student_to_graph_ids)

    def _visible(self, encoding):
        return VisibleEncoding(list(chain.from_iterable(map(self._expansions.__getitem__, encoding.ids))))

    def encode(self, text, *, add_special_tokens=True):
        return self._visible(self._tokenizer.encode(text, add_special_tokens=add_special_tokens))

    def encode_batch(self, texts, *, add_special_tokens=True):
        return [self._visible(value) for value in self._tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)]

    def decode(self, ids, *, skip_special_tokens=True):
        if any(not 0 <= token < self.vocab_size for token in ids):
            raise ValueError("Token outside the visible model vocabulary")
        return self._tokenizer.decode([self.student_to_graph_ids[token] for token in ids],
                                      skip_special_tokens=skip_special_tokens)

    def graph_ids(self, text):
        """Original final BPE segmentation, for diagnostics only."""
        return self._tokenizer.encode(text, add_special_tokens=False).ids
