"""Broaden exact Qwen lexical parents with same-script byte-piece overlap."""

from collections import Counter
import unicodedata

from drydistill.qwen_morphology_tail_residual import parent_rows


def byte_pieces(tokenizer, size):
    """Invert the byte alphabet used by the Qwen byte-level BPE tokenizer."""
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    leftover = [i for i in range(256) if i not in visible]
    inverse = {chr(c): c for c in visible}
    inverse.update({chr(i + 256): c for i, c in enumerate(leftover)})
    result = [b""] * size
    for word, i in tokenizer.get_vocab(with_added_tokens=False).items():
        if i < size and all(c in inverse for c in word):
            raw = bytes(inverse[c] for c in word).strip()
            try:
                result[i] = unicodedata.normalize("NFKC", raw.decode("utf-8")).casefold().encode("utf-8")
            except UnicodeDecodeError:
                result[i] = raw
    return result


def writing_system(piece):
    text = piece.decode("utf-8", errors="ignore")
    counts = Counter()
    for c in text:
        if c.isalpha():
            name = unicodedata.name(c, "UNKNOWN").split()[0]
            counts["CJK" if name in {"CJK", "HIRAGANA", "KATAKANA", "HANGUL", "BOPOMOFO"} else name] += 1
    return min(counts, key=lambda name: (-counts[name], name)) if counts else None


def grams(piece):
    return {piece[i:i+4] for i in range(len(piece) - 3)}


def byte_parent_rows(tokenizer, logical_rows, exact_count, tail_count):
    """Fill previously empty lexical slots without perturbing their established IDs."""
    existing = parent_rows(tokenizer, logical_rows, exact_count, tail_count)
    pieces = byte_pieces(tokenizer, len(logical_rows))
    physical = {}
    representative = [-1] * tail_count
    for i, row in enumerate(logical_rows):
        if row < exact_count:
            physical.setdefault(row, pieces[i])
        elif representative[row - exact_count] == -1:
            representative[row - exact_count] = i
    inverted = {}
    for row, piece in sorted(physical.items()):
        system = writing_system(piece)
        if system is None:
            continue
        for gram in grams(piece):
            slots = inverted.setdefault((system, gram), [])
            if len(slots) < 8:
                slots.append(row)
    output = []
    for parents, token_id in zip(existing.tolist(), representative, strict=True):
        piece = pieces[token_id]
        system = writing_system(piece)
        if -1 in parents and system is not None:
            overlaps = Counter(r for gram in grams(piece) for r in inverted.get((system, gram), ()))
            rankings = iter(sorted((r for r in overlaps if r not in parents),
                                   key=lambda r: (-overlaps[r], abs(len(physical[r]) - len(piece)), r)))
            parents = [next(rankings, -1) if p == -1 else p for p in parents]
        output.append(parents)
    return existing.new_tensor(output)
