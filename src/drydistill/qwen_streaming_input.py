"""Optional host dispatch for Qwen IDs already delivered by a streaming caller."""

from torch.nn.functional import embedding, linear


class DeliveredQwenInput:
    """Embed an already delivered B1/B2 token using its actual compact batch."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.logical_rows = vocabulary.logical_rows.cpu().tolist()
        self.exact = vocabulary.weight.size(0)
        self.width = vocabulary.weight.size(1)

    def __call__(self, ids, delivered):
        """The host IDs must be the same IDs just delivered from this CUDA tensor."""
        vocab = self.vocabulary
        if ids.ndim != 2 or ids.size(1) != 1 or ids.size(0) not in (1, 2) or not ids.is_cuda:
            return vocab(ids)
        batch = ids.size(0)
        if len(delivered) != batch or any(not 0 <= i < len(self.logical_rows) for i in delivered):
            raise ValueError("Expected one already delivered logical token ID per batch row")
        low = [i for i, word in enumerate(delivered) if self.logical_rows[word] >= self.exact]
        rows = vocab.logical_rows.index_select(0, ids.flatten())
        if not low:
            return embedding(rows, vocab.weight).view(batch, 1, self.width)
        if len(low) == batch:
            tail = rows - self.exact
            base = linear(embedding(tail, vocab.coefficients), vocab.basis.T)
            return vocab.supplement(base, tail).view(batch, 1, self.width)
        start = low[0]
        tail = rows.narrow(0, start, 1) - self.exact
        base = linear(embedding(tail, vocab.coefficients), vocab.basis.T)
        all_rows = embedding(rows.clamp_max(self.exact - 1), vocab.weight)
        all_rows.narrow(0, start, 1).copy_(vocab.supplement(base, tail))
        return all_rows.view(batch, 1, self.width)
