"""Select rotary planes under a joint quadratic logit distortion budget."""

import heapq

import numpy as np


def plane_gram(query, key, key_mean, phases, mean_phase, keep_q_left, keep_k_left,
               keep_q_right, keep_k_right):
    """Inner products of two masked sets of rotary score operators, by plane."""
    def block_mask(matrix, left, right):
        return matrix * left[..., :, None] * right[..., None, :]

    cosine, sine = mean_phase
    left_mean = key_mean * keep_k_left
    right_mean = key_mean * keep_k_right

    def phase_mean(vector):
        return vector * cosine + vector.index_select(-1, phases.partner) * sine

    key_covariance = phases.rotate_gram(block_mask(key, keep_k_left, keep_k_right))
    drift = phases.rotate_gram(left_mean[..., :, None] * right_mean[..., None, :])
    drift -= phase_mean(left_mean)[..., :, None] * phase_mean(right_mean)[..., None, :]
    scores = block_mask(query, keep_q_left, keep_q_right) * (key_covariance + drift)
    half = scores.shape[-1] // 2
    return scores.reshape(*scores.shape[:-2], 2, half, 2, half).sum(dim=(-4, -2))


def close_budget(cost, marginal, available, remaining):
    """Fill a small exact budget with at most one extra plane in each head."""
    best = [None] * (remaining + 1)
    best[0] = (0.0, ())
    for head in range(cost.shape[0]):
        prior = best.copy()
        for rows in range(1, min(remaining, 4) + 1):
            score = np.where(available[head] & (cost[head] == rows), marginal[head], np.inf)
            plane = int(score.argmin())
            if not np.isfinite(score[plane]):
                continue
            for target in range(rows, remaining + 1):
                previous = prior[target-rows]
                if previous is None:
                    continue
                gain = previous[0] + float(score[plane])
                if best[target] is None or gain < best[target][0]:
                    best[target] = (gain, (*previous[1], (head, plane)))
    return best[-1][1] if best[-1] is not None else None


def close_with_repeated_heads(cost, marginal, available, live, active, min_live, remaining):
    """Find an exact final allocation when a head must contribute several planes."""
    global_best = {0: (0.0, ())}
    for head in range(cost.shape[0]):
        head_best = {(0, 0): (0.0, ())}
        free = max(0, int(active[head]) - min_live)
        for plane in np.flatnonzero(available[head]):
            rows = int(cost[head, plane])
            affected = int(live[head, plane])
            for (used, removed), (score, path) in tuple(head_best.items()):
                total, count = used + rows, removed + affected
                if total > remaining or count > free:
                    continue
                value = score + float(marginal[head, plane])
                key = (total, count)
                if key not in head_best or value < head_best[key][0]:
                    head_best[key] = (value, (*path, (head, int(plane))))
        for used, (score, path) in tuple(global_best.items()):
            for (rows, _), (extra, selected) in head_best.items():
                total = used + rows
                if total <= remaining and (total not in global_best or score + extra < global_best[total][0]):
                    global_best[total] = (score + extra, (*path, *selected))
    if remaining not in global_best:
        raise ValueError(f"No exact finishing set can spend the remaining {remaining} projection rows")
    return global_best[remaining][1]


def allocate_quadratic(gram, bias, cost, live, budget, *, min_live=8, reserve=24):
    """Greedily allocate real projection rows, updating same-head marginal loss."""
    if min_live < 0 or budget < 0 or reserve < 4 or int(cost.min()) < 0 or int(cost.max()) > 4:
        raise ValueError("Invalid plane allocation bounds")
    heads, planes = cost.shape
    if gram.shape != (heads, planes, planes) or bias.shape != cost.shape or live.shape != cost.shape:
        raise ValueError("Incompatible plane evidence, costs and visibility")
    if not (np.isfinite(gram).all() and np.isfinite(bias).all()):
        raise ValueError("Nonfinite budget objective")
    marginal = gram.diagonal(axis1=-2, axis2=-1).copy() + 2*bias
    active = live.sum(axis=1).copy()
    selected = np.zeros_like(live)
    queue = []

    def viable(head):
        return (cost[head] > 0) & ~selected[head] & (~live[head] | (active[head] > min_live))

    def push(head):
        ratio = np.where(viable(head), marginal[head] / cost[head].clip(min=1), np.inf)
        plane = int(ratio.argmin())
        if np.isfinite(ratio[plane]):
            heapq.heappush(queue, (float(ratio[plane]), head, plane))

    for head in range(heads):
        push(head)
    remaining = budget
    while remaining > reserve:
        if not queue:
            raise ValueError("Keep-floor leaves too few projection rows to reach the budget")
        _, head, plane = heapq.heappop(queue)
        selected[head, plane] = True
        active[head] -= int(live[head, plane])
        remaining -= int(cost[head, plane])
        marginal[head] += 2*gram[head, :, plane]
        push(head)
    if remaining:
        available = np.stack([viable(h) for h in range(heads)])
        finishing = close_budget(cost, marginal, available, remaining)
        if finishing is None:
            finishing = close_with_repeated_heads(cost, marginal, available, live, active, min_live, remaining)
        for head, plane in finishing:
            selected[head, plane] = True
    if int(cost[selected].sum()) != budget:
        raise ValueError("Projection budget was not reached")
    return selected
