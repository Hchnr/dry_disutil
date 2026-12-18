"""Post-hoc diagnostics using frozen Qwen FFNs on identical teacher inputs.

Reads the exact M1 validation split and existing checkpoints. No calibration,
generation, new checkpoint construction, or test split is involved.
"""

from contextlib import ExitStack
from pathlib import Path
import csv
import json
import math
import time

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

from drydistill.kernel import diagonal
from drydistill.single_export import file_hash, keys
from drydistill.single_probe import arguments, dump, inputs, load, projections

METHODS = {
    "weight_weight": "权重选、权重补",
    "cal_weight32": "校准选、权重补",
    "random": "随机删除",
    "norm": "范数删除",
    "fold": "折叠",
}


def teacher_inputs(net, tokens, batch):
    layers = net.model.layers
    storage = [[] for _ in layers]
    handles = []
    for i, layer in enumerate(layers):

        def save(_module, args, output, index=i):
            storage[index].append((args[0].flatten(0, 1).cpu(), output.flatten(0, 1).cpu()))

        handles.append(layer.mlp.register_forward_hook(save))
    try:
        for step in tokens.split(batch):
            net.model(input_ids=step, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return storage


def project(x, g, u, d, block):
    hs, ys = [], []
    for part in x.split(block):
        h = F.silu(F.linear(part, g)) * F.linear(part, u)
        hs.append(h)
        ys.append(F.linear(h, d))
    return torch.cat(hs), torch.cat(ys)


def share(values, idx):
    return float(values[idx].sum(dtype=torch.float64) / values.sum(dtype=torch.float64))


def uniform_drop_expectation(activation, down, count):
    """Expected squared error of deleting a uniform fixed-size subset.

    In the squared norm of a sum, diagonal terms are selected with probability
    k/m, and ordered cross terms with probability k(k-1)/(m(m-1)).
    """
    width = activation.shape[1]
    first = count / width
    second = count * (count - 1) / (width * (width - 1))
    diagonal_energy = activation.square().sum(0, dtype=torch.float64) @ down.double().square().sum(0)
    total_energy = F.linear(activation, down).square().sum(dtype=torch.float64)
    return (first - second) * diagonal_energy + second * total_energy


def extremes(values, length, label):
    t = values.reshape(-1, length)
    top = values.topk(math.ceil(0.01 * values.numel())).indices
    return {
        f"{label}_max_token_share": share(values, top[:1]),
        f"{label}_top32_token_share": share(values, top[:32]),
        f"{label}_top1pct_token_share": share(values, top),
        f"{label}_first_token_share": share(t, (slice(None), 0)),
        f"{label}_top32_first_count": int((top[:32] % length == 0).sum()),
        f"{label}_max_doc_share": float(t.sum(1).max() / t.sum()),
    }


def measure_layer(layer, layer_index, batches, states, cfg, batch):
    gate, up, down, gain = projections(layer, True)
    device = gate.device
    length = cfg["sequence_length"]
    block = batch * length
    x, y = (torch.cat(seq).to(device) for seq in zip(*batches))
    h, match = project(x, gate, up, down, block)
    # Ensure chunking and storage introduce no change even at BF16 precision.
    if not torch.equal(y, match):
        raise ValueError(f"teacher replay mismatch at layer {layer_index+1}")
    h2 = h.float().square()
    down2 = down.float().square().sum(0)
    activation = h2.sum(0, dtype=torch.float64)
    energy = activation * down2
    proxy = diagonal(gate.float() * gain.float(), up.float() * gain.float(), cfg["order"]) * down2
    n = math.ceil(0.01 * len(energy))
    top_act = activation.topk(n).indices
    top = energy.topk(n).indices
    q = h2.sum(1, dtype=torch.float64)
    eq = (h2 @ down2).double()
    yy = y.float().square().sum(1, dtype=torch.float64)
    mask = torch.ones(len(yy), dtype=torch.bool, device=device)
    mask[eq.topk(math.ceil(0.01 * len(eq))).indices] = False
    ordinary = torch.arange(len(mask), device=device) % length != 0
    trimmed = h2[mask].sum(0, dtype=torch.float64) * down2
    nonfirst = h2[ordinary].sum(0, dtype=torch.float64) * down2
    expected = uniform_drop_expectation(h.float(), down.float(), len(energy) - cfg["main_width"])
    info = {
        "layer": layer_index + 1,
        "channels": len(energy),
        "top_channels": n,
        "positions": len(yy),
        "top1pct_activation_share": share(activation, top_act),
        "top1pct_energy_share": share(energy, top),
        "top3_energy_share": share(energy, top[:3]),
        "trim_top1pct_energy_share": share(trimmed, trimmed.topk(n).indices),
        "nonfirst_top1pct_energy_share": share(nonfirst, nonfirst.topk(n).indices),
        "expected_random_drop_mse": float(expected / yy.sum()),
        "top1pct_predicted_overlap": float(torch.isin(top, proxy.topk(n).indices).float().mean()),
        **extremes(q, length, "activation"),
        **extremes(eq, length, "energy"),
        **extremes(yy, length, "output"),
    }
    results = []
    for tag, (state, mapping) in states.items():
        metadata = mapping[str(layer_index)]
        g, u, d = (state.get_tensor(k).to(device) for k in keys(layer_index))
        student_h, student_y = project(x, g, u, d, block)
        diff = (student_y.float() - y.float()).square().sum(1, dtype=torch.float64)
        result = {
            **info,
            "method": tag,
            "relative_mse": float(diff.sum() / yy.sum()),
            "trim_relative_mse": float(diff[mask].sum() / yy[mask].sum()),
            "nonfirst_relative_mse": float(diff[ordinary].sum() / yy[ordinary].sum()),
            "median_token_relative_mse": float((diff / yy.clamp_min(1e-100)).median()),
            "residual_top1pct_token_share": share(diff, diff.topk(math.ceil(0.01 * len(eq))).indices),
            "residual_on_energy_top1pct_share": share(diff, ~mask),
            "residual_first_token_share": share(diff, ~ordinary),
        }
        if tag != "fold":
            keep = torch.tensor(metadata["keep"], device=device)
            if not torch.equal(gate[keep], g) or not torch.equal(up[keep], u):
                raise ValueError(f"mismatched channel order for {tag}")
            removed = torch.ones(len(energy), device=device, dtype=torch.bool)
            removed[keep] = False
            assert removed.sum() == len(energy) - cfg["main_width"]
            largest = energy[removed].topk(3).values.sum()
            # Magnitude of summing the deleted teacher terms, including
            # their cross terms. No substitute activations or new weights.
            dropped = h[:, removed].float() @ down[:, removed].float().T
            loss = dropped.square().sum(1, dtype=torch.float64)
            result.update(
                {
                    "removed": int(removed.sum()),
                    "removed_top1pct_activation": int(removed[top_act].sum()),
                    "removed_top1pct_energy": int(removed[top].sum()),
                    "removed_top3_energy": int(removed[top[:3]].sum()),
                    "removed_activation_share": share(activation, removed),
                    "removed_energy_share": share(energy, removed),
                    "removed_predicted_energy_share": share(proxy, removed),
                    "removed_trim_energy_share": share(trimmed, removed),
                    "removed_biggest3_fraction": float(largest / energy[removed].sum()),
                    "removed_top1pct_fraction": float(
                        energy[top[removed[top]]].sum() / energy[removed].sum()
                    ),
                    "deleted_vector_relative_mse": float(loss.sum() / yy.sum()),
                    "deleted_interference_factor": float(loss.sum() / energy[removed].sum()),
                }
            )
        results.append(result)
        del student_h, student_y
    return results


def save_csv(rows, path):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(args):
    cfg = json.loads(args.config.read_text())
    report = json.loads((args.results / "export-all.json").read_text())
    assert report["config"] == cfg
    start = time.monotonic()
    net, tok = load("qwen", cfg, args.device)
    ids, digest = inputs(cfg, tok, "validation", args.device)
    assert digest == report["validation_sha256"]
    assert digest == json.loads((args.results / "qwen/m1.json").read_text())["diagnostic_sha256"]
    stored = teacher_inputs(net, ids, args.batch)
    rows = []
    sources = {}
    with ExitStack() as stack:
        states = {}
        for method in METHODS:
            tag = f'{cfg["main_width"]}_{method}'
            folder = args.artifacts / tag
            file = folder / "model.safetensors"
            meta = json.loads((folder / "mapping.json").read_text())
            assert meta["config"] == cfg
            sha = file_hash(file)
            assert sha == meta["model_sha256"] == report["students"][tag]["model_sha256"]
            sources[tag] = sha
            states[method] = (
                stack.enter_context(safe_open(file, framework="pt")),
                meta["layers_zero_based"],
            )
        for i, layer in enumerate(net.model.layers):
            records = measure_layer(layer, i, stored[i], states, cfg, args.batch)
            rows.extend(records)
            print(i + 1, [round(r["relative_mse"], 5) for r in records], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(rows, args.output / "drift.csv")
    trace = {
        "validation_sha256": digest,
        "exported_students": sources,
        "sequence_length": cfg["sequence_length"],
        "validation_count": cfg["validation_count"],
        "batch": args.batch,
        "teacher_batches": math.ceil(len(ids) / args.batch),
        "teacher_replay_exact": True,
        "seconds": time.monotonic() - start,
        "rows": len(rows),
    }
    if torch.device(args.device).type == "cuda":
        trace["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(args.device)
    dump(args.results / "qwen/drift.json", trace)
    return rows


def render(folder):
    with (folder / "drift.csv").open(encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    data = {}
    for tag in METHODS:
        group = sorted([r for r in rows if r["method"] == tag], key=lambda r: int(r["layer"]))
        assert [int(r["layer"]) for r in group] == list(range(1, 25))
        data[tag] = {
            k: np.array([float(r[k]) for r in group]) for k, v in group[0].items() if k != "method" and v
        }
    w, r, c = data["weight_weight"], data["random"], data["cal_weight32"]
    worse = int((w["relative_mse"] > r["relative_mse"]).sum())
    bad = int((w["deleted_vector_relative_mse"] > w["expected_random_drop_mse"]).sum())
    n = int(w["top_channels"].sum())
    lines = [
        "# Qwen 主档的通道选择与重建误差",
        "",
        f"**纯权重方案在 {worse}/24 层的重建误差高于随机删除。** 同样用权重算补偿系数，改用 32 段训练文本选择配对后，"
        f"平均误差从 {w['relative_mse'].mean():.2%} 降到 {c['relative_mse'].mean():.2%}。这组结果首先指向待删通道的选择。",
        "",
        "事后诊断复用 WikiText-2 验证集的 32 段文本，每段 512 个 token。五份宽度 4,096 的检查点逐层接收同一份教师输入。"
        "已核对原文件哈希和验证序列，教师 FFN 重放逐值一致。未访问测试集或改写学生。",
        "",
        "## 纯权重低估了删去的能量",
        "",
        "| 方法 | 预测删去的通道能量 | 实测删去的激活能量 | 实测删去的通道能量 | 删去高能通道数 | 重建误差 | 去掉高能位置后的误差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, label in METHODS.items():
        d = data[tag]
        cols = (
            "— | — | — | —"
            if tag == "fold"
            else f"{d['removed_predicted_energy_share'].mean():.2%} | {d['removed_activation_share'].mean():.2%} | "
            f"{d['removed_energy_share'].mean():.2%} | {int(d['removed_top1pct_energy'].sum())}/{n}"
        )
        lines.append(
            f"| {label} | {cols} | {d['relative_mse'].mean():.2%} | {d['trim_relative_mse'].mean():.2%} |"
        )
    lines += [
        "",
        "每层删 768 个通道。激活能量为 $\\sum_t h_{ti}^2$，通道能量再乘下投影列范数平方 $\\lVert d_i\\rVert^2$。"
        "预测值用原高斯假设推算。各层按实测通道能量取前 1%（49 个），计数跨层相加。折叠合并多个通道，没有唯一删除集合。",
        "",
        "重建误差为 $\\sum_t\\lVert y_{S,t}-y_{T,t}\\rVert^2/\\sum_t\\lVert y_{T,t}\\rVert^2$，包含通道间交叉项。"
        "各比例先逐层算，再对 24 层等权平均。末列每层统一排除教师通道能量最高的 164 个位置，分子分母同步重算。",
        "",
        f"- 第 1 层纯权重删掉高能通道 {int(w['removed_top1pct_energy'][0])}/49 个，随机删掉 {int(r['removed_top1pct_energy'][0])}/49 个。"
        f"纯权重估计仅删去 {w['removed_predicted_energy_share'][0]:.2%} 的通道能量，实测 {w['removed_energy_share'][0]:.2%}，"
        f"其中 {w['removed_top1pct_fraction'][0]:.2%} 来自这 {int(w['removed_top1pct_energy'][0])} 个高能通道。",
        f"- 将被删通道的原始输出向量相加，纯权重集合的误差为 {w['deleted_vector_relative_mse'].mean():.2%}，"
        f"应用已有补偿后为 {w['relative_mse'].mean():.2%}。原始向量和的平方与各向量平方和之比，纯权重为 "
        f"{w['deleted_interference_factor'].mean():.3f}，随机为 {r['deleted_interference_factor'].mean():.3f}，表明共同删除还会放大误差。",
        f"- 随机检查点只代表一次抽样。对所有等概率删除集合，纯删除误差的解析期望为 {w['expected_random_drop_mse'].mean():.2%}，"
        f"纯权重集合在 {bad}/24 层高于该期望。计算时对单通道平方项乘 $k/m$，对不同通道的交叉项乘 $k(k-1)/(m(m-1))$，"
        "其中 $k=768$，$m=4864$。",
        "",
        "## 第 3、4 层的首位置主导了误差分母",
        "",
        "这两层各自能量最高的 32 个位置，恰好是 32 段的首个 token，占全部位置的 0.195%。编码时未添加特殊符号。"
        "下表只去掉每段首位置，重新排序高能通道。",
        "",
        "| 层 | 首位置占激活能量 | 首位置占通道能量 | 能量最高的单篇占比 | 前 1% 通道能量占比，全部 → 去首 | 纯权重重建误差，全部 → 去首 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i in (2, 3):
        assert w["energy_top32_first_count"][i] == 32
        lines.append(
            f"| {i+1} | {w['activation_first_token_share'][i]:.2%} | {w['energy_first_token_share'][i]:.2%} | "
            f"{w['energy_max_doc_share'][i]:.2%} | {w['top1pct_energy_share'][i]:.2%} → "
            f"{w['nonfirst_top1pct_energy_share'][i]:.2%} | {w['relative_mse'][i]:.2%} → "
            f"{w['nonfirst_relative_mse'][i]:.2%} |"
        )
    lines += [
        "",
        f"首位置占两层教师 FFN 实际输出能量的 {w['output_first_token_share'][2]:.2%} 和 {w['output_first_token_share'][3]:.2%}，"
        f"却只占纯权重重建残差的 {w['residual_first_token_share'][2]:.2%} 和 {w['residual_first_token_share'][3]:.2%}。"
        "因此全位置误差的分母被首位置主导。该观察不能证明首位置造成整网退化，也不能推断其他上下文长度的表现。",
        "",
        "[逐层数据](drift.csv)包含通道和位置极值、删除集合与误差分解。[深度诊断](depth.md)另行跟踪学生上游输入漂移。",
        "",
    ]
    (folder / "drift.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/s"))
    parser.add_argument("--output", type=Path, default=Path("reports/qwen"))
    parser.add_argument("--report-only", action="store_true")
    opts = parser.parse_args()
    if not opts.report_only:
        run(opts)
    render(opts.output)
