"""Build the M2-S students and measure depth-dependent drift on held-out text.

The dry stage never opens a text corpus. Each exported folder is independent
of the teacher. A mapping manifest is published last and acts as readiness
signal for the separate downstream evaluator.
"""

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .single import Plan, candidates, folding, lila_split, rewrite, ridge_down, score_edges, selection
from .single_probe import arguments, capture, dump, gram, inputs, load, projections


def keys(layer):
    return tuple(f"model.layers.{layer}.mlp.{p}_proj.weight" for p in ("gate", "up", "down"))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def keep_only(gate, up, down, keep):
    return (gate[keep].contiguous(), up[keep].contiguous(), down[:, keep].contiguous())


def clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.monotonic()


class Student:
    def __init__(self, name, width, budget=0):
        self.name, self.width, self.budget = name, width, budget
        self.layers = {}
        self.tensors = {}
        self.seconds = 0.0

    def add(self, layer, triplet, info, start, shared=0.0):
        self.layers[layer] = info
        for key, x in zip(keys(layer), triplet, strict=True):
            self.tensors[key] = x.cpu().contiguous()
        self.seconds += clock(triplet[0].device) - start + shared

    def save(self, root, common, cfg, source, calib=None):
        output = root / self.name
        output.mkdir(parents=True, exist_ok=True)
        ready = output / "mapping.json"
        ready.unlink(missing_ok=True)
        start = time.monotonic()
        base = json.loads((source / "config.json").read_text())
        if len(self.layers) != base["num_hidden_layers"]:
            raise RuntimeError(f"incomplete layer set for {self.name}")
        widths = [self.width] * len(self.layers) if isinstance(self.width, int) else list(self.width)
        if len(widths) != len(self.layers):
            raise ValueError("Missing widths in dense student")
        if isinstance(self.width, int):
            base["intermediate_size"] = self.width
        else:
            base["intermediate_sizes"] = widths
        dump(output / "config.json", base)
        for f in (
            "generation_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "merges.txt",
            "vocab.json",
            "chat_template.jinja",
            "special_tokens_map.json",
        ):
            if (source / f).exists():
                shutil.copyfile(source / f, output / f)
        state = common | self.tensors
        params = sum(x.numel() for x in state.values())
        for i in self.layers:
            g, u, d = (state[k] for k in keys(i))
            if g.shape != u.shape or g.T.shape != d.shape or g.shape[0] != widths[i]:
                raise RuntimeError(f"invalid FFN size at layer {i}")
            if not all(torch.isfinite(x).all() for x in (g, u, d)):
                raise FloatingPointError(f"nonfinite FFN at layer {i}")
        path = output / "model.safetensors"
        temp = path.with_suffix(".tmp")
        save_file(state, temp, metadata={"format": "pt"})
        temp.replace(path)
        digest = file_hash(path)
        elapsed = time.monotonic() - start
        manifest = {
            "name": self.name,
            "parameters": params,
            "width": self.width,
            "shape": "dense",
            "config": cfg,
            "command": " ".join(sys.argv),
            "model_sha256": digest,
            "source": (
                json.loads((source / "source.json").read_text())
                if (source / "source.json").exists()
                else str(source)
            ),
            "layers_zero_based": self.layers,
            "calibration_segments": self.budget,
            "calibration_tokens": self.budget * cfg["sequence_length"],
            "calibration_raw_sha256": calib["sha256"] if calib else None,
            "forward_passes": calib["batches"] if calib else 0,
            "backward_steps": 0,
            "seconds_transform_including_shared_work": self.seconds,
            "seconds_statistics": calib["seconds"] if calib else 0.0,
            "seconds_export_and_hash": elapsed,
        }
        dump(ready, manifest)
        print("READY", self.name, params, digest, flush=True)
        return {k: v for k, v in manifest.items() if k not in ("layers_zero_based", "source", "config")}


def common_state(net):
    skip = {name for i in range(len(net.model.layers)) for name in keys(i)}
    if net.config.tie_word_embeddings:
        skip.add("lm_head.weight")
    return {k: v.cpu().contiguous() for k, v in net.state_dict().items() if k not in skip}


def dry_students(net, cfg, device):
    main = cfg["main_width"]
    widths = [main] + cfg["short_widths"]
    exports = {
        f"{width}_{tag}": Student(f"{width}_{tag}", width)
        for width in widths
        for tag in ("weight_weight", "norm")
    }
    for tag in ("weight_delete", "random", "lila", "fold"):
        name = f"{main}_{tag}"
        exports[name] = Student(name, main)
    for i, layer in enumerate(net.model.layers):
        g, u, d, gain = projections(layer, True)
        seed = cfg["seed"] + i
        start = clock(device)
        src, dst = candidates(g, u, seed, cfg["near"], cfg["random"])
        edges = score_edges(g, u, d, src, dst, gain, order=cfg["order"])
        shared = clock(device) - start
        for width in widths:
            start = clock(device)
            plan = selection(g, u, d, edges, width, seed=seed, gain=gain, order=cfg["order"])
            selection_time = clock(device) - start
            exports[f"{width}_weight_weight"].add(
                i, rewrite(g, u, d, plan), plan.export(), start, shared
            )
            if width == main:
                start = clock(device)
                exports[f"{main}_weight_delete"].add(
                    i,
                    keep_only(g, u, d, plan.keep),
                    {"keep": plan.keep.tolist()},
                    start,
                    shared + selection_time,
                )
            start = clock(device)
            # Sum of squared norms of the three linked slices.
            scores = g.float().square().sum(1) + u.float().square().sum(1) + d.float().square().sum(0)
            keep = scores.topk(width).indices.sort().values
            exports[f"{width}_norm"].add(i, keep_only(g, u, d, keep), {"keep": keep.tolist()}, start)
        start = clock(device)
        keep = (
            torch.randperm(
                len(g), generator=torch.Generator(device=device).manual_seed(seed), device=device
            )[:main]
            .sort()
            .values
        )
        exports[f"{main}_random"].add(i, keep_only(g, u, d, keep), {"keep": keep.tolist()}, start)
        start = clock(device)
        scores = lila_split(u, cfg["lila"]["rank"], cfg["lila"]["iterations"], seed)
        keep = scores.topk(main).indices.sort().values
        exports[f"{main}_lila"].add(i, keep_only(g, u, d, keep), {"keep": keep.tolist()}, start)
        start = clock(device)
        gf, uf, df, labels = folding(g, u, d, main, seed, cfg["fold_iterations"])
        exports[f"{main}_fold"].add(i, (gf, uf, df), {"clusters": labels.tolist()}, start)
        print("dry", i + 1, "of", len(net.model.layers), flush=True)
    return exports


def load_plans(output, width, device):
    def read(tag):
        file = output / f"{width}_{tag}" / "mapping.json"
        return json.loads(file.read_text())["layers_zero_based"]

    weight = read("weight_weight")
    norm = read("norm")

    def plan(row):
        return Plan(
            **{
                k: torch.tensor(v, device=device, dtype=torch.float64 if k == "coeff" else torch.long)
                for k, v in row.items()
            }
        )

    return {
        int(i): (plan(row), torch.tensor(norm[i]["keep"], device=device)) for i, row in weight.items()
    }


def calibrated_students(net, cfg, device, budget, teacher_h, plans):
    main = cfg["main_width"]
    options = [
        (main, tag) for tag in ("cal_cal", "cal_weight", "weight_cal", "weight_ridge", "norm_ridge")
    ]
    if budget == max(cfg["calibration"]):
        options.extend((w, "cal_cal") for w in cfg["short_widths"])
    exports = {f"{w}_{tag}{budget}": Student(f"{w}_{tag}{budget}", w, budget) for w, tag in options}
    for i, layer in enumerate(net.model.layers):
        g, u, d, gain = projections(layer, True)
        seed = cfg["seed"] + i
        start = clock(device)
        empirical = gram(teacher_h[i].to(device))
        duration_gram = clock(device) - start
        start = clock(device)
        src, dst = candidates(g, u, seed, cfg["near"], cfg["random"])
        cal = score_edges(g, u, d, src, dst, gain, gram=empirical)
        duration_edges = clock(device) - start
        fixed, norm = plans[i]
        for w, tag in options:
            start = clock(device)
            shared = duration_gram
            if tag in ("cal_cal", "cal_weight"):
                shared += duration_edges
                plan = selection(g, u, d, cal, w, seed=seed, gain=gain, gram=empirical)
                if tag == "cal_weight":
                    coeff = score_edges(
                        g, u, d, plan.src, plan.dst, gain, order=cfg["order"]
                    ).coefficient
                    plan = plan.with_coeff(coeff)
                tensors, meta = rewrite(g, u, d, plan), plan.export()
            elif tag == "weight_cal":
                coeff = score_edges(g, u, d, fixed.src, fixed.dst, gain, gram=empirical).coefficient
                plan = fixed.with_coeff(coeff)
                tensors, meta = rewrite(g, u, d, plan), plan.export()
            else:
                keep = fixed.keep if tag == "weight_ridge" else norm
                fit = ridge_down(d, empirical, keep, cfg["ridge_relative"])
                tensors, meta = (g[keep], u[keep], fit), {
                    "keep": keep.tolist(),
                    "ridge": cfg["ridge_relative"],
                }
            exports[f"{w}_{tag}{budget}"].add(i, tensors, meta, start, shared)
        del empirical
        print("cal", budget, i + 1, "of", len(net.model.layers), flush=True)
    return exports


@contextmanager
def _replace_ffn(net, state, ids, device, history, truth):
    handles = []
    for index in ids:
        g, u, d = (state[key].to(device) for key in keys(index))

        def hook(_module, inputs_, original, *, layer=index, gate=g, up=u, down=d):
            x = inputs_[0]
            new = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
            local = (new.float() - original.float()).square().sum()
            ref_x, ref_y = truth[layer]
            drift = (x.float() - ref_x.float()).square().sum()
            cumulative = (new.float() - ref_y.float()).square().sum()
            history[layer] += torch.stack(
                (
                    local,
                    original.float().square().sum(),
                    drift,
                    ref_x.float().square().sum(),
                    cumulative,
                    ref_y.float().square().sum(),
                )
            ).double()
            return new

        handles.append(net.model.layers[index].mlp.register_forward_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def partial(net, cfg, output, validation, batch, device):
    """Use the teacher as a functional host to vary widths within a model."""
    path = output / f'{cfg["main_width"]}_weight_weight' / "model.safetensors"
    state = load_file(path, device="cpu")
    tags = {
        "teacher": [],
        **{f"layers_{ids[0]}_{ids[-1]}": [i - 1 for i in ids] for ids in cfg["partial_layers"]},
        "all": list(range(len(net.model.layers))),
    }
    scores = defaultdict(list)
    histories = {
        name: defaultdict(lambda: torch.zeros(6, dtype=torch.float64, device=device)) for name in tags
    }

    def nll(x):
        hidden = net.model(input_ids=x, use_cache=False).last_hidden_state
        logits = net.lm_head(hidden[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2).float(), x[:, 1:], reduction="none")
        return loss.mean(1).tolist()

    for x in validation.split(batch):
        truth = {}

        def save(i):
            def hook(_module, inputs_, out):
                truth[i] = inputs_[0], out

            return hook

        handles = [layer.mlp.register_forward_hook(save(i)) for i, layer in enumerate(net.model.layers)]
        try:
            scores["teacher"].extend(nll(x))
        finally:
            for h in handles:
                h.remove()
        for tag, ids in tags.items():
            if not ids:
                continue
            with _replace_ffn(net, state, ids, device, histories[tag], truth):
                scores[tag].extend(nll(x))
    report = {}
    for tag in tags:
        info = {}
        for i, vec in histories[tag].items():
            local, base, drift, inp, end, out = vec.tolist()
            info[i + 1] = {
                "local_rel_mse": local / base,
                "input_rel_mse": drift / inp,
                "output_rel_mse": end / out,
            }
        report[tag] = {
            "doc_nll": scores[tag],
            "ppl": math.exp(sum(scores[tag]) / len(scores[tag])),
            "layers": info,
        }
    return report


@torch.inference_mode()
def run(args):
    cfg = json.loads(args.config.read_text())
    start = time.monotonic()
    net, tok = load("qwen", cfg, args.device)
    source = Path(cfg["models"]["qwen"]["path"])
    report = {
        "config": cfg,
        "command": " ".join(sys.argv),
        "load_seconds": clock(args.device) - start,
        "students": {},
    }
    common = common_state(net)

    def write_all(exports, metadata=None):
        for student in exports.values():
            report["students"][student.name] = student.save(args.output, common, cfg, source, metadata)
        exports.clear()

    if args.stage in ("all", "dry"):
        write_all(dry_students(net, cfg, args.device))
    if args.stage in ("all", "cal"):
        plans = load_plans(args.output, cfg["main_width"], args.device)
        train, _ = inputs(cfg, tok, "train", args.device)
        for n in cfg["calibration"]:
            t = clock(args.device)
            h = capture(net, list(range(len(net.model.layers))), train[:n], args.batch)
            stats = {
                "seconds": clock(args.device) - t,
                "batches": math.ceil(n / args.batch),
                "sha256": hashlib.sha256(train[:n].cpu().numpy().tobytes()).hexdigest(),
            }
            write_all(calibrated_students(net, cfg, args.device, n, h, plans), stats)
            del h
    if args.stage in ("all", "diagnose"):
        val, digest = inputs(cfg, tok, "validation", args.device)
        report["validation_sha256"] = digest
        report["depth"] = partial(net, cfg, args.output, val, args.batch, args.device)
        print({key: row["ppl"] for key, row in report["depth"].items()}, flush=True)
    report["total_seconds"] = clock(args.device) - start
    if torch.device(args.device).type == "cuda":
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(args.device)
        report["gpu"] = torch.cuda.get_device_name(args.device)
    dump(args.results / f"export-{args.stage}.json", report)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/s"))
    parser.add_argument("--stage", choices=("all", "dry", "cal", "diagnose"), default="all")
    run(parser.parse_args())
