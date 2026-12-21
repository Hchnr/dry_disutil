"""Trade SwiGLU width against down rank at the original 10.03% budget."""

import argparse
import fcntl
import gc
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import score_qwen05b_shared_swiglu as previous
import torch
from compression_nll import load_checkpoint
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.factor_repair import refit_down
from drydistill.qwen_ffn_shared_factors import symmetric_basis
from drydistill.single_export import common_state
from drydistill.single_probe import inputs

REPORT = previous.REPORT / "down_factor_hybrid"
WORK = previous.WORK / "down_factor_hybrid"
SHAPES = ((4224, 672), (4736, 448))
RIDGE = 0.1


class DownFactorSwiGLU(nn.Module):
    def __init__(self, width, channels, rank):
        super().__init__()
        self.gate_proj = nn.Linear(width, channels, bias=False)
        self.up_proj = nn.Linear(width, channels, bias=False)
        self.output_factor = nn.Linear(channels, rank, bias=False)
        self.down_proj = nn.Linear(rank, width, bias=False)

    def forward(self, inputs):
        hidden = F.silu(self.gate_proj(inputs)) * self.up_proj(inputs)
        return self.down_proj(self.output_factor(hidden))


def freeze():
    parent_path = previous.REPORT / "protocol.json"
    parent = json.loads(parent_path.read_text())
    diagnostic = previous.REPORT / "factor_side_diagnosis" / "result.json"
    assert previous.input_files(previous.SOURCE) == parent["artifacts"]["teacher"]
    config = json.loads(Path("configs/single.json").read_text())
    config["calibration"] = [4]
    tokenizer = Tokenizer.from_file(str(previous.SOURCE / "tokenizer.json"))
    tokens, digest = inputs(config, tokenizer, "train", "cpu")
    if digest != parent["calibration"]["input_sha256"]:
        raise ValueError("The hybrid no longer uses the exact parent calibration")
    protocol = {
        "code_sha256": sha256(Path(__file__)), "parent_sha256": sha256(parent_path),
        "diagnostic_sha256": sha256(diagnostic), "calibration": parent["calibration"],
        "shapes": [{"channels": width, "down_rank": rank} for width, rank in SHAPES],
        "physical_parameters": previous.TARGET, "ridge": RIDGE,
        "selection": "Project the teacher down columns into its output activation eigenspace. Select channels "
                     "by native gate-product energy times projected column energy. Compare direct slices to "
                     "a sample-space ridge centered on the same retained projected down factor.",
        "gate": "The refit must beat the old same-parameter variable KL reference on both fixed development "
                "groups (paired 95% upper < 1). Quality eligibility still requires upper <= 1.05 vs teacher.",
    }
    REPORT.mkdir(exist_ok=True)
    frozen = REPORT / "protocol.json"
    if frozen.exists() and json.loads(frozen.read_text()) != protocol:
        raise ValueError("A frozen hybrid input changed")
    if not frozen.exists():
        save(frozen, protocol)
    return parent, tokenizer, tokens


def collect_activations(net, tokens):
    hidden, output = {}, {}

    def capture_input(index):
        def hook(_module, args):
            hidden[index] = args[0].flatten(0, 1)

        return hook

    def capture_output(index):
        def hook(_module, _args, result):
            output[index] = result.flatten(0, 1)

        return hook

    with ExitStack() as callbacks:
        for i, layer in enumerate(net.model.layers):
            callbacks.callback(layer.mlp.down_proj.register_forward_pre_hook(capture_input(i)).remove)
            callbacks.callback(layer.mlp.down_proj.register_forward_hook(capture_output(i)).remove)
        net.model(input_ids=tokens, use_cache=False)
    return [(hidden[i], output[i]) for i in range(len(net.model.layers))]


def load_hybrid(path, device):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    shape = config.hybrid_down_factors
    with torch.device("meta"):
        net = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        for layer in net.model.layers:
            layer.mlp = DownFactorSwiGLU(config.hidden_size, shape["channels"], shape["down_rank"])
    tensors = load_file(str(path / "model.safetensors"), device=str(device))
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
    net.load_state_dict(tensors, strict=True, assign=True)
    net.model.rotary_emb = type(net.model.rotary_emb)(config, device=device)
    net.tie_weights()
    if (sum(p.numel() for p in net.parameters()) != previous.TARGET
            or net.get_output_embeddings().weight is not net.get_input_embeddings().weight):
        raise ValueError("Reload changed the budget or tying")
    return net.eval()


def export(net, activations):
    state = common_state(net)
    outputs = {}
    for channels, rank in SHAPES:
        direct = state.copy()
        folded = state.copy()
        local = []
        for i, (layer, (h, y)) in enumerate(zip(net.model.layers, activations, strict=True)):
            y32 = y.float()
            basis = symmetric_basis(y32.T @ y32 / len(y32), rank)
            projected = basis.T @ layer.mlp.down_proj.weight.float()
            scores = h.float().square().mean(0) * projected.square().sum(0)
            keep = scores.topk(channels).indices.sort().values
            h_kept = h.index_select(1, keep)
            prior = projected.index_select(1, keep).bfloat16().contiguous()
            target = y32 @ basis
            refit = refit_down(h_kept, target, prior, RIDGE)
            pre_error = (F.linear(h_kept, prior).float() - target).square().sum()
            post_error = (F.linear(h_kept, refit).float() - target).square().sum()
            local.append(float(post_error / pre_error.clamp_min(1e-20)))
            key = f"model.layers.{i}.mlp."
            common = {key + "gate_proj.weight": layer.mlp.gate_proj.weight[keep].cpu().contiguous(),
                      key + "up_proj.weight": layer.mlp.up_proj.weight[keep].cpu().contiguous(),
                      key + "down_proj.weight": basis.bfloat16().cpu().contiguous()}
            direct.update(common)
            folded.update(common)
            direct[key + "output_factor.weight"] = prior.cpu()
            folded[key + "output_factor.weight"] = refit.cpu()
        config = json.loads((previous.SOURCE / "config.json").read_text())
        config["hybrid_down_factors"] = {"channels": channels, "down_rank": rank}
        for arm, full in (("direct", direct), ("refit", folded)):
            if sum(t.numel() for t in full.values()) != previous.TARGET:
                raise ValueError("The hybrid is off-budget")
            name = f"width{channels}_rank{rank}_{arm}"
            path = WORK / name
            path.mkdir(parents=True, exist_ok=True)
            for filename in ("tokenizer.json", "tokenizer_config.json", "generation_config.json",
                             "vocab.json", "merges.txt"):
                shutil.copyfile(previous.SOURCE / filename, path / filename)
            save(path / "config.json", config)
            target_file = path / "model.safetensors"
            temp = target_file.with_suffix(".part")
            save_file(full, temp, metadata={"format": "pt"})
            temp.replace(target_file)
            receipt = {"parameters": previous.TARGET, "weight_sha256": sha256(target_file),
                       "protocol_sha256": sha256(REPORT / "protocol.json"),
                       "per_layer_refit_calibration_relative_squared_error": local}
            save(path / "mapping.json", receipt)
            outputs[name] = (path, receipt)
            print("Exported", name, flush=True)
    return outputs


@torch.inference_mode()
def run(device):
    parent, tokenizer, tokens = freeze()
    teacher = load_checkpoint(previous.SOURCE, device)
    models = export(teacher, collect_activations(teacher, tokens.to(device)))
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    config = parent["score"]
    prepared = {task: task_inputs(Path(folder), task, tokenizer, {"context_length": config["context"]},
                                  config, limit) for folder, task, limit in previous.SCORING}
    old_base = {task: json.loads((previous.REPORT / f"{task}_teacher.json").read_text()) for task in prepared}
    old_kl = {task: json.loads((previous.REPORT / f"{task}_old_variable_kl.json").read_text()) for task in prepared}
    metrics = {}
    for name, (path, receipt) in models.items():
        model = load_hybrid(path, device)
        result = {}
        for task, batches in prepared.items():
            rows = score_task(model, batches, config["logits_chunk"], config["fused"])
            save(REPORT / f"{task}_{name}.json", rows)
            result[task] = {"vs_teacher": previous.paired(rows, old_base[task], config),
                            "vs_old_variable_kl": previous.paired(rows, old_kl[task], config)}
            print(name, task, result[task], flush=True)
        metrics[name] = {"receipt": receipt, "paired": result,
                         "beats_old": all(row["vs_old_variable_kl"]["ci95"][1] < 1 for row in result.values()),
                         "teacher_gate": all(row["vs_teacher"]["ci95"][1] <= 1.05 for row in result.values())}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "arms": metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (previous.WORK.parent / f"cuda{args.device}.lease").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)
