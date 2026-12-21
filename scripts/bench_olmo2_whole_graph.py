"""Audit an opt-in fixed-KV whole-model CUDA Graph for two OLMo 2 checkpoints."""
import argparse
import json
import os
from contextlib import nullcontext
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import flash_attn
import numpy as np
import torch
import transformers
from bench_olmo2_physical_qk_request import PLAN as REQUEST_PLAN, freeze as request_freeze
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_physical_qk_alignment import SOURCE, TARGET, read, seal, verify
from olmo2_plane_validation import load_checkpoint

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_decode import Decoder, rotary_tables

ROOT = Path("reports/query_compact/olmo2_whole_graph")
PLAN = ROOT / "protocol.json"
RESULT = ROOT / "comparison.json"
PATHS = {"teacher": SOURCE, "physical": TARGET}
ROLES = tuple(PATHS)
STEPS = 64
CONTEXT = 2112
ROUNDS = 6
ERROR_CAP = 0.06
WORKSPACE = ":4096:8"


def file_sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def freeze():
    parent, texts = request_freeze()
    keys = ("scripts/olmo2_plane_validation.py", "src/drydistill/olmo_decode.py",
            "src/drydistill/olmo_rope.py", "src/drydistill/query_compact.py",
            "src/drydistill/compact_projection_prefill.py")
    result = seal(PLAN, {
        "parent_request_protocol_sha256": sha256(REQUEST_PLAN),
        "source": {name: sha256(name) for name in (*keys, str(Path(__file__).relative_to(Path.cwd()))
                   if Path(__file__).is_absolute() else __file__)},
        "checkpoint_receipts": {r: parent["checkpoints"][r] for r in ROLES},
        "fixed_prompt_and_suffix": parent["prompt_and_suffix_sha256"],
        "batch": 1, "context_capacity": CONTEXT, "steps": STEPS, "rounds": ROUNDS,
        "warmups": 1, "fixed_runtime": "Original full Olmo2 RoPE, BF16, FlashAttention cache, 1 CUDA Graph for each entire incremental step",
        "prefill_scope": {"teacher": "FlashAttention and native dense projections",
                          "physical": "FlashAttention and original unpadded Triton Q/K row restoration"},
        "precision_reference": "Unmodified native SDPA plus DynamicCache; all 65 full-vocabulary vectors at the identical forced path and two independent free-generating 64-token sequences per model and prefix.",
        "admission": "Both sources, both cases: finite, each forced full-vocabulary relative L2 < 0.06, and the first whole graph increment exactly equals the same uncaptured Flash increment. "
                     "Free-generation mismatches are measured and disclosed separately. Timings use fixed identical corpus token IDs.",
        "request_scope": "Prefill, 64 graph steps with device-to-device token and position copies, one final synchronization. "
                         "Exclude model load, capture, corpus tokenization, host-to-device inputs and output materialization. Compare both models with exactly this scope.",
        "deterministic_cuda": True, "cublas_workspace_config": WORKSPACE,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "torch": torch.__version__, "transformers": transformers.__version__, "flash_attn": flash_attn.__version__,
    })
    return result, texts


class Olmo2Decoder(Decoder):
    """Keep the repo decoder's math and build static buffers for only this OLMo 2 case."""

    @torch.inference_mode()
    def __init__(self, model):
        cfg = model.config
        self.device = model.device
        self.model = model
        self.batch, self.context = 1, CONTEXT
        rotary = model.model.rotary_emb
        if (cfg.model_type != "olmo2" or cfg._attn_implementation != "sdpa"
            or rotary.rope_type != "default" or float(rotary.attention_scaling) != 1.0
            or cfg.attention_bias or model.training or model.dtype != torch.bfloat16 or self.device.type != "cuda"
            or CONTEXT >= cfg.max_position_embeddings):
            raise ValueError(f"Expected native unscaled full-RoPE BF16 OLMo 2, got "
                             f"{cfg.model_type}, {cfg._attn_implementation}, {rotary.rope_type}, "
                             f"{rotary.attention_scaling}, bias={cfg.attention_bias}, training={model.training}, "
                             f"{model.dtype}, {model.device}, max_context={cfg.max_position_embeddings}")
        self.layer_rope = False
        self.attend = flash_attn.flash_attn_with_kvcache
        dim = cfg.hidden_size // cfg.num_attention_heads
        self.cache = [torch.empty((2, 1, CONTEXT, cfg.num_key_value_heads, dim), dtype=model.dtype, device=self.device)
                      for layer in model.model.layers]
        self.token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.position = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.slots = torch.zeros(1, dtype=torch.int32, device=self.device)
        positions = torch.arange(CONTEXT, device=self.device)[None]
        self.rope, self.local_rope = rotary_tables(model, model.model.embed_tokens(self.token), positions, False)
        side = torch.cuda.Stream(device=self.device)
        caller = torch.cuda.current_stream(self.device)
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            for _ in range(3):
                self._step()
        caller.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.logits = self.forward(self.token, self.slots, self.position)
            self.output = self.logits.argmax(-1)

    def replay(self, token, position):
        self.token.copy_(token)
        self.position.copy_(position)
        self.graph.replay()


def checkpoint(role, device, frozen):
    model_path = PATHS[role]
    path = model_path / ("source.json" if role == "teacher" else "mapping.json")
    verify(path, frozen["checkpoint_receipts"][role])
    recorded = read(path)
    files = ({item["path"]: item["lfs"]["oid"] for item in recorded["entries"] if item["path"].endswith(".safetensors")}
             if role == "teacher" else {"model.safetensors": recorded["model_sha256"]})
    print("verifying checkpoint", role, flush=True)
    for name, expected in files.items():
        if file_sha(model_path / name) != expected:
            raise ValueError(f"Checkpoint shard changed: {name}")
    model = load_checkpoint(model_path, device)
    print("loaded", role, sum(p.numel() for p in model.parameters()), flush=True)
    return model


def stock_forced(model, prefix, tokens):
    out = model(prefix, use_cache=True, logits_to_keep=1)
    observed = [out.logits[:, -1].float()]
    for token in tokens:
        out = model(token, use_cache=True, past_key_values=out.past_key_values, logits_to_keep=1)
        observed.append(out.logits[:, -1].float())
    return torch.cat(observed)


def stock_free(model, prefix):
    out = model(prefix, use_cache=True, logits_to_keep=1)
    ids = [out.logits[:, -1].argmax(-1)]
    for _ in range(STEPS-1):
        out = model(ids[-1][:, None], use_cache=True, past_key_values=out.past_key_values, logits_to_keep=1)
        ids.append(out.logits[:, -1].argmax(-1))
    return torch.cat(ids).tolist()


def comparison(model, decoder, prefill_scope, names, prompt, tokens, positions):
    reference = stock_forced(model, prompt, tokens)
    with prefill_scope():
        pre = decoder.prefill([names], [0]).float()
    # Recompute the first continuation from the same existing KV prefix with no graph.
    first_eager = decoder.forward(tokens[0], decoder.slots, positions[0]).clone()
    decoder.replay(tokens[0], positions[0])
    first_graph = decoder.logits.clone()
    observed = [pre, first_graph.float()]
    for token, position in zip(tokens[1:], positions[1:], strict=True):
        decoder.replay(token, position)
        observed.append(decoder.logits.clone().float())
    actual = torch.cat(observed)
    diff = actual - reference
    relative = diff.norm(dim=1) / reference.norm(dim=1).clamp_min(1e-30)
    maxima = diff.abs().amax(dim=1)
    forced_match = actual.argmax(-1) == reference.argmax(-1)
    with prefill_scope():
        next_id = decoder.prefill([names], [0]).argmax(-1)
    free = [next_id]
    for position in positions[:-1]:
        decoder.replay(free[-1][:, None], position)
        free.append(decoder.output.clone())
    direct_free = torch.cat(free).tolist()
    official_free = stock_free(model, prompt)
    differing = [i+1 for i,(a,b) in enumerate(zip(direct_free, official_free, strict=True)) if a != b]
    good = bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
    exact = first_graph.equal(first_eager)
    return {
        "admissible": good and exact and float(relative.max()) < ERROR_CAP,
        "prefill_relative_l2": float(relative[0]), "forced_max_relative_l2": float(relative.max()),
        "forced_max_absolute": float(maxima.max()), "forced_relative_l2": relative.tolist(),
        "forced_max_absolute_by_position": maxima.tolist(), "forced_top1_match_by_position": forced_match.tolist(),
        "stock_vs_graph_forced_top1_matches": int(forced_match.sum()), "forced_positions": len(reference),
        "graph_vs_eager_first_increment_bitwise_equal": exact,
        "graph_vs_eager_first_increment_max_abs": float((first_graph.float()-first_eager.float()).abs().max()),
        "free_exact": not differing, "free_different_positions": differing,
        "stock_free_ids": official_free, "graph_free_ids": direct_free,
    }


def measure(decoder, scope, prefix, tokens, positions):
    device = decoder.device
    torch.cuda.synchronize(device)
    start, mid, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    wall = perf_counter()
    start.record()
    with scope():
        decoder.prefill([prefix], [0])
    mid.record()
    for token, position in zip(tokens, positions, strict=True):
        decoder.replay(token, position)
    end.record()
    end.synchronize()
    elapsed = (perf_counter() - wall) * 1000
    return {"prefill_cuda_ms": start.elapsed_time(mid), "decode_cuda_ms_per_step": mid.elapsed_time(end)/STEPS,
            "request_cuda_ms": start.elapsed_time(end), "request_wall_ms": elapsed}


def timing(rounds):
    rng = np.random.default_rng(20261219)
    samples = rng.integers(len(rounds), size=(10_000,len(rounds)))
    result = {}
    for key in ("prefill_cuda_ms", "decode_cuda_ms_per_step", "request_cuda_ms", "request_wall_ms"):
        a,b = [np.asarray([r[k][key] for r in rounds]) for k in ROLES]
        x,y = float(np.median(a)),float(np.median(b))
        bootstrap = 100*(np.median(b[samples],axis=1)/np.median(a[samples],axis=1)-1)
        result[key] = {"teacher": x, "physical": y, "physical_vs_teacher_percent": 100*(y/x-1),
                       "paired_95_percent": np.quantile(bootstrap, [0.025,0.975]).tolist()}
    return result


@torch.inference_mode()
def run(device):
    fixed, entries = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    models = {role:checkpoint(role, device, fixed) for role in ROLES}
    decoders = {role:Olmo2Decoder(model) for role,model in models.items()}
    scopes = {"teacher":nullcontext, "physical":CompactPrefillRows(models["physical"]).active}
    output = {"protocol_sha256": sha256(PLAN), "gpu_start": gpu_snapshot(device), "cases": {},
              "static_kv_bytes": {r:sum(x.numel()*x.element_size() for x in d.cache) for r,d in decoders.items()},
              "model_parameters": {r:sum(p.numel() for p in m.parameters()) for r,m in models.items()}}
    tensor_inputs = {}
    for name,(prefix,suffix) in entries.items():
        if len(prefix)+len(suffix) > CONTEXT:
            raise ValueError("The fixed continuation exceeds static cache capacity")
        inp = torch.tensor([prefix], device=device)
        forced = torch.tensor(suffix, device=device).view(STEPS,1,1)
        positions = torch.arange(len(prefix),len(prefix)+STEPS,dtype=torch.int32,device=device).view(STEPS,1)
        tensor_inputs[name] = (prefix, forced,positions)
        result = {}
        output["cases"][name] = {"prefix_length": len(prefix), "same_weight_precision": result}
        for role in ROLES:
            result[role] = comparison(models[role],decoders[role],scopes[role],prefix,inp,forced,positions)
            audit = result[role]
            print("precision",name,role,audit["prefill_relative_l2"],audit["forced_max_relative_l2"],
                  audit["stock_vs_graph_forced_top1_matches"],audit["free_different_positions"],
                  audit["graph_vs_eager_first_increment_bitwise_equal"],flush=True)
            save(RESULT,output)
    admitted = all(a["admissible"] for case in output["cases"].values() for a in case["same_weight_precision"].values())
    output["allowed_timing"] = admitted
    if not admitted:
        output["gpu_end"] = gpu_snapshot(device)
        save(RESULT,output)
        print("Whole-model timings gated off by the frozen runtime precision check",flush=True)
        return
    for name, (prefix,tokens,positions) in tensor_inputs.items():
        trials = []
        for i in range(-1,ROUNDS):
            order = ROLES if i%2==0 else tuple(reversed(ROLES))
            values = {r:measure(decoders[r],scopes[r],prefix,tokens,positions) for r in order}
            if i>=0:
                trials.append(values)
        output["cases"][name].update(timing=timing(trials),trials=trials)
        print(name,output["cases"][name]["timing"],flush=True)
        save(RESULT,output)
    output["gpu_end"] = gpu_snapshot(device)
    save(RESULT,output)
    print("complete", sha256(RESULT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze","run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.step == "freeze":
        freeze()
        print(sha256(PLAN))
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == WORKSPACE:
        run(torch.device(args.device))
    else:
        raise ValueError("Use the fixed CUDA workspace configuration")
