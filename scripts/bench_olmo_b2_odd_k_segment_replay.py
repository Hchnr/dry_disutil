"""Test a vector-load, serial BF16 split-K kernel against the shipped odd-width path."""

import argparse
import ctypes
import fcntl
import json
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_decode_native_mean as decode
import probe_olmo_b2_odd_k_segments as boundary
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

ROOT, GPU = boundary.ROOT, boundary.GPU
LOCK = ROOT / "serial_cutlass_protocol.json"
LAYER_PLAN = {0: (927, 3, 256), 15: (2835, 4, 128), 31: (2279, 2, 256)}
SHAPE = (2, 1280, 4096)
SOURCE = Path("scripts/olmo_b2_odd_k_segment_replay.cu")
REFERENCE = decode.CompactOlmo3B2DecodeNativeMean
long, anchor, matched = decode.long, decode.anchor, decode.matched
WORKSPACE = 4096


def freeze(binary):
    prior = decode.freeze()
    files = (Path(__file__), SOURCE, boundary.LOCK, ROOT / "boundary_probe.json", decode.LOCK, binary)
    plan = {k: prior[k] for k in ("cases", "models", "readiness", "policy", "local_orders", "local_replays",
                                 "bootstrap_seed", "bootstrap_replicates", "rounds", "warmup",
                                 "request_upper_limit_percent")}
    plan |= {"source_sha256": {str(p): sha256(p) for p in files},
             "layer_plan": {str(i): list(v) for i,v in LAYER_PLAN.items()},
             "workspace_bytes_per_potential_projection": 4 * WORKSPACE,
             "hypothesis": "Preserve the observed native splits, CTA M/N shapes, m16n8k8 Tensor Core "
                           "operation and serial BF16 output. The public CUTLASS implementation vectorizes "
                           "contiguous BF16 operand loads with AlignmentA/B=8 while preserving odd C width. "
                           "The K tile is 64, consistent with the measured 1408/1024/2048 strides. "
                           "Retain native pad-free logical and physical weights. Do not time before raw "
                           "retained and repair coordinates and the post-RMS output match by BF16 bits. "
                           "Require all six real states bitwise; at least four local speedup intervals "
                           "must have their upper bound below -5% before testing the fixed three-layer "
                           "complete request. A shared-load isolated comparison cannot award the "
                           "full request gate. The original deployment and precision gates remain fixed."}
    if LOCK.exists():
        if json.loads(LOCK.read_text()) != plan:
            raise ValueError("The serial reduction hypothesis changed after freezing")
    else:
        save(LOCK, plan)
    return plan


class SegmentReplay:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.launch = self.library.segmented_k
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int

    def __call__(self, hidden, weight, spec):
        width, parts, tile = spec
        if (hidden.shape != SHAPE or weight.shape != (width, 4096) or hidden.dtype != torch.bfloat16
                or weight.dtype != hidden.dtype or weight.device != hidden.device
                or not hidden.is_contiguous() or not weight.is_contiguous() or not hidden.is_cuda):
            raise ValueError("Unexpected exact odd-K tensor geometry")
        output = hidden.new_empty((*SHAPE[:2], width))
        scratch = hidden.new_empty(WORKSPACE, dtype=torch.int32)
        result = self.launch(hidden.data_ptr(), weight.data_ptr(), output.data_ptr(), scratch.data_ptr(),
                             width, parts, tile, torch.cuda.current_stream(hidden.device).cuda_stream)
        if result != 0:
            raise RuntimeError(f"Cutlass segment kernel returned status {result}")
        return output

    @contextmanager
    def active(self, weights):
        original = F.linear

        def project(h, w, bias=None):
            spec = weights.get(id(w))
            if spec is None or h.shape != SHAPE:
                return original(h, w, bias)
            if bias is not None:
                raise ValueError("The frozen compact projection has no bias")
            return self(h, w, spec)

        with patch.object(F, "linear", project):
            yield


def toy(engine, device):
    torch.manual_seed(202612192056)
    h = torch.randn(SHAPE, device=device, dtype=torch.bfloat16)
    checks = {}
    for idx, spec in LAYER_PLAN.items():
        width = spec[0]
        w = h.new_empty((width, 4096)).normal_()
        prior, new = F.linear(h,w), engine(h,w,spec)
        checks[idx + 1] = {"different_bits": matched.bitwise(prior,new),
                           "elements": prior.numel(),
                           "max_abs": float((prior.float()-new.float()).abs().max())}
    return checks


def real_states(student, runtime, cpu):
    saved = {}

    def select(i, _module, args):
        saved[i] = args[0].detach().clone()

    with ExitStack() as ctx:
        ctx.enter_context(runtime.active())
        for i in LAYER_PLAN:
            projection = student.model.model.layers[i].self_attn.k_proj
            ctx.callback(projection.register_forward_pre_hook(partial(select,i)).remove)
        student.model(input_ids=long.old.prior.common.upload(cpu, student.model.device),
                      use_cache=False, logits_to_keep=1)
    if set(saved) != set(LAYER_PLAN):
        raise ValueError("Did not capture all frozen prefill layers")
    return saved


def local_check(engine, pair, hidden, spec):
    weight = pair.weights[1]
    old = F.linear(hidden, weight)
    new = engine(hidden, weight, spec)
    keep = pair.active[1]
    ref = pair.normalized(hidden)[1]
    with engine.active({id(weight): spec}):
        approx = pair.normalized(hidden)[1]
    difference = old.float() - new.float()
    return {"width": weight.shape[0], "raw_elements": old.numel(),
            "raw_kept_different_bits": matched.bitwise(old[..., :keep].contiguous(),new[..., :keep].contiguous()),
            "raw_tail_different_bits": matched.bitwise(old[..., keep:].contiguous(),new[..., keep:].contiguous()),
            "normalized_different_bits": matched.bitwise(ref, approx),
            "raw_max_abs": float(difference.abs().max()),
            "raw_numeric_differences": int(difference.count_nonzero()),
            "raw_relative_l2": float(difference.norm() / old.float().norm())}


@torch.inference_mode()
def run(plan, binary):
    with Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease").open("r+") as lease, patch.object(long.old, "GPU", GPU):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = ROOT / "serial_cutlass_gpu5"
        output.mkdir(exist_ok=False)
        with patch.object(long.old, "LOCK", LOCK):
            ready = long.old.readiness(output / "readiness.json", plan["readiness"])
        device = torch.device(f"cuda:{GPU}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        engine = SegmentReplay(binary)
        path = output / "result.json"
        synthetic = toy(engine, device)
        result = {"protocol_sha256": sha256(LOCK), "synthetic_arithmetic": synthetic,
                  "readiness_qualified": ready["eligible"]}
        save(path, result)
        print("synthetic", synthetic, flush=True)
        role = long.old.ROLES[1]
        student = long.current.Weight(role, plan["models"][role], device)
        states, proof = {}, {}
        with olmo_layer_rope(student.model), decode.use_signed_rotary_restore():
            student.install(True)
            runtime = REFERENCE(student.model)
            for cohort, case in plan["cases"].items():
                cpu, _ = long.current.tensor_inputs(case, 2, device)
                states[cohort] = real_states(student, runtime, cpu)
                proof[cohort] = {i+1: local_check(engine, runtime.pairs[i], x, LAYER_PLAN[i])
                                 for i,x in states[cohort].items()}
                print("real", cohort, proof[cohort], flush=True)
            passed = all(row["raw_kept_different_bits"] == row["raw_tail_different_bits"]
                         == row["normalized_different_bits"] == 0 for subset in proof.values() for row in subset.values())
            result.update(real_projection_gate=passed, real_checks=proof)
            save(path, result)
            if not passed:
                return
            local = {}
            with long.process_samples(GPU, output / "local_processes.jsonl"):
                for cohort, by_layer in states.items():
                    local[cohort] = {}
                    for i,x in by_layer.items():
                        a = partial(F.linear, x, runtime.pairs[i].weights[1])
                        b = partial(engine, x, runtime.pairs[i].weights[1], LAYER_PLAN[i])
                        g_a, y_a = decode.capture(a,device)
                        g_b, y_b = decode.capture(b,device)
                        if matched.bitwise(y_a,y_b):
                            raise ValueError("The captured odd shape did not preserve prior projection bits")
                        local[cohort][i+1] = decode.sample_local({"A":g_a,"B":g_b},plan)
            result["paired_local"] = local
            result["local_speed_gate"] = sum(v["paired_ci95_percent"][1] < -5.0
                                             for c in local.values() for v in c.values()) >= 4
            save(path,result)
            if not result["local_speed_gate"]:
                return

            class Candidate(REFERENCE):
                @contextmanager
                def active(self):
                    weight_map = {id(self.pairs[i].weights[1]): spec for i,spec in LAYER_PLAN.items()}
                    with super().active(), engine.active(weight_map):
                        yield

            case = plan["cases"]["pg19"]
            cpu,suffix = long.current.tensor_inputs(case,2,device)
            mirror = cpu.flip(0).contiguous().pin_memory()
            teacher = long.current.Weight("teacher", plan["models"]["teacher"], device)
            with olmo_layer_rope(teacher.model):
                graphs = {"teacher": anchor.HandoffGraph(teacher,cpu,mirror,plan["policy"],attached=True)}
                for key, variant in (("original", REFERENCE), ("grouped", Candidate)):
                    with patch.object(anchor,"CompactOlmo3B2Pairs",variant):
                        graphs[key] = anchor.HandoffGraph(student,cpu,mirror,plan["policy"],attached=True)
                exact, data = matched.proof(graphs,cpu,suffix,case["length"])
                result.update(bitwise_gate=exact, full_proof=data, capture={k:g.creation for k,g in graphs.items()})
                save(path,result)
                if exact and ready["eligible"]:
                    with long.process_samples(GPU,output / "request_processes.jsonl"):
                        result["timing"] = matched.measure(plan,graphs,data,cpu,suffix,output,GPU)
                    save(path,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","run"))
    parser.add_argument("--binary", type=Path,
                        default=Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments/segment_replay.so"))
    args = parser.parse_args()
    frozen = freeze(args.binary)
    print("serial reduction protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(frozen,args.binary)
