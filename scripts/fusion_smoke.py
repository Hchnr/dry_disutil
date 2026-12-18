"""Full-size synthetic Olmo3 layer smoke test, separate from real evaluations."""

import argparse
import time

import torch

from drydistill.fusion import FFN, score_pairs, plan_summary, materialize, allocate, double_width
from drydistill.fusion_baselines import merge_tensor, trim_plan
from drydistill.fusion_probe import run_ffn


def main(device):
    torch.manual_seed(17)
    torch.cuda.set_device(device)
    d, m = 4096, 11008

    def rand(*size):
        return torch.randn(*size, device=device) * 0.015625

    a = FFN(*(rand(*s).bfloat16() for s in [(m, d), (m, d), (d, m)]))
    b = FFN(*((w.float() + rand(*w.shape) * 0.04).bfloat16() for w in a))
    torch.cuda.synchronize()
    t0 = time.monotonic()
    s = score_pairs(a, b)
    x = rand(8, d) * 64
    target = (run_ffn(a, x) + run_ffn(b, x)) * 0.5
    for k in ("double", "pair", "allocate", "random", "small_joint"):
        if k == "double":
            y = double_width(a, b)
            summ = {}

            # The FP32 concatenated matmul and two shorter products can
            # accumulate differently. Check algebra separately in FP64.
            def exact(q):
                return torch.nn.functional.linear(
                    torch.nn.functional.silu(x.double() @ q.gate.double().T) * (x.double() @ q.up.double().T),
                    q.down.double(),
                )

            err64 = ((exact(y) - (exact(a) + exact(b)) * 0.5).norm() / target.norm()).item()
            print("double pre_pair_relative_l2_fp64", err64)
            assert err64 < 1.0e-11
        else:
            slots = (
                torch.ones(m, dtype=torch.int8, device=device)
                if k == "pair"
                else allocate(
                    s, 10240 if k == "small_joint" else m, random_seed=17 if k == "random" else None
                )
            )
            y = materialize(a, b, s, slots)
            summ = plan_summary(s, slots)
        err = ((run_ffn(y, x) - target).norm() / target.norm()).item()
        print(k, "pre_pair_relative_l2_fp32", err, summ)
        assert err < 1.0e-4 if k == "double" else err < 1
        del y
    print("FFN elapsed", time.monotonic() - t0)
    for shape in [(4096, 4096), (11008, 4096), (4096, 11008)]:
        base = rand(*shape).bfloat16()
        a, b = [(base.float() + rand(*shape) * 0.04).bfloat16() for _ in range(2)]
        trimmed = tuple(trim_plan(lambda: iter([w.float() - base.float()])) for w in (a, b))
        for name in ("mean", "task", "ties", "tsv", "actmat"):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            val = merge_tensor(name, "mlp.gate_proj.weight", a, b, base, trimmed)
            assert val.isfinite().all()
            print(
                name, shape, time.monotonic() - t0, "seconds", torch.cuda.max_memory_allocated() / 1.0e9, "GB"
            )
            del val
        print("trim selected", [tr.selected for tr in trimmed])
        assert all(tr.selected == int(base.numel() * 0.2) for tr in trimmed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    main(torch.device(parser.parse_args().device))
