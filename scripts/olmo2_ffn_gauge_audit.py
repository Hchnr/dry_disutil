"""Test whether FFN weight rankings survive a function-preserving binary rescaling."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import safe_open
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.single_probe import dump


def selection(score, count):
    return set(score.argsort(stable=True)[:count].tolist())


def ffn(gate, up, down, hidden):
    return F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down)


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    base = Path(plan['base'])
    artifact = base / 'model.safetensors'
    recorded = json.loads((base / 'mapping.json').read_text())
    if sha256(artifact) != recorded['model_sha256']:
        raise ValueError('The original Q/K checkpoint changed')
    config = json.loads((base / 'config.json').read_text())
    ranking_rng = torch.Generator().manual_seed(args.seed)
    feature_rng = torch.Generator().manual_seed(args.seed + 1)
    selected_layers = (1, 8, 16, 32)
    by_layer = []
    with safe_open(artifact, framework='pt', device='cpu') as source:
        for layer in range(config['num_hidden_layers']):
            prefix = f'model.layers.{layer}.mlp.'
            gate, up, down = (source.get_tensor(prefix + name + '_proj.weight') for name in ('gate', 'up', 'down'))
            exponent = torch.randint(-2, 3, (up.shape[0],), generator=ranking_rng)
            scale = 2.0 ** exponent
            gate2, up2, down2 = (w.double().square().sum(dim) for w, dim in ((gate, 1), (up, 1), (down, 0)))
            scaled_up2, scaled_down2 = up2 * scale.square(), down2 / scale.square()
            before = selection(gate2 + up2 + down2, plan['removed_per_layer'])
            after = selection(gate2 + scaled_up2 + scaled_down2, plan['removed_per_layer'])
            balanced = selection(gate2 + 2 * (up2 * down2).sqrt(), plan['removed_per_layer'])
            balanced_scaled = selection(gate2 + 2 * (scaled_up2 * scaled_down2).sqrt(), plan['removed_per_layer'])
            row = {'layer': layer + 1, 'raw_norm_overlap': len(before & after),
                   'balanced_norm_overlap': len(balanced & balanced_scaled), 'removed': len(before)}
            if layer + 1 in selected_layers:
                gate, up, down = (value.bfloat16() for value in (gate, up, down))
                hidden = torch.randn(8, up.shape[1], generator=feature_rng).bfloat16()
                reference = ffn(gate, up, down, hidden)
                scaled = ffn(gate, (up * scale[:, None]).bfloat16(), (down / scale[None, :]).bfloat16(), hidden)
                row.update(output_values=reference.numel(), exact_output_values=int((reference == scaled).sum()),
                           max_output_error=float((reference - scaled).abs().max()))
            by_layer.append(row)
    dump(args.output, {'plan_sha256': sha256(args.plan), 'base_model_sha256': recorded['model_sha256'],
                       'seed': args.seed, 'rescaling': 'Independent c=2^j for j uniform in -2,-1,0,1,2; '
                       'scale up rows by c and down columns by 1/c. No data or full-model forwards.',
                       'layers': by_layer})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('reports/query_compact/olmo2_ffn_gaussian_fold/plan.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/query_compact/olmo2_ffn_gauge_audit.json'))
    parser.add_argument('--seed', type=int, default=20261218)
    run(parser.parse_args())
