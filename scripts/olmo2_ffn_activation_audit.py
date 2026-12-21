"""Replay the same OLMo 2 activations under the frozen equal-width FFN masks."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from olmo2_plane_validation import load_checkpoint
from query_projected_plane_gram import verified_corpus
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.single_probe import dump


def rms(output, gain, epsilon):
    normalizer = (output.square().mean(-1, keepdim=True) + epsilon).rsqrt()
    return output * normalizer * gain


def stratify(energy, split):
    return torch.stack((energy[0], energy[1:split].sum(), energy[split:].sum()))


def branch_measure(hook, width, layer, layer_masks, result, split):
    def collect(module, arguments, _):
        activations = arguments[0][0].float()
        weight = module.weight.float()
        if weight.shape[1] != width or activations.shape[-1] != width:
            raise ValueError('This audit must capture the complete teacher FFN')
        normalizer = hook.post_feedforward_layernorm
        gain = normalizer.weight.float()
        y = F.linear(activations, weight)
        base = rms(y, gain, normalizer.variance_epsilon)
        diagonal = activations.square() * weight.square().sum(0)
        output_scale = stratify(base.square().sum(-1), split)
        energy_scale = stratify(diagonal.sum(-1), split)
        values = {}
        for alias, mask in layer_masks.items():
            inverse = F.linear(activations.index_select(-1, mask), weight.index_select(-1, mask))
            after = rms(y - inverse, gain, normalizer.variance_epsilon)
            out_error = stratify((after - base).square().sum(-1), split)
            cut_energy = stratify(diagonal.index_select(-1, mask).sum(-1), split)
            values[alias] = {'removed_channel_energy': cut_energy.tolist(), 'post_rms_error': out_error.tolist()}
        result[layer] = {'post_rms_output_energy': output_scale.tolist(), 'channel_energy': energy_scale.tolist(),
                         'groups': {'first': 1, 'early': split-1, 'body': len(activations)-split},
                         'masks': values}

    return collect


def aggregate(records, names):
    summary = {}
    for scope, docs in (('pooled', records.keys()), *((key, (key,)) for key in records)):
        rows = [row for name in docs for row in records[name]]
        summaries = {}
        for i, group in enumerate(('first', 'early', 'body')):
            output_energy = sum(row['post_rms_output_energy'][i] for row in rows)
            channel_energy = sum(row['channel_energy'][i] for row in rows)
            summaries[group] = {alias: {'removed_channel_energy_percent':
                                        100 * sum(row['masks'][alias]['removed_channel_energy'][i]
                                                  for row in rows) / channel_energy,
                                        'post_rms_error_percent': 100 * sum(row['masks'][alias]['post_rms_error'][i]
                                                                           for row in rows) / output_energy}
                                for alias in names}
        summary[scope] = summaries
    return summary


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    teacher = Path(plan['teacher'])
    if sha256(teacher / 'source.json') != plan['source_sha256'] or sha256(teacher / 'tokenizer.json') != plan['tokenizer_sha256']:
        raise ValueError('The teacher or tokenizer changed')
    tokenizer = Tokenizer.from_file(str(teacher / 'tokenizer.json'))
    documents = dict(verified_corpus(Path(plan['training_corpus']), tokenizer, plan))
    by_layer = [{} for _ in range(plan['layers'])]
    for alias, spec in plan['masks'].items():
        path = Path(spec['mapping'])
        if sha256(path) != spec['sha256']:
            raise ValueError(f'The frozen mask changed for {alias}')
        mask = json.loads(path.read_text())['removed']
        for row, indices in zip(by_layer, mask, strict=True):
            if len(set(indices)) != plan['removed'] or min(indices) < 0 or max(indices) >= plan['width']:
                raise ValueError(f'Wrong physical mask for {alias}')
            row[alias] = torch.tensor(indices, device=args.device)
    model = load_checkpoint(teacher, args.device)
    if len(model.model.layers) != len(by_layer):
        raise ValueError('Unexpected complete teacher size')
    torch.set_float32_matmul_precision('highest')
    collected = {}
    for name, ids in documents.items():
        rows = [None] * plan['layers']
        with ExitStack() as cleanup:
            for i, (layer, masks) in enumerate(zip(model.model.layers, by_layer, strict=True)):
                measure = branch_measure(layer, plan['width'], i, masks, rows, plan['early_split'])
                cleanup.callback(layer.mlp.down_proj.register_forward_hook(measure).remove)
            model.model(input_ids=torch.tensor([ids], device=args.device), use_cache=False)
        if any(row is None for row in rows):
            raise ValueError(f'Missing branch response for {name}')
        collected[name] = rows
        print(name, len(ids), len(rows), flush=True)
    dump(args.plan.parent / 'activation_audit.json', {'plan_sha256': sha256(args.plan), 'teacher_forwards': len(collected),
         'input_tokens': sum(map(len, documents.values())), 'mask_method': 'Replay identical teacher activations through'
         ' the complete or sliced down projection in FP32, then compute the original RMSNorm with original gain.',
         'aggregate': aggregate(collected, plan['masks']), 'per_layer': collected})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:7')
    run(parser.parse_args())
