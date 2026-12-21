"""Verify the projected-plane candidate and its frozen two-domain admission rule."""

import argparse
import json
from pathlib import Path

from report_query_body_fisher import TASK_DATA
from report_query_ffn_robust_budget import checked
from report_query_frontier import audit_checkpoint, relative, save
from report_query_robust_head_groups import document_tail

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump

ALIAS = 'historycorrffn2048'


def check_construction(plan_path, scored, candidate):
    for receipt in ('preconstruction.sha256', 'predevelopment.sha256'):
        for line in (scored / receipt).read_text().splitlines():
            original, file = line.split(maxsplit=1)
            if sha256(file) != original:
                raise ValueError(f'Frozen input differs from its receipt: {file}')
    plan = json.loads(plan_path.read_text())
    metadata = json.loads((candidate / 'mapping.json').read_text())
    if (metadata['plan_sha256'] != sha256(plan_path)
            or metadata['template_mapping_sha256'] != plan['anchor_mapping_sha256']
            or metadata['unchanged_non_qk_tensors_verified'] != 227
            or metadata['calibration_tokens'] != len(plan['documents']) * plan['length']
            or metadata['teacher_forwards'] != len(plan['documents'])
            or metadata['backward_steps'] != 0
            or metadata['changed_planes'] < 1):
        raise ValueError('The physical student does not match its frozen construction')
    audit_checkpoint(candidate, metadata, expected_usage=None)
    return metadata


def summarize(args, artifact, label='projected', gate=None):
    plan = json.loads(args.plan.read_text())
    destination = args.plan.parent
    candidate = Path(plan['artifact']) / ALIAS
    reference = Path(plan.get('comparison_anchor', plan['anchor']))
    rows, raw, tail, uppers = [], [], [], {}
    for task, data in TASK_DATA.items():
        scored = args.development / task
        original = args.reference / task
        baseline, originals = read_run(scored / 'teacher')
        if (baseline['data'][task]['sha256'] != sha256(data)
                or baseline['protocol']['olmo_layer_rope'] != sha256('src/drydistill/olmo_rope.py')):
            raise ValueError(f'Changed held-fixed corpus or RoPE policy: {task}')
        for file in ('collected.json', f'{task}.jsonl'):
            if sha256(scored / 'teacher' / file) != sha256(original / 'teacher' / file):
                raise ValueError(f'Changed teacher development scores: {task}')
        truth = originals[task]
        old, old_path, old_info = checked(original, ALIAS, task, baseline, truth)
        new, new_path, new_info = checked(scored, ALIAS, task, baseline, truth)
        if (old_path.resolve() != reference.resolve() or new_path.resolve() != candidate.resolve()
                or not old_info['parameters'] == new_info['parameters'] == 6_860_128_256
                or new_info['model_sha256'] != artifact['model_sha256']):
            raise ValueError(f'Unmatched checkpoint or budget during scoring: {task}')
        before, after, paired = relative(old, truth), relative(new, truth), relative(new, old)
        for comparison, (ppl, change, lower, upper) in zip(('anchor', label, label + '_vs_anchor'),
                                                           (before, after, paired), strict=True):
            rows.append({'task': task, 'comparison': comparison, 'ppl': ppl,
                         'percent': change, 'low': lower, 'high': upper})
        for a, b, c in zip(truth, old, new, strict=True):
            if len({(row['id'], row['tokens']) for row in (a, b, c)}) != 1:
                raise ValueError(f'Unpaired targets: {task}')
            raw.append({'task': task, 'document': a['id'], 'tokens': a['tokens'], 'teacher_nll': a['nll'],
                        'anchor_nll': b['nll'], label + '_nll': c['nll']})
        tail.extend(document_tail(task, truth, old, new))
        uppers[task] = {'teacher': after[3], 'anchor': paired[3]}
    gate = plan['holdout_gate'] if gate is None else gate
    advance = (all(result['teacher'] <= gate['maximum_teacher_relative_ppl_95_upper_percent_both_dev']
                   for result in uppers.values())
               and uppers['wiki_pg19_validation']['anchor'] <= gate['maximum_anchor_relative_ppl_95_upper_percent_pg19_dev']
               and uppers['wiki_c4_validation']['anchor'] < gate['strict_anchor_relative_ppl_95_upper_percent_c4_dev'])
    save(destination / 'development.csv', rows)
    save(destination / 'per_document.csv', raw)
    save(destination / 'document_tail.csv', tail)
    dump(destination / 'development_decision.json', {'advance_to_holdout': advance, 'observed_uppers': uppers,
         'model_sha256': artifact['model_sha256'], 'holdout_gate': gate, 'plan_sha256': sha256(args.plan)})
    print((destination / 'development.csv').read_text(), end='')
    print(f'Advance to holdout: {advance}')


def main(args):
    plan = json.loads(args.plan.read_text())
    candidate = Path(plan['artifact']) / ALIAS
    summarize(args, check_construction(args.plan, args.development, candidate))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('reports/query_compact/projected_plane_gram/plan.json'))
    parser.add_argument('--development', type=Path, default=Path('results/query_projected_plane_gram'))
    parser.add_argument('--reference', type=Path, default=Path('results/query_history_cross_ffn_shift54'))
    main(parser.parse_args())
