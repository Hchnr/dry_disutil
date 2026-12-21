"""Freeze and verify the fixed retained-gain student's independent quality tests."""

import argparse
import json
from pathlib import Path

from report_query_frontier import relative, save
from report_query_history_confirmation import BASELINE_PROTOCOL, checkpoint_files
from report_query_output_kl_swaps import checked_result

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump

ALIAS = 'historycorrffn2048'
STANDARD_REFERENCE = Path('results/query_history_confirmation_shift54')
SUPPLEMENT_REFERENCE = Path('results/query_c4_host_holdout')


def references(label):
    if label == 'c4_host_2048':
        return SUPPLEMENT_REFERENCE, 'shift54'
    return STANDARD_REFERENCE / label, ALIAS


def freeze(args):
    report = args.output.parent
    plan = json.loads((report / 'plan.json').read_text())
    receipt = json.loads((report / 'development_decision.json').read_text())
    if not receipt['advance_to_holdout']:
        raise ValueError('The registered two-domain admission did not pass')
    candidate = Path(plan['artifact']) / ALIAS
    model = json.loads((candidate / 'mapping.json').read_text())
    if (model['model_sha256'] != receipt['model_sha256']
            or model['model_sha256'] != sha256(candidate / 'model.safetensors')
            or receipt['plan_sha256'] != sha256(report / 'plan.json')):
        raise ValueError('The candidate changed after development scoring')
    baseline = json.loads(BASELINE_PROTOCOL.read_text())
    cohorts = {**baseline['cohorts'], 'c4_host_2048': {
        **baseline['cohorts']['c4_2048'], 'data': 'data/query_c4_host_holdout', 'documents': 512,
    }}
    files = [BASELINE_PROTOCOL, report / 'plan.json', report / 'development_decision.json',
             report / 'development.csv', Path(__file__), Path('scripts/compression_nll.py'),
             Path('scripts/long_book_nll.py'), Path('src/drydistill/eval_score.py'), Path('src/drydistill/olmo_rope.py')]
    metadata = {'teacher': baseline['models']['teacher'], 'candidate': str(candidate),
                'anchor': plan['anchor'], 'model_sha256': model['model_sha256'],
                'primary_rule': baseline['decision'], 'supplement': 'c4_host_2048'}
    files += checkpoint_files(candidate) + checkpoint_files(Path(metadata['teacher']))
    for label, spec in cohorts.items():
        ref, old = references(label)
        data = Path(spec['data'])
        files += [data / 'manifest.json', data / f'{spec["task"]}.jsonl']
        files += [ref / name / file for name in ('teacher', old)
                  for file in ('collected.json', f'{spec["task"]}.jsonl')]
    for task in ('wiki_pg19_validation', 'wiki_c4_validation'):
        files += [args.development / task / ALIAS / name for name in ('collected.json', f'{task}.jsonl')]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'freeze.json').open('x') as handle:
        json.dump({**metadata, 'cohorts': cohorts, 'sha256': {str(path): sha256(path) for path in files}}, handle, indent=2)
        handle.write('\n')


def report(args):
    frozen = json.loads((args.output / 'freeze.json').read_text())
    for path, expected in frozen['sha256'].items():
        if sha256(path) != expected:
            raise ValueError(f'Frozen evaluation input changed: {path}')
    rows, documents, primary = [], [], []
    for label, spec in frozen['cohorts'].items():
        ref, anchor_alias = references(label)
        task = spec['task']
        baseline, source = read_run(ref / 'teacher')
        teacher = source[task]
        old_meta, old = checked_result(ref, anchor_alias, task, baseline, teacher)
        meta, observed = checked_result(args.holdout / label, ALIAS, task, baseline, teacher)
        if (Path(old_meta['checkpoint']).resolve() != Path(frozen['anchor']).resolve()
                or Path(meta['checkpoint']).resolve() != Path(frozen['candidate']).resolve()
                or meta['source_hashes']['mapping.json'] != frozen['sha256'][frozen['candidate'] + '/mapping.json']
                or meta['parameters'] != 6_860_128_256 or len(observed) != spec['documents']):
            raise ValueError(f'Physical candidate or cohort changed in {label}')
        for name, scored in (('teacher', teacher), ('anchor', old)):
            ppl, change, lower, upper = relative(observed, scored)
            rows.append({'cohort': label, 'reference': name, 'ppl': ppl, 'relative_percent': change,
                         'lower': lower, 'upper': upper, 'documents': len(observed),
                         'tokens': sum(item['tokens'] for item in scored)})
            if name == 'teacher' and label != frozen['supplement']:
                primary.append(upper <= 2)
        for a, b, c in zip(teacher, old, observed, strict=True):
            if len({(record['id'], record['tokens']) for record in (a, b, c)}) != 1:
                raise ValueError('Cohort is not exactly paired')
            documents.append({'cohort': label, 'document': a['id'], 'tokens': a['tokens'],
                              'teacher_nll': a['nll'], 'anchor_nll': b['nll'], 'gain_fit_nll': c['nll']})
    save(args.output / 'scores.csv', rows)
    save(args.output / 'per_document.csv', documents)
    dump(args.output / 'decision.json', {'passed_all_primary': all(primary), 'primary_pass': primary,
                                         'model_sha256': frozen['model_sha256']})
    print((args.output / 'scores.csv').read_text(), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'report'))
    parser.add_argument('--output', type=Path, default=Path('reports/query_compact/gain_residual_fit/holdout'))
    parser.add_argument('--development', type=Path, default=Path('results/query_gain_residual_fit'))
    parser.add_argument('--holdout', type=Path, default=Path('results/query_gain_residual_holdout'))
    args = parser.parse_args()
    {'freeze': freeze, 'report': report}[args.action](args)
