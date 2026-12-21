"""Score a frozen 32B teacher and physical FFN overlay on paired general tasks."""

import argparse
import gc
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import torch
from report_query_quality_gate import run as report_quality
from score_olmo32b_ffn import load_variable_sharded
from score_sharded_olmo_qk import load_sharded
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

REPORT = Path('reports/query_compact/32b_general_quality')
EXPERIMENT = Path('/tmp/dry_disutil_20261218/olmo32b')
BASELINE = Path('reports/query_compact/quality_gate_protocol.json')
SOURCE_FREEZE = Path('reports/query_compact/32b_freeze_layer_rope.json')


def dataset_subset(task, rows, limit):
    if limit is None or len(rows) <= limit:
        return rows
    ranking = sorted(rows, key=lambda row: (hashlib.sha256(
        f'drydistill-32b-general-quality-v1/{task}/{row["id"]}'.encode()).digest(), row['id']))
    return sorted(ranking[:limit], key=lambda row: row['id'])


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def freeze(args):
    report = args.report
    if report.exists():
        raise ValueError(f'Reuse the frozen protocol in {report} or choose an unused directory')
    report.mkdir(parents=True)
    data_path = args.results / 'inputs'
    data_path.mkdir(parents=True, exist_ok=False)
    original = Path('data/eval')
    manifest = json.loads((original / 'manifest.json').read_text())
    datasets = {}
    tasks = {'wiki_test': None, 'piqa': None, 'arc_easy': 2048, 'hellaswag': 2048}
    for task, limit in tasks.items():
        key = f'{task}.jsonl'
        source = original / key
        new = data_path / key
        if sha256(source) != manifest[task]['sha256']:
            raise ValueError(f'Changed pinned dataset {task}')
        rows = list(read_jsonl(source))
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError(f'Duplicate frozen IDs in {task}')
        selected = dataset_subset(task, rows, limit)
        new.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected))
        datasets[task] = {'documents': len(selected), 'full_collection': len(rows), 'limit': limit,
                          'file': {'sha256': sha256(new)}, 'source_sha256': manifest[task]['sha256']}

    source = EXPERIMENT / 'source'
    overlay = EXPERIMENT / 'ffn_transport320' / 'overlay'
    pinned = json.loads(SOURCE_FREEZE.read_text())
    for name, digest in pinned['source_files'].items():
        if sha256(source / name) != digest:
            raise ValueError(f'Changed official source file {name}')
    for name, record in pinned['weights'].items():
        if (source / name).stat().st_size != record['bytes']:
            raise ValueError(f'Incomplete official weight shard {name}')
    desc = json.loads((overlay / 'overlay.json').read_text())
    summary = json.loads(Path('reports/query_compact/32b_ffn_transport320_results.json').read_text())
    if sha256(overlay / 'overlay.json') != summary['overlay_sha256'] or desc['source_sha256'] != sha256(source / 'source.json'):
        raise ValueError('The tested student must be the frozen original 2.679% overlay')
    files = {name: {'sha256': sha256(source / name)} for name in ('tokenizer.json', 'config.json', 'source.json')}
    student = {**files, 'overlay.json': {'sha256': summary['overlay_sha256']}}
    code = {name: sha256(name) for name in ('src/drydistill/eval_score.py', 'src/drydistill/eval_run.py',
                                           'src/drydistill/olmo_rope.py', 'scripts/report_query_quality_gate.py',
                                           'scripts/score_olmo32b_ffn.py', 'scripts/score_sharded_olmo_qk.py',
                                           'scripts/score_olmo32b_quality.py')}
    protocol = {'source': str(source), 'overlay_path': str(overlay), 'split_at': 31,
                'model_paths': {'teacher': str(source), 'ffn_transport320': str(overlay)},
                'parameters': {'teacher': 32_233_522_176, 'ffn_transport320': summary['parameters']},
                'frozen_files': {'teacher': files, 'ffn_transport320': student},
                'selection': 'All WikiText-2 test and PIQA; fixed SHA256 ranking at most 2048 ARC-Easy and HellaSwag.',
                'settings': {'context_length': 2048, 'tokens_per_batch': 8192, 'logits_chunk': 2048,
                             'paired_bootstrap': 10000, 'seed': 20261218},
                'datasets': datasets, 'scorer': code, 'gate': json.loads(BASELINE.read_text())['gate']}
    write_json(report / 'protocol.json', protocol)


@torch.inference_mode()
def evaluate(args):
    protocol_path = args.report / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    for file, expected in protocol['scorer'].items():
        if sha256(file) != expected:
            raise ValueError(f'Frozen scorer changed: {file}')
    data_path = args.results / 'inputs'
    for task, entry in protocol['datasets'].items():
        if sha256(data_path / f'{task}.jsonl') != entry['file']['sha256']:
            raise ValueError(f'Selected inputs changed: {task}')
    source, overlay = (Path(protocol[x]) for x in ('source', 'overlay_path'))
    settings = protocol['settings']
    scorer = {**settings, 'fused_cross_entropy': True, 'precision': 'bfloat16',
              'scorer': protocol['scorer']['src/drydistill/eval_score.py'],
              'olmo_layer_rope': protocol['scorer']['src/drydistill/olmo_rope.py']}
    tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
    datasets = {task: task_inputs(data_path, task, tokenizer, settings, settings, None) for task in protocol['datasets']}
    for alias in protocol['model_paths']:
        root = args.results
        actual = {name: sha256((overlay if name == 'overlay.json' else source) / name)
                  for name in protocol['frozen_files'][alias]}
        if any(actual[k] != expected['sha256'] for k, expected in protocol['frozen_files'][alias].items()):
            raise ValueError(f'Changed checkpoint provenance for {alias}')
        pending = []
        for task, spec in protocol['datasets'].items():
            metadata = {'alias': alias, 'checkpoint': protocol['model_paths'][alias], 'source_hashes': actual,
                        'tokenizer_sha256': actual['tokenizer.json'], 'parameters': protocol['parameters'][alias],
                        'data': {task: {**spec['file'], 'items': spec['documents']}}, 'protocol': scorer, 'limit': None}
            folder = root / task / alias
            if (folder / 'collected.json').exists():
                previous, _ = read_run(folder)
                if any(previous.get(k) != v for k, v in metadata.items()):
                    raise ValueError(f'Changed prior scoring for {task}/{alias}')
                continue
            pending.append((task, spec, folder, metadata))
        if not pending:
            continue
        split = protocol['split_at']
        net = (load_sharded(source, args.devices, split) if alias == 'teacher'
               else load_variable_sharded(source, args.devices, split, overlay))
        if sum(p.numel() for p in net.parameters()) != protocol['parameters'][alias]:
            raise ValueError(f'Actual physical parameter count changed for {alias}')
        with olmo_layer_rope(net):
            for task, spec, folder, metadata in pending:
                rows = score_task(net, datasets[task], settings['logits_chunk'], True)
                if len(rows) != spec['documents']:
                    raise ValueError(f'Incomplete scoring for {task}/{alias}')
                folder.mkdir(parents=True, exist_ok=True)
                raw = folder / f'{task}.jsonl'
                save(raw, rows, lines=True)
                save(folder / 'collected.json', {**metadata, 'tasks': {task: {'items': len(rows), 'sha256': sha256(raw)}}})
                print(alias, task, len(rows), flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    report_quality(Namespace(protocol=protocol_path, results=args.results, output=args.report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'evaluate'))
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--results', type=Path, default=Path('results/olmo32b_general_quality'))
    parser.add_argument('--devices', nargs=2, default=['cuda:0', 'cuda:1'])
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate}[args.action](args)
