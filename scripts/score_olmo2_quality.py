"""Apply the full fixed general-task gate to the 4.033% OLMo 2 checkpoint."""

import argparse
import gc
import json
from pathlib import Path

import torch
from olmo2_plane_validation import load_checkpoint
from report_query_quality_gate import run as report_quality
from score_olmo32b_quality import write_json
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

STUDY = Path('reports/query_compact/olmo2_ffn_gaussian_fold_4pct/plan.json')
GATE = Path('reports/query_compact/quality_gate_protocol.json')
DATA = Path('data/eval')


def freeze(args):
    original = json.loads(GATE.read_text())
    study = json.loads(STUDY.read_text())
    holdout = json.loads((STUDY.parent / 'holdout/decision.json').read_text())
    teacher, candidate = (Path(study[key]) for key in ('teacher', 'candidate'))
    source_hashes = {}
    for alias, model in (('teacher', teacher), (candidate.name, candidate)):
        files = ('config.json', 'tokenizer.json', 'source.json') if alias == 'teacher' else (
            'config.json', 'tokenizer.json', 'mapping.json', 'model.safetensors')
        source_hashes[alias] = {name: {'sha256': sha256(model / name)} for name in files}
    mapping = json.loads((candidate / 'mapping.json').read_text())
    if (candidate.name not in holdout['passed'] or mapping['plan_sha256'] != sha256(STUDY)
            or mapping['model_sha256'] != source_hashes[candidate.name]['model.safetensors']['sha256']):
        raise ValueError('The benchmark requires the independently verified physical candidate')
    tasks = ['wiki_test', *original['gate']['macro_tasks']]
    datasets = {task: original['datasets'][task] for task in tasks}
    for task, info in datasets.items():
        if sha256(DATA / f'{task}.jsonl') != info['file']['sha256']:
            raise ValueError(f'Changed fixed benchmark data for {task}')
    scorer = {key: sha256(key) for key in ('src/drydistill/eval_score.py', 'src/drydistill/eval_run.py',
                                          'scripts/olmo2_plane_validation.py', 'scripts/score_olmo2_quality.py',
                                          'scripts/report_query_quality_gate.py')}
    # The common reporter checks this runtime marker, including for unchanged native rotary embeddings.
    scorer['src/drydistill/olmo_rope.py'] = 'native-olmo2'
    settings = {**original['settings'], 'rope': 'native OLMo 2 RoPE'}
    lock = {'parameters': {'teacher': study['teacher_parameters'], candidate.name: study['parameters']},
            'model_paths': {'teacher': str(teacher), candidate.name: str(candidate)},
            'frozen_files': source_hashes, 'settings': settings, 'datasets': datasets,
            'scorer': scorer, 'gate': original['gate']}
    args.report.mkdir(parents=True, exist_ok=False)
    write_json(args.report / 'protocol.json', lock)


@torch.inference_mode()
def evaluate(args):
    args.protocol = args.report / 'protocol.json'
    args.output = args.report
    lock = json.loads(args.protocol.read_text())
    for file, expected in lock['scorer'].items():
        if expected != 'native-olmo2' and sha256(file) != expected:
            raise ValueError(f'Changed scorer {file}')
    settings = lock['settings']
    scorer = {**settings, 'precision': 'bfloat16', 'fused_cross_entropy': True,
              'olmo_layer_rope': 'native-olmo2', 'scorer': lock['scorer']['src/drydistill/eval_score.py']}
    vocabulary = Path(lock['model_paths']['teacher']) / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(vocabulary))
    batches = {}
    for task, data in lock['datasets'].items():
        if sha256(DATA / f'{task}.jsonl') != data['file']['sha256']:
            raise ValueError(f'Changed corpus {task}')
        batches[task] = task_inputs(DATA, task, tokenizer, settings, settings, None)
    for alias, model in lock['model_paths'].items():
        hashes = {name: sha256(Path(model) / name) for name in lock['frozen_files'][alias]}
        if any(hashes[k] != v['sha256'] for k, v in lock['frozen_files'][alias].items()):
            raise ValueError(f'Changed model {alias}')
        if hashes['tokenizer.json'] != sha256(vocabulary):
            raise ValueError(f'Changed tokenizer {alias}')
        net = load_checkpoint(Path(model), args.device)
        parameters = sum(p.numel() for p in net.parameters())
        if parameters != lock['parameters'][alias]:
            raise ValueError(f'Wrong physical parameter count {alias}')
        for task, data in lock['datasets'].items():
            folder = args.results / task / alias
            marker = folder / 'collected.json'
            metadata = {'alias': alias, 'checkpoint': model, 'parameters': parameters, 'source_hashes': hashes,
                        'tokenizer_sha256': hashes['tokenizer.json'], 'limit': None, 'protocol': scorer,
                        'data': {task: {'sha256': data['file']['sha256'], 'items': data['documents']}}}
            if marker.exists():
                previous, _ = read_run(folder)
                if any(previous.get(k) != v for k, v in metadata.items()):
                    raise ValueError(f'Changed scoring receipt for {task}/{alias}')
                continue
            rows = score_task(net, batches[task], settings['logits_chunk'], True)
            if len(rows) != data['documents']:
                raise ValueError(f'Incomplete {task}/{alias}')
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{task}.jsonl'
            save(path, rows, lines=True)
            save(marker, {**metadata, 'tasks': {task: {'items': len(rows), 'sha256': sha256(path)}}})
            print(alias, task, len(rows), flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    report_quality(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'evaluate'))
    parser.add_argument('--report', type=Path, default=Path('reports/query_compact/olmo2_general_quality'))
    parser.add_argument('--results', type=Path, default=Path('results/olmo2_general_quality'))
    parser.add_argument('--device', default='cuda:6')
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate}[args.action](args)
