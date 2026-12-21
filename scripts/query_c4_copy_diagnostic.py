"""Attribute the locked C4 errors to repeated target contexts and teacher confidence."""

import argparse
import gc
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from compression_nll import fingerprint, load_checkpoint
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import task_inputs
from drydistill.eval_score import score_batch
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

SPECS = {
    'development': ('data/compression_cross_domain', 'wiki_c4_validation',
                    'results/query_history_cross_ffn_shift54/wiki_c4_validation',
                    'results/query_gain_residual_fit/wiki_c4_validation'),
    'independent': ('data/query_frontier_confirmation', 'wiki_c4_confirmation',
                    'results/query_history_confirmation_shift54/c4_2048', 'results/query_gain_residual_holdout/c4_2048'),
}


def previous_match_lag(sequence, ngram):
    """For each scored target, previous end position of its exact visible n-gram."""
    ids = [*sequence.ids, sequence.targets[-1]]
    seen = {}
    output = np.zeros(len(sequence.targets), dtype=np.int32)
    for end in range(ngram - 1, len(ids)):
        gram = tuple(ids[end - ngram + 1:end + 1])
        if gram in seen:
            output[end - 1] = end - seen[gram]
        seen[gram] = end
    return output


@torch.inference_mode()
def evaluate(model, prepared, chunk):
    with olmo_layer_rope(model):
        losses = [score_batch(model, batch, chunk, fused=True) for batch in prepared]
    return torch.cat(losses).double().cpu().numpy()


def replay_scores(data, task, paths, device):
    receipts, originals = {}, {}
    teacher_meta, teacher_rows = read_run(paths[0])
    spec = teacher_meta['protocol']
    required = {'context_length': 2048, 'tokens_per_batch': 16384, 'logits_chunk': 4096,
                'fused_cross_entropy': True, 'precision': 'bfloat16',
                'scorer': sha256('src/drydistill/eval_score.py'),
                'olmo_layer_rope': sha256('src/drydistill/olmo_rope.py')}
    if any(spec[key] != expected for key, expected in required.items()):
        raise ValueError('The fixed evaluation protocol changed')
    metadata = teacher_meta['data'][task]
    if sha256(data / (task + '.jsonl')) != metadata['sha256']:
        raise ValueError('The fixed C4 cohort changed')
    vocabulary = Path(teacher_meta['checkpoint']) / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(vocabulary))
    prepared = task_inputs(data, task, tokenizer, {'context_length': 2048}, {'tokens_per_batch': 16384}, None)
    corpus = {row['id']: row for row in teacher_rows[task]}
    ids, match = [], []
    for batch in prepared:
        for sequence in batch.rows:
            ids.extend([sequence.item] * len(sequence.targets))
            match.append(previous_match_lag(sequence, 4))
    ids = np.asarray(ids)
    index_by_doc = {key: np.flatnonzero(ids == key) for key in sorted(corpus)}
    models = {}
    for role, path in zip(('teacher', 'anchor', 'gain'), paths, strict=True):
        meta, rows = read_run(path)
        if any(meta[key] != teacher_meta[key] for key in ('data', 'protocol', 'tokenizer_sha256')):
            raise ValueError(f'Unpaired model {role}')
        source = Path(meta['checkpoint'])
        if meta['source_hashes'] != fingerprint(source):
            raise ValueError(f'Frozen checkpoint drifted for {role}')
        model = load_checkpoint(source, device)
        scores = evaluate(model, prepared, spec['logits_chunk'])
        del model
        gc.collect()
        torch.cuda.empty_cache()
        differences = []
        for row in rows[task]:
            loc = index_by_doc[row['id']]
            if len(loc) != row['tokens']:
                raise ValueError('Scored teacher targets changed')
            differences.append(abs(float(scores[loc].sum()) - row['nll']) / len(loc))
        if max(differences) > 5e-5:
            raise ValueError(f'Replay deviates from recorded NLL for {role}: {max(differences)} nats/token')
        receipts[role] = {'checkpoint': str(source), 'collected_sha256': sha256(path / 'collected.json'),
                          'max_abs_replay_nll_per_token_difference': max(differences)}
        originals[role] = {row['id']: row for row in rows[task]}
        models[role] = scores
        print(role, 'replayed', len(scores), 'positions', flush=True)
    return ids, np.concatenate(match), models, receipts, originals


def describe(ids, lag, models, originals):
    teacher = models['teacher']
    excess = models['anchor'] - teacher
    repaired = models['gain'] - teacher
    worst = sorted(originals['teacher'], key=lambda key: (
        (originals['anchor'][key]['nll'] - originals['teacher'][key]['nll']) / originals['teacher'][key]['tokens']
    ), reverse=True)[:3]
    selectors = {
        'all': np.ones(len(lag), dtype=bool),
        'original_three_worst_docs': np.isin(ids, worst),
        'remaining_documents': ~np.isin(ids, worst),
    }
    groups = {'novel_4gram': lag == 0, 'repeat_4gram': lag > 0, 'repeat_lag_1_to_64': (lag > 0) & (lag <= 64),
              'repeat_lag_65_to_512': (lag > 64) & (lag <= 512), 'repeat_lag_over_512': lag > 512,
              'teacher_nll_le_025': teacher <= 0.25, 'teacher_nll_025_to_1': (teacher > 0.25) & (teacher <= 1),
              'teacher_nll_gt_1': teacher > 1, 'repeat_and_teacher_nll_le_025': (lag > 0) & (teacher <= 0.25),
              'novel_and_teacher_nll_le_025': (lag == 0) & (teacher <= 0.25)}
    summary = defaultdict(dict)
    for label, cohort in selectors.items():
        total = excess[cohort].sum()
        for name, group in {'all': selectors['all'], **groups}.items():
            include = cohort & group
            if not include.any():
                continue
            summary[label][name] = {'tokens': int(include.sum()), 'token_share': float(include.sum() / cohort.sum()),
                                    'old_excess_nll': float(excess[include].sum()),
                                    'old_excess_nll_share': float(excess[include].sum() / total),
                                    'new_excess_nll': float(repaired[include].sum()),
                                    'old_relative_ppl_percent': 100 * math.expm1(excess[include].mean()),
                                    'new_relative_ppl_percent': 100 * math.expm1(repaired[include].mean())}
    return worst, summary


def main(args):
    corpus, task, base, repair = SPECS[args.cohort]
    base, repair = Path(base), Path(repair)
    ids, lag, models, receipts, originals = replay_scores(
        Path(corpus), task, (base / 'teacher', base / 'historycorrffn2048', repair / 'historycorrffn2048'), args.device)
    worst, results = describe(ids, lag, models, originals)
    record = {'scope': 'Post-hoc diagnostic of frozen C4 scores. No document, label or loss is used to construct a model.',
              'cohort': args.cohort, 'worst_old_docs': worst, 'receipts': receipts, 'results': results}
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / (args.cohort + '.json'), record)
    print({label: groups['repeat_4gram'] for label, groups in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=tuple(SPECS), required=True)
    parser.add_argument('--device', default='cuda:3')
    parser.add_argument('--output', type=Path, default=Path('reports/query_compact/c4_copy_diagnostic'))
    main(parser.parse_args())
