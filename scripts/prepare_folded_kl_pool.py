"""Freeze four WikiText and four independently sourced C4 training prefixes."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

from prepare_c4_host_holdout import hostname, previous_hosts
from prepare_compression_cross_domain import C4
from prepare_mixed_gain_training import REVISION, SHARD, TOKENS, URL, scan_prefix
from prepare_query_frontier_confirmation import C4_SECOND
from query_calibration_diversity import digest
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.single_probe import dump


def tokens(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids[:TOKENS]


def prepare(destination):
    tokenizer = Tokenizer.from_file('data/models/olmo-base/tokenizer.json')
    wiki_path = Path('data/eval/wiki_train.jsonl')
    wiki, web = [], []
    for row in read_jsonl(wiki_path):
        ids = tokens(tokenizer, row['text'])
        if len(ids) == TOKENS:
            wiki.append((row, {'id': row['id'], 'domain': 'wiki', 'tokens_sha256': digest(ids)}))
        if len(wiki) == 4:
            break

    archived_range = scan_prefix()
    seen = set()
    with gzip.GzipFile(fileobj=io.BytesIO(archived_range)) as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            host = hostname(row['url'])
            if not host or host in seen:
                continue
            ids = tokens(tokenizer, row['text'])
            if len(ids) != TOKENS:
                continue
            seen.add(host)
            name = f'c4-train-00000-{index:06d}'
            web.append(({'id': name, 'text': row['text']},
                        {'id': name, 'domain': 'web', 'host': host, 'index': index,
                         'record_sha256': hashlib.sha256(line).hexdigest(), 'tokens_sha256': digest(ids)}))
            if len(web) == 4:
                break
    if len(wiki) != 4 or len(web) != 4:
        raise ValueError('A frozen prefix has too few 2048-token training texts')

    # The entire fixed selection is vetoed on overlap, so evaluation provenance cannot pick replacements.
    dev, reference, fresh = map(Path, ('data/compression_cross_domain', 'data/query_frontier_confirmation',
                                     'data/query_c4_host_holdout'))
    dev_hosts, _ = previous_hosts(dev, 'wiki_c4_validation', C4)
    ref_hosts, _ = previous_hosts(reference, 'wiki_c4_confirmation', C4_SECOND)
    fresh_hosts = {row['canonical_hostname'] for row in json.loads((fresh / 'provenance.json').read_text())}
    if seen.intersection(dev_hosts | ref_hosts | fresh_hosts):
        raise ValueError('A fixed C4 training host overlaps the scoring cohort')
    excerpts = [row['text'] for base, task in ((dev, 'wiki_c4_validation'), (reference, 'wiki_c4_confirmation'),
                                               (fresh, 'wiki_c4_confirmation')) for row in read_jsonl(base / (task + '.jsonl'))]
    if any(excerpt in row['text'] or row['text'] in excerpt for row, _ in web for excerpt in excerpts):
        raise ValueError('A fixed C4 training text overlaps the scoring cohort')

    destination.mkdir(parents=True, exist_ok=False)
    corpus = destination / 'training.jsonl'
    corpus.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row, _ in wiki + web))
    manifest = {'source': URL, 'revision': REVISION, 'shard': SHARD, 'prefix_sha256': hashlib.sha256(archived_range).hexdigest(),
                'wikitext_sha256': sha256(wiki_path), 'corpus_sha256': sha256(corpus),
                'rule': 'Earliest four eligible rows from each training source, one per C4 host; first three from each '
                        'source for fitting and fourth for a separate training probe. A post-selection overlap veto '
                        'rejects the whole pool without picking replacement documents.',
                'fit': [doc for _, doc in wiki[:3] + web[:3]], 'probe': [wiki[-1][1], web[-1][1]]}
    dump(destination / 'manifest.json', manifest)
    print('TRAINING', manifest['corpus_sha256'], [row['id'] for row in manifest['fit'] + manifest['probe']], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/query_folded_kl_training'))
    prepare(parser.parse_args().output)
