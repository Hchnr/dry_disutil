"""Freeze one C4 training excerpt for a same-budget gain-fit distribution control."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import requests
from prepare_c4_host_holdout import hostname, previous_hosts
from prepare_compression_cross_domain import C4
from prepare_query_frontier_confirmation import C4_SECOND
from query_calibration_diversity import digest
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.single_probe import dump

REVISION = '1588ec454efa1a09f29cd18ddd04fe05fc8653a2'
SHARD = 'c4-train.00000-of-01024.json.gz'
PREFIX_BYTES = 4_194_304
FILE_BYTES = 319_308_785
TOKENS = 2048
URL = f'https://huggingface.co/datasets/allenai/c4/resolve/{REVISION}/en/{SHARD}'


def scan_prefix():
    """Read only a bounded pinned shard prefix, not the full training archive."""
    with requests.get(URL, headers={'Range': f'bytes=0-{PREFIX_BYTES - 1}'}, stream=True, timeout=(15, 60)) as response:
        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes 0-{PREFIX_BYTES - 1}/{FILE_BYTES}':
            raise ValueError('Expected the fixed first range of the official C4 training shard')
        raw = response.raw.read(PREFIX_BYTES + 1)
    if len(raw) != PREFIX_BYTES:
        raise ValueError('Incomplete training prefix')
    return raw


def run(output):
    tokenizer = Tokenizer.from_file('data/models/olmo-base/tokenizer.json')
    raw = scan_prefix()
    selected = None
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            tokens = tokenizer.encode(record['text'], add_special_tokens=False).ids[:TOKENS]
            if len(tokens) == TOKENS:
                selected = record, index, tokens, hashlib.sha256(line).hexdigest()
                break
    if selected is None:
        raise ValueError('The frozen training prefix contains no eligible full 2048-token document')
    record, index, tokens, record_hash = selected

    # Fixed post-selection veto: do not use scoring texts or hosts to choose a different example.
    dev, reference = (Path(path) for path in ('data/compression_cross_domain', 'data/query_frontier_confirmation'))
    fresh = Path('data/query_c4_host_holdout')
    dev_hosts, _ = previous_hosts(dev, 'wiki_c4_validation', C4)
    reference_hosts, _ = previous_hosts(reference, 'wiki_c4_confirmation', C4_SECOND)
    fresh_hosts = {row['canonical_hostname'] for row in json.loads((fresh / 'provenance.json').read_text())}
    host = hostname(record['url'])
    if not host or host in dev_hosts | reference_hosts | fresh_hosts:
        raise ValueError('The sole fixed training document overlaps a scoring host')
    for path in (dev / 'wiki_c4_validation.jsonl', reference / 'wiki_c4_confirmation.jsonl',
                 fresh / 'wiki_c4_confirmation.jsonl'):
        if any(obj['text'] in record['text'] or record['text'] in obj['text'] for obj in read_jsonl(path)):
            raise ValueError('The sole fixed training document overlaps a scoring excerpt')

    wiki = Path('data/eval/wiki_train.jsonl')
    wiki_ids = {'train-0000', 'train-0001', 'train-0005'}
    wiki_rows = [row for row in read_jsonl(wiki) if row['id'] in wiki_ids]
    if {row['id'] for row in wiki_rows} != wiki_ids:
        raise ValueError('Original calibration control documents are missing')
    identifier = f'c4-train-00000-{index:06d}'
    rows = [*wiki_rows, {'id': identifier, 'text': record['text']}]
    output.mkdir(parents=True, exist_ok=False)
    corpus = output / 'mixed_train.jsonl'
    corpus.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    dump(output / 'manifest.json', {
        'url': URL, 'revision': REVISION, 'compressed_prefix_bytes': PREFIX_BYTES,
        'compressed_prefix_sha256': hashlib.sha256(raw).hexdigest(), 'training_record_sha256': record_hash,
        'training_split': 'en/train', 'selection': 'Earliest line in the pinned prefix with at least 2048 tokens. '
        'After selection, veto a host or exact textual containment overlap with any known C4 evaluation cohort.',
        'record_index': index, 'canonical_hostname': host, 'document_id': identifier, 'tokens_sha256': digest(tokens),
        'original_wikitext_sha256': sha256(wiki), 'mixed_training_sha256': sha256(corpus),
    })
    print('MIXED_TRAIN', identifier, 'token_sha256', digest(tokens), 'corpus_sha256', sha256(corpus), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/query_gain_mix_training'))
    run(parser.parse_args().output)
