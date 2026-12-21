"""Audit and compare a residual-fit Q-gain intervention with the frozen anchor."""

import argparse
import json
from pathlib import Path

from report_query_frontier import audit_checkpoint
from report_query_projected_plane_gram import ALIAS, summarize

from drydistill.eval_data import sha256


def verify(args):
    plan = json.loads(args.plan.read_text())
    candidate = Path(plan['artifact']) / ALIAS
    metadata = json.loads((candidate / 'mapping.json').read_text())
    for receipt in ('preconstruction.sha256', 'predevelopment.sha256'):
        for line in (args.development / receipt).read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            source = (args.development / 'preconstruction_source.py' if name == 'scripts/query_gain_residual_fit.py'
                      else Path(name))
            if sha256(source) != expected:
                raise ValueError(f'Frozen run input changed: {name}')
    if (metadata['plan_sha256'] != sha256(args.plan) or not metadata['advance_to_dev']
            or metadata['anchor_model_sha256'] != plan['anchor_model_sha256']
            or metadata['modified_q_norm_tensors'] != 32 or metadata['backward_steps'] != 0
            or metadata['calibration_tokens'] != plan['length'] * len(plan['documents'])):
        raise ValueError('The scored repair differs from the fixed construction')
    audit_checkpoint(candidate, metadata, expected_usage=None)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('reports/query_compact/gain_residual_fit/plan.json'))
    parser.add_argument('--development', type=Path, default=Path('results/query_gain_residual_fit'))
    parser.add_argument('--reference', type=Path, default=Path('results/query_history_cross_ffn_shift54'))
    args = parser.parse_args()
    summarize(args, verify(args), label='retained_gain_fit')
