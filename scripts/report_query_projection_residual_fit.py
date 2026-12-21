"""Compare the retained projection correction with the Q-gain anchor."""

import argparse
import json
from pathlib import Path

from report_query_frontier import audit_checkpoint
from report_query_projected_plane_gram import ALIAS, summarize

from drydistill.eval_data import sha256


def report(args):
    plan = json.loads(args.plan.read_text())
    definition = args.plan.parent / 'development_protocol.json'
    protocol = json.loads(definition.read_text())
    candidate = Path(plan['artifact']) / ALIAS
    metadata = json.loads((candidate / 'mapping.json').read_text())
    for receipt in ('preconstruction.sha256', 'predevelopment.sha256'):
        for line in (args.development / receipt).read_text().splitlines():
            expected, path = line.split(maxsplit=1)
            if sha256(path) != expected:
                raise ValueError(f'Frozen study input changed: {path}')
    if (metadata['plan_sha256'] != sha256(args.plan) or not metadata['advance_to_dev']
            or metadata['anchor_model_sha256'] != plan['anchor_model_sha256']
            or metadata['modified_q_projection_tensors'] != 32 or metadata['backward_steps'] != 0):
        raise ValueError('The physical model does not match the fixed replay')
    audit_checkpoint(candidate, metadata, expected_usage=None)
    summarize(args, metadata, label='q_projection_fit', gate=protocol['holdout_gate'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('reports/query_compact/qprojection_residual_fit/plan.json'))
    parser.add_argument('--development', type=Path, default=Path('results/query_projection_residual_fit'))
    parser.add_argument('--reference', type=Path, default=Path('results/query_gain_residual_fit'))
    report(parser.parse_args())
