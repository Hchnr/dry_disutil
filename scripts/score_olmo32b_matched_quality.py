"""Reuse the frozen 32B general-task cohort for the matched 3% FFN checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

from score_olmo32b_quality import EXPERIMENT, REPORT, evaluate, write_json

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run

BASELINE_RESULTS = Path('results/olmo32b_general_quality')
ALIAS = 'ffn_matched3'


def freeze(args):
    baseline = REPORT / 'protocol.json'
    protocol = json.loads(baseline.read_text())
    physical = EXPERIMENT / ALIAS
    overlay = physical / 'overlay'
    admission = physical / 'admission.json'
    receipt = json.loads(admission.read_text())
    digest = sha256(overlay / 'overlay.json')
    if (not receipt['development']['all_cohorts_pass'] or digest != receipt['overlay_sha256']
            or sha256(physical / 'freeze.json') != receipt['freeze_sha256']):
        raise ValueError('The physical 3% candidate did not pass the locked development gate')
    protocol.update(overlay_path=str(overlay), parameters={'teacher': protocol['parameters']['teacher'],
                                                           ALIAS: receipt['parameters']},
                    model_paths={'teacher': protocol['source'], ALIAS: str(overlay)},
                    frozen_files={'teacher': protocol['frozen_files']['teacher'], ALIAS: {
                        **protocol['frozen_files']['teacher'], 'overlay.json': {'sha256': digest}}},
                    paired_original={'path': str(baseline), 'sha256': sha256(baseline)},
                    admission={'path': str(admission), 'sha256': sha256(admission)})
    protocol['scorer']['scripts/score_olmo32b_matched_quality.py'] = sha256('scripts/score_olmo32b_matched_quality.py')
    args.report.mkdir(parents=True, exist_ok=False)
    shutil.copytree(BASELINE_RESULTS / 'inputs', args.results / 'inputs')
    for task in protocol['datasets']:
        origin = BASELINE_RESULTS / task / 'teacher'
        read_run(origin)
        shutil.copytree(origin, args.results / task / 'teacher')
    write_json(args.report / 'protocol.json', protocol)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'evaluate'))
    parser.add_argument('--report', type=Path, default=Path('reports/query_compact/32b_matched3_general_quality'))
    parser.add_argument('--results', type=Path, default=Path('results/olmo32b_matched3_general_quality'))
    parser.add_argument('--devices', nargs=2, default=['cuda:0', 'cuda:1'])
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate}[args.action](args)
