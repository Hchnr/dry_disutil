"""Apply the frozen full OLMo 2 general cohort to the diagonal-propagation checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

from score_olmo2_quality import evaluate
from score_olmo32b_quality import write_json

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run

REFERENCE = Path('reports/query_compact/olmo2_general_quality/protocol.json')
REFERENCE_RESULTS = Path('results/olmo2_general_quality')
STUDY = Path('reports/query_compact/olmo2_ffn_diagonal_propagation/plan.json')


def freeze(args):
    protocol = json.loads(REFERENCE.read_text())
    study = json.loads(STUDY.read_text())
    target = Path(study['candidate'])
    alias = target.name
    receipt = STUDY.parent / 'holdout/decision.json'
    decision = json.loads(receipt.read_text())
    mapping = json.loads((target / 'mapping.json').read_text())
    files = {name: {'sha256': sha256(target / name)}
             for name in ('config.json', 'tokenizer.json', 'mapping.json', 'model.safetensors')}
    if (alias not in decision['passed'] or mapping['plan_sha256'] != sha256(STUDY)
            or mapping['model_sha256'] != files['model.safetensors']['sha256']):
        raise ValueError('The benchmark requires the original diagonal checkpoint from the independent holdout')
    protocol.update(model_paths={'teacher': protocol['model_paths']['teacher'], alias: str(target)},
                    parameters={'teacher': protocol['parameters']['teacher'], alias: mapping['parameters']},
                    frozen_files={'teacher': protocol['frozen_files']['teacher'], alias: files},
                    original_quality_protocol={'path': str(REFERENCE), 'sha256': sha256(REFERENCE)},
                    independent_decision={'path': str(receipt), 'sha256': sha256(receipt)})
    protocol['scorer']['scripts/score_olmo2_diagonal_quality.py'] = sha256('scripts/score_olmo2_diagonal_quality.py')
    args.report.mkdir(parents=True, exist_ok=False)
    for task in protocol['datasets']:
        origin = REFERENCE_RESULTS / task / 'teacher'
        read_run(origin)
        shutil.copytree(origin, args.results / task / 'teacher')
    write_json(args.report / 'protocol.json', protocol)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'evaluate'))
    parser.add_argument('--report', type=Path, default=Path('reports/query_compact/olmo2_diagonal_general_quality'))
    parser.add_argument('--results', type=Path, default=Path('results/olmo2_diagonal_general_quality'))
    parser.add_argument('--device', default='cuda:6')
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate}[args.action](args)
