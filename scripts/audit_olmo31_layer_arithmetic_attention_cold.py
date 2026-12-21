"""Qualify the exported attention arithmetic checkpoint with native cold replays."""

import torch

from scripts import export_olmo31_layer_arithmetic_attention as export
from scripts.ifeval_run import sha, verify, write_json


MARGIN=export.margin
BASE,PILOT,transport,guarded=MARGIN.BASE,MARGIN.PILOT,MARGIN.transport,MARGIN.guarded
OUT=MARGIN.REPORT/'materialized_cold.json'


@torch.inference_mode()
def run(gpu=1):
    if OUT.exists():
        prior=PILOT.READ(OUT)
        verify(export.REPORT,prior['manifest_sha256'])
        verify(MARGIN.OUT,prior['fit_sha256'])
        return prior
    native=BASE.freeze()
    spec=PILOT.READ(export.REPORT)
    fit=PILOT.READ(MARGIN.OUT)
    verify(MARGIN.OUT,spec['fit_receipt_sha256'])
    verify(MARGIN.WORK/'raw.json',fit['raw_sha256'])
    raw=PILOT.READ(MARGIN.WORK/'raw.json')
    selected=[item for item in transport.freeze()['cases'] if item['question']['id'] in fit['witnesses']]
    receipts=guarded.by_id(raw['cold']['teacher_correct'])
    code_baseline=guarded.by_id(PILOT.READ(guarded.CODE_ACTIVATIONS)['rows'])
    code_record=guarded.by_id(raw['code'])
    code_plan=PILOT.READ(guarded.code.LOCK)
    code_cases=guarded.code.cases(code_plan,'fit')
    improved={idx for idx,r in code_record.items() if r['strict'] and not code_baseline[idx]['strict']}
    if not improved:
        raise ValueError('The qualified author train guard has no newly strict code row for cold replay')
    picks=sorted({j//code_plan['batch'] for j,row in enumerate(code_cases) if row['id'] in improved})
    replay_protocol=native | {'models':native['models'] | {'fixed_masked':spec}}
    with BASE.models.leases.gpu_lease(gpu) as device:
        net,tok=BASE.models.open_role(replay_protocol,'fixed_masked',device)
        fresh=guarded.free_pair(net,tok,native,selected)
        actual_math={r['id']:r['exact_prefix'] and r['trace']['strict'] and
                     PILOT.all_tokens(r['trace'])==PILOT.all_tokens(receipts[r['id']]['trace']) for r in fresh}
        actual_code={}
        for index in picks:
            lo=index*code_plan['batch']
            rows,_,_=guarded.code.generate(net,tok,code_cases[lo:lo+code_plan['batch']],code_plan,native['stops'])
            actual_code.update({r['id']:r==code_record[r['id']] for r in rows})
    proved=all(actual_math.values()) and all(actual_code.values()) and actual_math and actual_code
    result={'source_sha256':sha(__file__),'manifest_sha256':sha(export.REPORT),'fit_sha256':sha(MARGIN.OUT),'gpu':gpu,
            'native_B1_math_token_EOS_exact':actual_math,'native_B4_code_token_score_EOS_exact':actual_code,
            'passed':bool(proved),'independent_opened':False}
    write_json(OUT,result)
    print('cold materialized arithmetic',sha(OUT),result,flush=True)
    return result


if __name__=='__main__':
    run()
