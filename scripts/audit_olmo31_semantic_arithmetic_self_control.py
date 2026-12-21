"""Check whether the recipient's own exact arithmetic state gives the same recovery."""

from pathlib import Path
from time import monotonic

import torch

from scripts import audit_olmo31_semantic_arithmetic_state as study
from scripts.ifeval_run import sha, verify, write_json


BASE, PILOT = study.BASE, study.PILOT
REPORT, WORK = BASE.REPORT/'semantic_arithmetic_self_control', BASE.WORK/'semantic_arithmetic_self_control'
LOCK, OUT = REPORT/'protocol.json', REPORT/'paired.json'


def freeze():
    if LOCK.exists():
        lock = PILOT.READ(LOCK)
        for path, digest in lock['pins'].items():
            verify(Path(path), digest)
        return lock
    case_plan = study.freeze()
    previous = PILOT.READ(study.OUT)
    verify(study.LOCK,previous['protocol_sha256'])
    rows = {r['id']:r for r in previous['rows']}
    cases = []
    for item in case_plan['cases']:
        row = rows[item['question']['id']]
        if row['id'] in previous['state_specific_whole_solve']:
            cases.append(item|{'math_teacher_dose_l2':row['arith_state_l2'],'math_teacher':row['arms']['true_state'],
                               'previous_native':row['arms']['native']})
    if not cases:
        raise ValueError('No previously verified arithmetic teacher state')
    lock = {'pins':{str(p):sha(p) for p in (Path(__file__),study.LOCK,study.OUT,BASE.LOCK)},
            'gpu':1,'cases':cases,'cap':case_plan['cap'],'stops':case_plan['stops'],'independent_opened':False,
            'scope':'Compute the same correct canonical expression from the identical token sequence using '
                    'the unmodified receiving model. Require its own correct top token. At the identical '
                    'receiver history, match the fixed Math3.1 residual L2 without reselecting doses, '
                    'use the fixed native head and free remainder with an unchanged cache. Compare every '
                    'predefined successful teacher source; no calibration on static or unseen outcomes.'}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,lock)
    return lock


@torch.inference_mode()
def run(lock):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)['protocol_sha256'])
        return
    start = monotonic()
    all_rows = []
    with BASE.models.leases.gpu_lease(lock['gpu']) as device:
        model,tok = BASE.models.open_role(BASE.freeze(),'fixed_masked',device)
        with study.reviewed.primary.OLD.steppable(model) as step,study.state_capture(model,step,False) as capture:
            for item in lock['cases']:
                case, good = item['question'], item['sources']['right']
                short, short_feature = capture(good['input_ids'])
                canonical_token = int(short.logits[0,-1].argmax())
                native, destination = capture(case['input_ids'])
                for i in item['prefix']:
                    if int(native.logits[0,-1].argmax())!=i:
                        raise ValueError('Fixed native receiver trace differs')
                    native,destination = capture([i],native.past_key_values)
                if int(native.logits[0,-1].argmax())!=item['recorded_native']:
                    raise ValueError('Fixed native action differs')
                old = destination['residual'].float()
                vector = short_feature['residual'].float()-old
                dose = item['math_teacher_dose_l2']
                delta = dose*vector/vector.norm()
                projected = study.projection(model,old+delta)
                local = study.summarize_logits(projected,good['expected'],item['sources']['wrong']['expected'],
                                               item['recorded_native'])
                row = {'id':case['id'],'self_canonical_top':canonical_token,'self_canonical_verified':canonical_token==good['expected'],
                       'self_l2':float(delta.norm()),'self_bf16_l2':float(((old+delta).to(model.dtype).float()-old).norm()),
                       'teacher_l2':dose,'teacher':item['math_teacher'],'native':item['previous_native'],'self_local':local}
                if row['self_canonical_verified']:
                    result,_,_ = PILOT.PROOF.branch_rollout(step,tok,case,lock,native,item['prefix'],[local['token']])
                    row['self']=result
                all_rows.append(row)
                print(case['id'],row['self_canonical_verified'],local,PILOT.brief(row['self']) if 'self' in row else None,
                      round(monotonic()-start,1),flush=True)
    raw = WORK/'raw.json'
    write_json(raw,{'rows':all_rows,'protocol_sha256':sha(LOCK)})
    brief = [{k:v for k,v in row.items() if k!='self'} | ({'self':PILOT.brief(row['self'])} if 'self' in row else {})
             for row in all_rows]
    write_json(OUT,{'protocol_sha256':sha(LOCK),'source_sha256':sha(study.OUT),'raw_sha256':sha(raw),
                    'independent_opened':False,'rows':brief,'teacher_strict':sum(row['teacher']['strict'] for row in brief),
                    'self_strict':sum(row.get('self',{}).get('strict',False) for row in brief)})


if __name__=='__main__':
    run(freeze())
