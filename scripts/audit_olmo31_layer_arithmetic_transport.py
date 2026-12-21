"""Replay late full layers from equal-dose canonical arithmetic states on native cache."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import audit_olmo31_semantic_arithmetic_state as source
from scripts.ifeval_run import sha, verify, write_json


BASE, PILOT = source.BASE, source.PILOT
REPORT, WORK = BASE.REPORT/'full_layer_arithmetic_transport', BASE.WORK/'full_layer_arithmetic_transport'
LOCK, OUT = REPORT/'protocol.json', REPORT/'paired.json'
LAYERS = (30,29,27)
DOSES = (.125,.25,.5,.75,1.)
MODES = ('teacher_correct','teacher_wrong','self_correct')


def freeze():
    if LOCK.exists():
        plan = PILOT.READ(LOCK)
        for path,digest in plan['pins'].items():
            verify(Path(path),digest)
        return plan
    prior = source.freeze()
    old = PILOT.READ(source.OUT)
    verify(source.LOCK,old['protocol_sha256'])
    same_self = BASE.REPORT/'semantic_arithmetic_self_control'/'paired.json'
    declared = set(old['state_specific_whole_solve'])
    cases = [r for r in prior['cases'] if r['question']['id'] in declared]
    if len(cases)!=3 or any(not r['prefix'] for r in cases):
        raise ValueError('Expected three earlier verified, nonempty native arithmetic histories')
    plan = {'pins':{str(p):sha(p) for p in (Path(__file__),BASE.LOCK,source.LOCK,source.OUT,same_self)},
            'layers':LAYERS,'alpha_grid':DOSES,'cases':cases,'gpu':1,'cap':prior['cap'],'stops':prior['stops'],
            'min_whole_fit':2,'independent_opened':False,
            'scope':'Actual BF16 greedy decoder state following layers 27, 29 and 30. Verify true and wrong '
                    'Math3.1 and correct fixed-fusion canonical expression argmax on the same canonical '
                    'input tokens. Replay common student history from exactly one native token before the '
                    'target. Replace only this token residual at the selected complete-layer boundary; all '
                    'later attention, FFN, vocabulary logits and updated continuation caches are native. '
                    'Correct, wrong and self-correct displacements have equal prequantization residual L2. '
                    'Pick smallest per-case grid alpha with true top1 and wrong not top1, then one global '
                    'layer with the most selected cases, ties prefer later layers. Run all three arms and '
                    'an exact A/A independent native paired trajectory. Require naturally correct full '
                    'answer and EOS for teacher, failed native and wrong, and at least two such training '
                    'examples to permit causal physical writeback. Self-correct is diagnostic and is not '
                    'used for selection.'}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print('full-layer math path protocol',sha(LOCK),flush=True)
    return plan


@contextmanager
def watch(net,layers):
    states = {}
    class Perturb:
        layer = None
        vector = None
    config = Perturb()
    def bound(i):
        def record(_module,_args,out):
            states[i] = out[0,-1].detach().clone()
            if i == config.layer:
                out = out.clone()
                out[0,-1] = config.vector.to(out.dtype)
            return out
        return record
    handles = [net.model.layers[i].register_forward_hook(bound(i)) for i in layers]
    try:
        yield states,config
    finally:
        for handle in handles:
            handle.remove()


def canon(step,states,input_spec):
    output = step(input_spec['input_ids'])
    action = int(output.logits[0,-1].argmax())
    return {'states':dict(states),'action':action,'expected':input_spec['expected']}


def exact_native(step, case, prefix):
    native, compared = source.reviewed.primary.same_state_prefix(step,case,prefix[:-1],True)
    if native is None or int(native.logits[0,-1].argmax())!=prefix[-1]:
        raise ValueError(f'Native arithmetic proof history drift at {case["id"]}, {compared}')
    cache = native.past_key_values
    first = step([prefix[-1]],deepcopy(cache))
    again = step([prefix[-1]],deepcopy(cache))
    if not torch.equal(first.logits,again.logits):
        raise ValueError('A/A before candidate differs at native head')
    return cache,first


def prefix_delta(v,base,dose):
    return v*(dose/v.norm().clamp_min(1e-8))+base


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)['protocol_sha256'])
        return
    started = monotonic()
    case_records, candidates, observed, arrays = [],{i:{} for i in plan['layers']},[],{}
    native_raw = PILOT.READ(source.WORK/'raw.json')['rows']
    by_native = {r['id']:r['arms']['native'] for r in native_raw}
    verify(source.WORK/'raw.json',PILOT.READ(source.OUT)['raw_sha256'])
    study = BASE.freeze()
    with BASE.models.leases.gpu_lease(plan['gpu']) as device:
        student,tok = BASE.models.open_role(study,'fixed_masked',device)
        teacher,_ = BASE.models.open_role(study,'math31',device)
        steppable = source.reviewed.primary.OLD.steppable
        with steppable(student) as s,steppable(teacher) as t,watch(student,plan['layers']) as (ss,si),watch(teacher,plan['layers']) as (ts,_):
            for item in plan['cases']:
                case = item['question']
                ident = case['id']
                true, wrong = item['sources']['right'],item['sources']['wrong']
                sources = {'teacher_correct':canon(t,ts,true),'teacher_wrong':canon(t,ts,wrong),
                           'self_correct':canon(s,ss,true)}
                cache,native = exact_native(s,case,item['prefix'])
                baseline = {i:ss[i].float() for i in plan['layers']}
                original_action = int(native.logits[0,-1].argmax())
                if original_action!=item['recorded_native']:
                    raise ValueError('Original action differs at frozen proof position')
                local = {'id':ident,'natural_action':original_action,'canonical_top':{mode:v['action'] for mode,v in sources.items()},
                         'canonical_expected':{mode:v['expected'] for mode,v in sources.items()},'layers':{}}
                if any(v['action']!=v['expected'] for v in sources.values()):
                    raise ValueError('One canonical source did not compute its verified expression')
                for layer in plan['layers']:
                    native_residual = baseline[layer]
                    delta = {mode:v['states'][layer].float()-native_residual for mode,v in sources.items()}
                    local['layers'][str(layer)] = []
                    for alpha in plan['alpha_grid']:
                        dose = alpha*delta['teacher_correct'].norm()
                        vectors = {mode:prefix_delta(d,native_residual,dose).to(student.dtype) for mode,d in delta.items()}
                        record = {'alpha':alpha,'dose':float(dose),'arms':{}}
                        for mode,vector in vectors.items():
                            si.layer,si.vector = layer,vector
                            result = s([item['prefix'][-1]],deepcopy(cache))
                            measure = source.summarize_logits(result.logits[0,-1].float(),true['expected'],wrong['expected'],original_action)
                            record['arms'][mode] = measure | {'bf16_pose_l2':float((vector.float()-native_residual).norm())}
                        si.layer,si.vector = None,None
                        local['layers'][str(layer)].append(record)
                        if ident not in candidates[layer] and (record['arms']['teacher_correct']['token']==true['expected']
                                                            and record['arms']['teacher_wrong']['token']!=true['expected']):
                            candidates[layer][ident] = vectors,record
                case_records.append(local)
                print('full-layer local',ident,{i: candidates[i].get(ident,({},{}))[1].get('alpha') for i in plan['layers']},
                      round(monotonic()-started,1),flush=True)
            ranking = [i for i in plan['layers'] if candidates[i]]
            chosen = max(ranking,key=lambda i:len(candidates[i])) if ranking else None
            if chosen is not None:
                for item in plan['cases']:
                    case,prefix = item['question'],item['prefix']
                    ident = case['id']
                    if ident not in candidates[chosen]:
                        continue
                    cache,native = exact_native(s,case,prefix)
                    base_residual = ss[chosen].float()
                    native_result,_,_ = PILOT.PROOF.branch_rollout(s,tok,case,plan,native,prefix,[])
                    extent = len(prefix)+128
                    native_aa = PILOT.all_tokens(native_result)[:extent]==PILOT.all_tokens(by_native[ident])[:extent]
                    if not native_aa or native_result['strict']:
                        raise ValueError('Native final continuation does not reproduce known failure in A/A')
                    vectors,selected = candidates[chosen][ident]
                    records = {'id':ident,'alpha':selected['alpha'],'dose':selected['dose'],'native_aa_128':native_aa,
                               'arms':{'native':native_result}}
                    token = ident.split('-')[-1]
                    arrays[f'base_{token}'] = base_residual.cpu().numpy()
                    for mode,vector in vectors.items():
                        si.layer,si.vector = chosen,vector
                        act = s([prefix[-1]],deepcopy(cache))
                        si.layer,si.vector = None,None
                        if int(act.logits[0,-1].argmax())!=selected['arms'][mode]['token']:
                            raise ValueError('Selected full-layer action differs on a fresh clone')
                        released,_,_=PILOT.PROOF.branch_rollout(s,tok,case,plan,act,prefix,[])
                        records['arms'][mode] = released
                        arrays[f'{mode}_{token}'] = vector.float().cpu().numpy()
                        print('full-layer release',ident,mode,PILOT.brief(released),round(monotonic()-started,1),flush=True)
                    observed.append(records)
    raw, bundle = WORK/'raw.json',WORK/'layer_targets.npz'
    write_json(raw,{'case_records':case_records,'arms':observed,'layer':chosen})
    np.savez(bundle,**arrays)
    winners = [r['id'] for r in observed if r['arms']['teacher_correct']['strict']
               and not r['arms']['teacher_wrong']['strict'] and not r['arms']['native']['strict']]
    summary = {'protocol_sha256':sha(LOCK),'raw_sha256':sha(raw),'layer_targets_sha256':sha(bundle),
               'local_case_counts':{str(i):len(candidates[i]) for i in plan['layers']},'local_cases':case_records,
               'layer':chosen,'state_specific_full_solve':winners,'ready_for_physical_fit':len(winners)>=plan['min_whole_fit'],
               'native_releases':[r | {'arms':{mode:PILOT.brief(a) for mode,a in r['arms'].items()}} for r in observed],
               'seconds':round(monotonic()-started,2),'independent_opened':False}
    write_json(OUT,summary)
    print('full-layer math output',sha(OUT),chosen,winners,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','run'))
    args=parser.parse_args()
    plan=freeze()
    if args.stage=='run':
        run(plan)
