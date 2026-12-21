"""Account for the actual final FFN RMSNorm in the arithmetic weight writeback."""

from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import audit_olmo31_semantic_arithmetic_writeback as naive
from scripts.ifeval_run import sha, verify, write_json


BASE, PILOT, source = naive.BASE, naive.PILOT, naive.source
REPORT, WORK = BASE.REPORT/'semantic_arithmetic_norm_writeback', BASE.WORK/'semantic_arithmetic_norm_writeback'
LOCK, OUT = REPORT/'protocol.json', REPORT/'paired.json'


def freeze():
    if LOCK.exists():
        lock = PILOT.READ(LOCK)
        for path,digest in lock['pins'].items():
            verify(Path(path),digest)
        return lock
    old = naive.freeze()
    proof = PILOT.READ(naive.OUT)
    verify(naive.LOCK,proof['protocol_sha256'])
    donor = PILOT.READ(source.OUT)
    lock = {'pins':{str(p):sha(p) for p in (Path(__file__),naive.LOCK,naive.OUT,source.LOCK,source.OUT)},
            'witnesses':donor['state_specific_whole_solve'],'gpu':1,'cap':old['cap'],'stops':old['stops'],
            'minimum_local_witnesses':2,'independent_opened':False,
            'scope':'At the intact B1 receiver history, replay the exact last FFN post-RMSNorm residual '
                    'addition. Invert target post-norm direction while retaining the observed pre-norm RMS '
                    'on each fixed truthful and foil source independently. Evaluate this exact BF16 '
                    'architectural projection before materializing a new same-size paired BF16 candidate. '
                    'At least two differential projected local witnesses permit the guarded rank-at-most-'
                    'three down-projection fit. Preserve full fit witnesses, onset and prior train guards '
                    'for checkpoint eligibility. No tuning, heldout access, or oracle token in static generation.'}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,lock)
    print('normalized physical protocol',sha(LOCK),flush=True)
    return lock


def invert(norm, x, delta):
    g = norm.weight.detach().float()
    if bool((g==0).any()):
        raise ValueError('The final FFN norm gain is exactly zero for a target component')
    native_component = norm(x).float()
    direction = (native_component+delta)/g
    target = direction*(x.float().square().mean().sqrt()/direction.square().mean().sqrt())
    return target.to(x.dtype)


@torch.inference_mode()
def causal_geometry(model,tok,items,arrays):
    layer = model.model.layers[-1]
    norm = layer.post_feedforward_layernorm
    snapshot, local, donors = {}, [], {'correct_state':{},'wrong_state':{}}
    def residue(_layer, args):
        snapshot['skip'] = args[0][0,-1].detach().clone()
    def down_result(_layer, _args, value):
        snapshot['pre_rms'] = value[0,-1].detach().clone()
    handles=[layer.mlp.register_forward_pre_hook(residue),layer.mlp.down_proj.register_forward_hook(down_result)]
    try:
        with source.reviewed.primary.OLD.steppable(model) as step,source.state_capture(model,step,False) as take:
            for item in items:
                q = item['question']
                key = q['id'].split('-')[-1]
                native, baseline = take(q['input_ids'])
                for token in item['prefix']:
                    if int(native.logits[0,-1].argmax())!=token:
                        raise ValueError('Exact native prefix changed during sublayer check')
                    native, baseline = take([token],native.past_key_values)
                x, skip = snapshot['pre_rms'], snapshot['skip']
                expected = item['sources']['right']['expected']
                fake = item['sources']['wrong']['expected']
                reconstruct = skip+norm(x)
                original = baseline['residual']
                if not torch.equal(reconstruct,original) or not torch.equal(
                    original,torch.tensor(arrays[f's_{key}'],device=model.device).to(model.dtype)):
                    raise ValueError('Actual final layer arithmetic does not match BF16 saved native residual')
                record = {'id':q['id'],'native_reconstruction_exact':True,'native_action':int(native.logits[0,-1].argmax()),
                          'target':expected,'foil':fake,'pre_norm_l2':float(x.float().norm()),'options':{}}
                for mode,name in (('correct_state','delta'),('wrong_state','foil')):
                    delta = torch.tensor(arrays[f'{name}_{key}'],device=model.device)
                    predicted = invert(norm,x,delta)
                    reconstructed = skip + norm(predicted)
                    movement = predicted.float()-x.float()
                    effective = reconstructed.float()-original.float()
                    scores = source.projection(model,reconstructed)
                    record['options'][mode] = {'pre_norm_change_l2':float(movement.norm()),
                                               'real_residual_l2':float(effective.norm()),
                                               'ideal_residual_l2':float(delta.norm()),
                                               'real_minus_ideal_l2':float((effective-delta).norm()),
                                               **source.summarize_logits(scores,expected,fake,record['native_action'])}
                    donors[mode][q['id']]=movement
                local.append(record)
                print('normalized reachability',record,flush=True)
    finally:
        for hook in handles:
            hook.remove()
    return local,donors


@torch.inference_mode()
def run(lock):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)['protocol_sha256'])
        return
    original_plan, source_plan, guard_plan = BASE.freeze(),source.freeze(),naive.freeze()
    donor = PILOT.READ(source.OUT)
    selected = [q for q in source_plan['cases'] if q['question']['id'] in lock['witnesses']]
    path = source.WORK/'train_residual_witnesses.npz'
    verify(path,donor['features_sha256'])
    base_resource = naive.by_id(BASE.raw_rows('fixed_masked'))
    code_plan = PILOT.READ(naive.code.LOCK)
    code_inputs = naive.by_id(naive.code.cases(code_plan,'fit'))
    code_history = naive.by_id(PILOT.READ(naive.CODE_ACTIVATIONS)['rows'])
    math = [(q,base_resource[q['id']]) for q in original_plan['cases'] if q['id'] in guard_plan['protected_math_ids']]
    code = [(code_inputs[i],code_history[i]) for i in guard_plan['fit_code_ids']]
    started = monotonic()
    physical, free, math_native, code_native = {}, {}, [], []
    actual_guard_count, effective_rank = 0, 0
    with BASE.models.leases.gpu_lease(lock['gpu']) as device, np.load(path) as arrays:
        model,tok = BASE.models.open_role(original_plan,'fixed_masked',device)
        traced, targets = causal_geometry(model,tok,selected,arrays)
        winners = [row['id'] for row in traced if row['options']['correct_state']['token']==row['target']
                   and row['options']['wrong_state']['token']!=row['target']]
        tmp = WORK/'reachability.json'
        write_json(tmp,{'protocol_sha256':sha(LOCK),'rows':traced,'eligible':winners})
        if len(winners)>=lock['minimum_local_witnesses']:
            chosen = [q for q in selected if q['question']['id'] in winners]
            down = model.model.layers[-1].mlp.down_proj
            original = down.weight.detach().clone()
            guards = naive.capture_guard(model,down,[*math,*code],guard_plan['guard_points'],lock['stops'])
            z = torch.tensor(np.stack([arrays[f'z_{i.split("-")[-1]}'] for i in winners]),device=device)
            exact, effective_rank = naive.exact_basis(z,guards)
            actual_guard_count = len(guards)
            responses = {mode:torch.stack([targets[mode][i] for i in winners]) for mode in targets}
            movements = {mode:responses[mode].T @ exact for mode in responses}
            foil_scale = movements['correct_state'].norm()/movements['wrong_state'].norm()
            movements['wrong_state'] *= foil_scale
            responses['wrong_state'] *= foil_scale
            try:
                for mode,movement in movements.items():
                    physical[mode] = naive.stats(model,down,original,movement,responses[mode],z,guards)
                    print('normalized weight',mode,physical[mode],flush=True)
                    free[mode] = naive.free_pair(model,tok,lock,chosen)
                by_arm = {mode:naive.by_id(rows) for mode,rows in free.items()}
                passed = all(by_arm['correct_state'][i]['exact_prefix'] and by_arm['correct_state'][i]['trace']['strict']
                             and not by_arm['wrong_state'][i]['trace']['strict'] for i in winners)
                if passed and set(winners)==set(lock['witnesses']):
                    down.weight.copy_((original.float()+movements['correct_state']).to(original.dtype))
                    code_native,_,_=naive.code.generate(model,tok,[q for q,_ in code],code_plan,lock['stops'])
                    with naive.olmo_layer_rope(model):
                        for j in range(0,len(original_plan['cases']),original_plan['batch']):
                            block=original_plan['cases'][j:j+original_plan['batch']]
                            math_native.extend(BASE.prior.TRIAL.run_batch(model,tok,block,original_plan))
            finally:
                down.weight.copy_(original)
    raw = WORK/'raw.json'
    write_json(raw,{'traces':traced,'whole_free':free,'code_guard':code_native,'math_guard':math_native})
    brief = {mode:[{k:v for k,v in row.items() if k!='trace'} | PILOT.brief(row['trace']) for row in rows]
             for mode,rows in free.items()}
    code_guard = [q['id'] for q in code_native if q['strict']]
    math_guard = [q['id'] for q in math_native if q['strict']]
    retention = len(code_native)>0 and {q['id'] for q,h in code if h['strict']}.issubset(code_guard) and \
                {q['id'] for q,_ in math}.issubset(math_guard)
    write_json(OUT,{'protocol_sha256':sha(LOCK),'raw_sha256':sha(raw),'reachability':traced,'local_differential':winners,
                    'actual_weight_writes':len(physical),'physical':physical,'whole_free':brief,'code_guard':code_guard,
                    'math_guard':math_guard,'guard_positions':actual_guard_count,'guard_rank':effective_rank,
                    'eligible_checkpoint':retention,'independent_opened':False,'seconds':round(monotonic()-started,2)})
    print('normalized physical receipt',sha(OUT),winners,retention,flush=True)


if __name__=='__main__':
    run(freeze())
