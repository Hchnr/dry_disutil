"""Compile full-layer arithmetic transport into a same-size attention output matrix."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from scripts import audit_olmo31_layer_arithmetic_transport as transport
from scripts import audit_olmo31_semantic_arithmetic_writeback as guarded
from scripts.ifeval_run import sha, verify, write_json


BASE,PILOT=transport.BASE,transport.PILOT
REPORT,WORK=BASE.REPORT/'full_layer_arithmetic_attention_writeback',BASE.WORK/'full_layer_arithmetic_attention_writeback'
LOCK,OUT=REPORT/'protocol.json',REPORT/'paired.json'
MODES=('teacher_correct','teacher_wrong')
STEPS=36


def freeze():
    if LOCK.exists():
        lock=PILOT.READ(LOCK)
        for path,digest in lock['pins'].items():
            verify(Path(path),digest)
        return lock
    planned,guards=transport.freeze(),guarded.freeze()
    refs=(Path(__file__),transport.LOCK,guarded.LOCK,BASE.LOCK,guarded.code.LOCK,guarded.CODE_ACTIVATIONS)
    lock={'pins':{str(p):sha(p) for p in refs},'gpu':2,'cap':planned['cap'],'stops':planned['stops'],
          'minimum_source_solutions':2,'steps':STEPS,'learning_rate':.25,'cap_norm_fraction':.006,
          'logit_window':24,'code_guard_ids':guards['fit_code_ids'],'math_guard_ids':guards['protected_math_ids'],
          'guard_points':guards['guard_points'],'independent_opened':False,
          'scope':'In the selected complete-layer replay, use only causally verified whole-solve witnesses. '
          'Write an at-most-three-rank increment to that layer attention o_proj. Capture native o_proj '
          'input and null out train-only protected code and math feature span. Fit centered full-suffix '
          'logits (union of fixed teacher-correct/wrong/native top 24) by 36 fixed Adam steps through '
          'the actual remaining BF16 layers, with no coordinate-wise inverse RMS gain. Use equal '
          'prequantization weight L2 for opposite-content donor targets. Candidates are full in-memory '
          'BF16 physical matrices under native greedy decoding and code/math start-to-EOS preservation. '
          'No independent training, frozen candidate inspection, or evaluation.'}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,lock)
    print('attention writer protocol',sha(LOCK),flush=True)
    return lock


def fit(optimal_logits,module,basis,step,contexts,steps,rate,norm_cap,width,mode):
    weight=torch.nn.Parameter(torch.zeros((len(contexts),module.out_features),device=basis.device))
    optimizer=torch.optim.Adam([weight],lr=rate)
    with torch.no_grad():
        goal=[]
        for context in contexts:
            variants=optimal_logits[context['id']]
            indices=torch.cat([logits.topk(width).indices for logits in variants.values()]).unique()
            scores=variants[mode][indices]
            goal.append((indices,scores-scores.mean()))
    def perturb(_module,args,out):
        return (out.float()+F.linear(F.linear(args[0].float(),basis),weight.T)).to(out.dtype)
    hook=module.register_forward_hook(perturb)
    trajectory=[]
    try:
        for index in range(steps):
            optimizer.zero_grad(set_to_none=True)
            total=0.
            for context,(ids,wanted) in zip(contexts,goal,strict=True):
                row=step([context['prefix'][-1]],deepcopy(context['cache'])).logits[0,-1].float()[ids]
                error=F.mse_loss(row-row.mean(),wanted)/len(contexts)
                error.backward()
                total+=float(error.detach())
            optimizer.step()
            with torch.no_grad():
                size=(weight.T @ basis).norm()
                weight.mul_(torch.clamp(norm_cap/size, max=1.))
            if index in (0,7,15,23,31,steps-1):
                trajectory.append({'step':index,'logit_mse':total,'frobenius':float(size)})
                print('attention fit',mode,trajectory[-1],flush=True)
    finally:
        hook.remove()
    return weight.detach(),trajectory


def module_capture(module):
    values={}
    def record(_module,args):
        values['last']=args[0][0,-1].detach().float().clone()
    return values,module.register_forward_pre_hook(record)


def local_sources(model,step,layer,selected,targets,dimension):
    q_records, source_logits, vectors=[],{},[]
    activation,handle=module_capture(dimension)
    try:
        with transport.watch(model,(layer,)) as (_,switch):
            for item in selected:
                q,prefix=item['question'],item['prefix']
                identity=q['id']; key=identity.split('-')[-1]
                cache,baseline=transport.exact_native(step,q,prefix)
                if int(baseline.logits[0,-1].argmax())!=item['recorded_native']:
                    raise ValueError('Original native action changed before gradient fit')
                vectors.append(activation['last'])
                q_records.append({'id':identity,'prefix':prefix,'cache':cache})
                source_logits[identity]={'native':baseline.logits[0,-1].float().clone()}
                for label in MODES:
                    v=torch.as_tensor(targets[f'{label}_{key}'],device=model.device)
                    switch.layer,switch.vector=layer,v
                    run=step([prefix[-1]],deepcopy(cache))
                    source_logits[identity][label]=run.logits[0,-1].float().clone()
                switch.layer,switch.vector=None,None
    finally:
        handle.remove()
    return q_records,source_logits,torch.stack(vectors)


def realized(model,module,original,movement,z,guards):
    updated=(original.float()+movement).to(original.dtype)
    shift=updated.float()-original.float()
    module.weight.copy_(updated)
    return {'l2':float(shift.norm()),'l2_fraction':float(shift.norm()/original.float().norm()),
            'changed':int((updated!=original).sum()),'parameters':sum(p.numel() for p in model.parameters()),
            'max_guard_preact_l2':float((guards @ shift.T).norm(dim=-1).max()),
            'target_preact_l2':(z@shift.T).norm(dim=-1).tolist()}


def run(lock):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)['protocol_sha256'])
        return
    source=PILOT.READ(transport.OUT)
    verify(transport.LOCK,source['protocol_sha256'])
    if len(source['state_specific_full_solve'])<lock['minimum_source_solutions']:
        write_json(OUT,{'protocol_sha256':sha(LOCK),'source_sha256':sha(transport.OUT),'source_gate':False,
                        'actual_weight_writes':0,'independent_opened':False})
        return
    plan, donor=BASE.freeze(),transport.freeze()
    chosen=set(source['state_specific_full_solve'])
    selected=[q for q in donor['cases'] if q['question']['id'] in chosen]
    layer=source['layer']; bundle=transport.WORK/'layer_targets.npz'
    verify(bundle,source['layer_targets_sha256'])
    math_history=guarded.by_id(BASE.raw_rows('fixed_masked'))
    code_plan=PILOT.READ(guarded.code.LOCK)
    code_rows=guarded.by_id(guarded.code.cases(code_plan,'fit'))
    code_history=guarded.by_id(PILOT.READ(guarded.CODE_ACTIVATIONS)['rows'])
    math_guards=[(q,math_history[q['id']]) for q in plan['cases'] if q['id'] in lock['math_guard_ids']]
    code_guards=[(code_rows[q],code_history[q]) for q in lock['code_guard_ids']]
    started=monotonic()
    with BASE.models.leases.gpu_lease(lock['gpu']) as device,np.load(bundle) as targets:
        torch.set_float32_matmul_precision('highest')
        net,tok=BASE.models.open_role(plan,'fixed_masked',device)
        module=net.model.layers[layer].self_attn.o_proj
        original=module.weight.detach().clone()
        with torch.no_grad():
            guards=guarded.capture_guard(net,module,[*math_guards,*code_guards],lock['guard_points'],lock['stops'])
        adjustments,losses={},{}
        steppable=transport.source.reviewed.primary.OLD.steppable
        with steppable(net) as step:
            with torch.no_grad():
                contexts,logits,z=local_sources(net,step,layer,selected,targets,module)
                expected={q['question']['id']:q['sources']['right']['expected'] for q in selected}
                if any(int(logits[i]['teacher_correct'].argmax())!=value for i,value in expected.items()):
                    raise ValueError('Teacher-projected BF16 true actions changed on fit GPU')
                basis,guard_rank=guarded.exact_basis(z,guards)
                cap=lock['cap_norm_fraction']*original.float().norm()
            for mode in MODES:
                shifts,losses[mode]=fit(logits,module,basis,step,contexts,lock['steps'],lock['learning_rate'],
                                        cap,lock['logit_window'],mode)
                adjustments[mode]=shifts.T @ basis
        with torch.no_grad():
            delta=adjustments['teacher_correct']
            negative=adjustments['teacher_wrong']
            negative*=delta.norm()/negative.norm().clamp_min(1e-12)
            local,weights,cold,code_native,math_native={},{},{},[],[]
            try:
                for mode,adjustment in adjustments.items():
                    weights[mode]=realized(net,module,original,adjustment,z,guards)
                    with steppable(net) as step:
                        rows={}
                        for item in selected:
                            st,_=transport.source.reviewed.primary.same_state_prefix(
                                step,item['question'],item['prefix'],False)
                            rows[item['question']['id']]=int(st.logits[0,-1].argmax())
                        local[mode]=rows
                    print('attention BF16 local',mode,local[mode],weights[mode],flush=True)
                    cold[mode]=guarded.free_pair(net,tok,lock,selected)
                score={mode:guarded.by_id(rows) for mode,rows in cold.items()}
                wins=[i for i in sorted(chosen) if score['teacher_correct'][i]['trace']['strict']
                      and score['teacher_correct'][i]['exact_prefix']
                      and not score['teacher_wrong'][i]['trace']['strict']]
                if len(wins)==len(chosen):
                    module.weight.copy_((original.float()+delta).to(original.dtype))
                    code_native,_,_=guarded.code.generate(net,tok,list(code_rows.values()),code_plan,lock['stops'])
                    with guarded.olmo_layer_rope(net):
                        for index in range(0,len(plan['cases']),plan['batch']):
                            block=plan['cases'][index:index+plan['batch']]
                            math_native.extend(BASE.prior.TRIAL.run_batch(net,tok,block,plan))
                    code_kept={r['id'] for r in code_native if r['strict']}
                    math_kept={r['id'] for r in math_native if r['strict']}
                    eligible=math_kept.issuperset(lock['math_guard_ids']) and code_kept.issuperset(
                        q for q,r in code_history.items() if r['strict'])
                    if eligible:
                        from safetensors.torch import save_file
                        save_file({f'model.layers.{layer}.self_attn.o_proj.weight':module.weight.detach().cpu()},
                                  WORK/'physical_weight.safetensors')
                else:
                    eligible=False
            finally:
                module.weight.copy_(original)
    raw=WORK/'raw.json'
    write_json(raw,{'cold':cold,'math_guard':math_native,'code_guard':code_native})
    thin={mode:[{k:v for k,v in row.items() if k!='trace'}|PILOT.brief(row['trace']) for row in rows]
          for mode,rows in cold.items()}
    write_json(OUT,{'protocol_sha256':sha(LOCK),'source_sha256':sha(transport.OUT),'raw_sha256':sha(raw),
                    'source_gate':True,'layer':layer,'guard_positions':len(guards),'guard_rank':guard_rank,
                    'fit_logs':losses,'physical':weights,'physical_local':local,'actual_weight_writes':2,
                    'cold':thin,'whole_math_wins':wins,'prior_math_strict':[r['id'] for r in math_native if r['strict']],
                    'code_strict':[r['id'] for r in code_native if r['strict']],'eligible_checkpoint':eligible,
                    'weight_asset_sha256':sha(WORK/'physical_weight.safetensors') if eligible else None,
                    'independent_opened':False,'seconds':round(monotonic()-started,2)})
    print('attention physical receipt',sha(OUT),wins,eligible,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','run'))
    args=parser.parse_args()
    lock=freeze()
    if args.stage=='run':
        run(lock)
