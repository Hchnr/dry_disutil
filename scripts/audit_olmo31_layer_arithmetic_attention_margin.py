"""Fit direct native argmax margins in protected attention features."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from scripts import audit_olmo31_layer_arithmetic_attention_writeback as former
from scripts.ifeval_run import sha, verify, write_json


BASE,PILOT,transport=former.BASE,former.PILOT,former.transport
guarded=former.guarded
REPORT,WORK=BASE.REPORT/'full_layer_arithmetic_attention_margin',BASE.WORK/'full_layer_arithmetic_attention_margin'
LOCK,OUT=REPORT/'protocol.json',REPORT/'paired.json'
MODES=former.MODES


def freeze():
    if LOCK.exists():
        lock=PILOT.READ(LOCK)
        for path,digest in lock['pins'].items():
            verify(Path(path),digest)
        return lock
    existing=former.freeze()
    dynamic=PILOT.READ(transport.OUT)
    verify(transport.LOCK,dynamic['protocol_sha256'])
    out={'pins':{str(p):sha(p) for p in (Path(__file__),former.LOCK,transport.LOCK,transport.OUT,guarded.LOCK)},
         'layer':dynamic['layer'],'id_set':dynamic['state_specific_full_solve'],'cap':existing['cap'],'stops':existing['stops'],
         'gpu':1,'maximum_relative_weight_l2':.012,'target_margin':.375,'max_steps':32,'learning_rate':.015,
         'scope':'This follow-up fits the genuine projected per-arm top actions directly and stops on a fixed '
         'full-vocabulary positive margin. Fit the same three authorized train-only witnesses. Compute an '
         'orthonormal basis in the guard null space, additionally protecting every available pre-choice '
         'position from each native recipient witness, and use paired equal weight displacement with unchanged '
         'BF16 native decoder. Execute all original training math and matched functional code guards if at '
         'least one same-history truthful whole-solve gain occurs without opposite-control rescue, and '
         'require positive unseen math evidence separately for any generalization claim.',
         'independent_opened':False}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,out)
    print('attention margin protocol',sha(LOCK),flush=True)
    return out


@torch.no_grad()
def archive_onset(step,linear,items):
    activations=[]
    def stash(_module,args):
        activations.append(args[0][0].float().detach().clone())
    watch=linear.register_forward_pre_hook(stash)
    try:
        for q in items:
            # Stop one token before the target-producing forward pass.
            st,_=transport.source.reviewed.primary.same_state_prefix(step,q['question'],q['prefix'][:-1],True)
            if st is None:
                raise ValueError('Invalid native onset while building math-only protection')
    finally:
        watch.remove()
    return torch.cat(activations,dim=0)


def fit_margin(logits,layer,basis,step,contexts,lock,mode,cap):
    weights=torch.nn.Parameter(torch.zeros(len(contexts),layer.out_features,device=basis.device))
    optimizer=torch.optim.Adam([weights],lr=lock['learning_rate'])
    desired=[int(logits[context['id']][mode].argmax()) for context in contexts]
    def adapt(_module,args,out):
        return (out.float()+F.linear(F.linear(args[0].float(),basis),weights.T)).to(out.dtype)
    hook=layer.register_forward_hook(adapt)
    track=[]
    try:
        for iteration in range(lock['max_steps']):
            optimizer.zero_grad(set_to_none=True)
            measured=[]
            for context,target in zip(contexts,desired,strict=True):
                row=step([context['prefix'][-1]],deepcopy(context['cache'])).logits[0,-1].float()
                logits_without_target=torch.cat((row[:target],row[target+1:]))
                margin=row[target]-logits_without_target.max()
                loss=F.relu(lock['target_margin']-margin)/len(contexts)
                measured.append(float(margin.detach()))
                loss.backward()
            track.append(measured)
            if min(measured)>=lock['target_margin']:
                break
            optimizer.step()
            with torch.no_grad():
                weights.mul_(torch.clamp(cap/weights.norm().clamp_min(1e-12),max=1.))
            if iteration in (0,3,7,15,23,31):
                print('margin fit',mode,iteration,measured,float(weights.norm()),flush=True)
    finally:
        hook.remove()
    return weights.detach().T@basis,track


def run(lock):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)['protocol_sha256'])
        return
    started=monotonic()
    study,dynamic,old=BASE.freeze(),transport.freeze(),former.freeze()
    receipt=PILOT.READ(transport.OUT)
    ids=set(lock['id_set'])
    items=[q for q in dynamic['cases'] if q['question']['id'] in ids]
    feature=transport.WORK/'layer_targets.npz'; verify(feature,receipt['layer_targets_sha256'])
    base_math=guarded.by_id(BASE.raw_rows('fixed_masked'))
    code_plan=PILOT.READ(guarded.code.LOCK)
    code_source=guarded.by_id(guarded.code.cases(code_plan,'fit'))
    code_history=guarded.by_id(PILOT.READ(guarded.CODE_ACTIVATIONS)['rows'])
    old_guard=[(q,base_math[q['id']]) for q in study['cases'] if q['id'] in old['math_guard_ids']]
    old_guard.extend((code_source[i],code_history[i]) for i in old['code_guard_ids'])
    with BASE.models.leases.gpu_lease(lock['gpu']) as gpu,np.load(feature) as arrays:
        torch.set_float32_matmul_precision('highest')
        model,tok=BASE.models.open_role(study,'fixed_masked',gpu)
        layer=model.model.layers[lock['layer']].self_attn.o_proj
        weight=layer.weight.detach().clone()
        with torch.no_grad():
            any_guard=guarded.capture_guard(model,layer,old_guard,old['guard_points'],lock['stops'])
        steppable=transport.source.reviewed.primary.OLD.steppable
        deltas,histories={},{}
        with steppable(model) as step:
            with torch.no_grad():
                prior=archive_onset(step,layer,items)
                contexts,logits,z=former.local_sources(model,step,lock['layer'],items,arrays,layer)
                guards=torch.cat((any_guard,prior))
                dual,constraint_rank=guarded.exact_basis(z,guards)
                orthogonal=torch.linalg.qr(dual.T).Q.T.contiguous()
                max_dose=lock['maximum_relative_weight_l2']*weight.float().norm()
            for mode in MODES:
                deltas[mode],histories[mode]=fit_margin(logits,layer,orthogonal,step,contexts,lock,mode,max_dose)
        proofs,states,cold,code,math={},{},{},[],[]
        with torch.no_grad():
            true,foil=deltas['teacher_correct'],deltas['teacher_wrong']
            foil*=true.norm()/foil.norm().clamp_min(1e-12)
            try:
                for mode,change in deltas.items():
                    proofs[mode]=former.realized(model,layer,weight,change,z,guards)
                    choices={}
                    with steppable(model) as step:
                        for q in items:
                            state,_=transport.source.reviewed.primary.same_state_prefix(step,q['question'],q['prefix'],False)
                            choices[q['question']['id']]=int(state.logits[0,-1].argmax())
                    states[mode]=choices
                    print('margin compiled',mode,choices,proofs[mode],flush=True)
                    cold[mode]=guarded.free_pair(model,tok,lock,items)
                pair={mode:guarded.by_id(rows) for mode,rows in cold.items()}
                positive=[i for i in sorted(ids) if pair['teacher_correct'][i]['trace']['strict']
                          and pair['teacher_correct'][i]['exact_prefix'] and not pair['teacher_wrong'][i]['trace']['strict']]
                retained=False
                if positive:
                    layer.weight.copy_((weight.float()+true).to(weight.dtype))
                    code,_,_=guarded.code.generate(model,tok,list(code_source.values()),code_plan,lock['stops'])
                    with guarded.olmo_layer_rope(model):
                        for index in range(0,len(study['cases']),study['batch']):
                            batch=study['cases'][index:index+study['batch']]
                            math.extend(BASE.prior.TRIAL.run_batch(model,tok,batch,study))
                    retained={r['id'] for r in code if r['strict']}.issuperset(i for i,r in code_history.items() if r['strict'])
                    retained=retained and {r['id'] for r in math if r['strict']}.issuperset(old['math_guard_ids'])
                    if retained:
                        from safetensors.torch import save_file
                        key=f'model.layers.{lock["layer"]}.self_attn.o_proj.weight'
                        save_file({key:layer.weight.detach().cpu()},WORK/'physical_weight.safetensors')
            finally:
                layer.weight.copy_(weight)
    cold_summary={m:[{k:v for k,v in r.items() if k!='trace'}|PILOT.brief(r['trace']) for r in rows] for m,rows in cold.items()}
    raw=WORK/'raw.json'
    write_json(raw,{'cold':cold,'math':math,'code':code})
    write_json(OUT,{'protocol_sha256':sha(LOCK),'raw_sha256':sha(raw),'physical':proofs,'fit_margins':histories,'physical_local':states,
                    'cold':cold_summary,'guard_positions':len(guards),'guard_rank':constraint_rank,'witness_live_guard_positions':len(prior),
                    'actual_weight_writes':2,'witnesses':positive,'train_math_rows':[{'id':r['id'],**BASE.prior.brief(r)} for r in math],
                    'code_rows':[{k:v for k,v in r.items() if k!='tokens'} for r in code],
                    'train_code_exact_replay':sum(r['tokens']==code_history[r['id']]['tokens'] for r in code),
                    'train_code_keeps_known_strict':retained,'weight_asset_sha256':sha(WORK/'physical_weight.safetensors') if retained else None,
                    'independent_opened':False,'seconds':round(monotonic()-started,2)})
    print('margin physical receipt',sha(OUT),positive,retained,flush=True)


if __name__=='__main__':
    run(freeze())
