"""Measure protected attention feature leverage and local first-order logit response."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from scripts import audit_olmo31_layer_arithmetic_attention_margin as study
from scripts.ifeval_run import sha, verify, write_json


BASE,PILOT,transport=study.BASE,study.PILOT,study.transport
REPORT=study.REPORT
OUT=REPORT/'protected_feature_leverage.json'


def analysis():
    if OUT.exists():
        return
    fit=study.freeze()
    old=study.former.freeze()
    plan,dynamic=BASE.freeze(),transport.freeze()
    receipt=PILOT.READ(transport.OUT)
    items=[q for q in dynamic['cases'] if q['question']['id'] in fit['id_set']]
    feature=transport.WORK/'layer_targets.npz'
    verify(feature,receipt['layer_targets_sha256'])
    base_math=study.guarded.by_id(BASE.raw_rows('fixed_masked'))
    code_plan=PILOT.READ(study.guarded.code.LOCK)
    code_source=study.guarded.by_id(study.guarded.code.cases(code_plan,'fit'))
    code_history=study.guarded.by_id(PILOT.READ(study.guarded.CODE_ACTIVATIONS)['rows'])
    old_guard=[(q,base_math[q['id']]) for q in plan['cases'] if q['id'] in old['math_guard_ids']]
    old_guard.extend((code_source[i],code_history[i]) for i in old['code_guard_ids'])
    records=[]
    with BASE.models.leases.gpu_lease(2) as gpu,np.load(feature) as arrays:
        model,_=BASE.models.open_role(plan,'fixed_masked',gpu)
        layer=model.model.layers[fit['layer']].self_attn.o_proj
        with torch.no_grad():
            guards=study.guarded.capture_guard(model,layer,old_guard,old['guard_points'],fit['stops'])
        steppable=transport.source.reviewed.primary.OLD.steppable
        with steppable(model) as step:
            with torch.no_grad():
                onset=study.archive_onset(step,layer,items)
                contexts,logits,z=study.former.local_sources(model,step,fit['layer'],items,arrays,layer)
                rms=layer.weight.detach().float().norm()
                dual_a,rank_a=study.guarded.exact_basis(z,guards)
                dual_b,rank_b=study.guarded.exact_basis(z,torch.cat((guards,onset)))
                mixed=torch.stack((z.norm(dim=1),(1./dual_a.norm(dim=1)),(1./dual_b.norm(dim=1)))).T
                conditions={'ordinary_guard_features':len(guards),'full_guard_features':len(guards)+len(onset),
                            'ordinary_rank':rank_a,'full_rank':rank_b,
                            'initial_relative_weight_norm':float(rms)}
            for ctx,(raw_z,elig_a,elig_b) in zip(contexts,mixed,strict=True):
                original=logits[ctx['id']]['native']; target=int(logits[ctx['id']]['teacher_correct'].argmax())
                rival=int(original.argmax())
                directions=torch.zeros(layer.out_features,device=gpu,requires_grad=True)
                def displace(_module,_args,result):
                    return (result.float()+directions).to(result.dtype)
                handle=layer.register_forward_hook(displace)
                try:
                    score=step([ctx['prefix'][-1]],deepcopy(ctx['cache'])).logits[0,-1].float()
                    margin=score[target]-score[rival]
                    slope=torch.autograd.grad(margin,directions)[0].norm()
                finally:
                    handle.remove()
                records.append({'id':ctx['id'],'native_margin':float(margin.detach()),'o_output_grad_l2':float(slope),
                                'native_input_l2':float(raw_z),'ordinary_cardinal_feature_l2':float(elig_a),
                                'with_onset_cardinal_feature_l2':float(elig_b),
                                'first_order_relative_weight_to_flip_ordinary':float(-margin.detach()/(slope*elig_a*rms)),
                                'first_order_relative_weight_to_flip_with_onset':float(-margin.detach()/(slope*elig_b*rms))})
    write_json(OUT,{'pins':{str(p):sha(p) for p in (Path(__file__),study.LOCK,transport.OUT,study.former.LOCK)},
                    'scope':'Descriptive local sensitivity at the three already exposed author-training arithmetic states. '
                            'Cardinal feature is the reciprocal norm of the exact dual row fixing other source inputs '
                            'and all retained guard directions. First-order scale is a one-state local estimate, '
                            'not a global impossibility statement or an optimized new candidate.',
                    'constraints':conditions,'roles':records,'independent_opened':False})
    print('feature leverage',sha(OUT),records,flush=True)


if __name__=='__main__':
    analysis()
