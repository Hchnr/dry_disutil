"""Evaluate the qualified attention arithmetic checkpoint on fixed-hash unseen GSM8K cases."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from math import comb
from pathlib import Path
import re
from time import monotonic

import torch

from scripts import audit_olmo31_layer_arithmetic_attention_cold as qualification
from scripts.ifeval_run import sha, verify, write_json


MARGIN,BASE,PILOT=qualification.MARGIN,qualification.BASE,qualification.PILOT
REPORT,WORK=MARGIN.REPORT/'official_gsm8k_blind36',MARGIN.WORK/'official_gsm8k_blind36'
LOCK,OUT=REPORT/'protocol.json',REPORT/'paired.json'
OFFICIAL=Path('data/diagnostics/gsm8k.jsonl')
PROJECT=Path('reports/delta_geometry')
EXP=qualification.export
MODEL='arithmetic_attention'
ROLES={MODEL:1,'fixed_masked':2,'math31':5,'code31':6}
SALT='drydistill/olmo31/layer30-arithmetic-attention-official-test/v1'
CASE_ID=re.compile(r'\bgsm8k-(\d+)\b')
METADATA=('plan','protocol','lock','selection','manifest','cohort','split')
COUNT=36


def inventory(source):
    archived_ids,archived_shapes,files=set(),set(),[]
    def template(s):
        return BASE.author.template(tuple(BASE.norm(s).split()))
    known={template(q['question']) for q in source}
    for directory in (PROJECT,Path('configs')):
        for path in sorted(directory.rglob('*.json')):
            if REPORT in path.parents or not any(word in path.stem for word in METADATA):
                continue
            text=path.read_text()
            ids=set(int(x) for x in CASE_ID.findall(text))
            shapes=set()
            # Only pre-existing registered input metadata. No raw or scored output is consulted.
            if 'question' in text or 'prompt' in text:
                for q in BASE.author.questions(PILOT.READ(path)):
                    normalized=template(q)
                    if normalized in known:
                        shapes.add(normalized)
            if ids or shapes:
                archived_ids.update(ids)
                archived_shapes.update(shapes)
                files.append(path)
    return archived_ids,archived_shapes,files


def freeze():
    if LOCK.exists():
        plan=PILOT.READ(LOCK)
        for p,digest in plan['pins'].items():
            verify(Path(p),digest)
        return plan
    cold=PILOT.READ(qualification.OUT)
    verify(EXP.REPORT,cold['manifest_sha256'])
    if not cold['passed']:
        raise ValueError('Independent scoring requires exact materialized training cold qualification')
    spec=PILOT.READ(EXP.REPORT)
    origin=BASE.freeze()
    models={MODEL:spec}|origin['models']
    tokenizer={role:BASE.Tokenizer.from_file(str(Path(model['path'])/'tokenizer.json')) for role,model in models.items()}
    import json
    test=[json.loads(line) for line in OFFICIAL.read_text().splitlines()]
    train=[json.loads(line) for line in BASE.SOURCE.read_text().splitlines()]
    if len(test)!=1319 or len(train)!=7473 or {q['id'] for q in test}!={f'gsm8k-{i}' for i in range(1319)}:
        raise ValueError('Unexpected official author corpus inventory')
    seen,prior_templates,historical=inventory(test)
    shape=lambda s:BASE.author.template(tuple(BASE.norm(s).split()))
    all_train_shapes={shape(q['question']) for q in train}
    eligible,excluded=[],Counter()
    for row in test:
        idx=int(row['id'].split('-')[-1]); subject=row['question']
        template=shape(subject)
        if template in all_train_shapes:
            excluded['same_number_normalized_author_train_template']+=1
        else:
            answer=row['answer'].rsplit('####',1)[-1].strip().replace(',','')
            try:
                value=str(Fraction(answer))
            except ValueError:
                excluded['unsupported_literal_answer']+=1
                continue
            prompt=BASE.PREFIX+subject.strip()+'\n\nSolution:\n'
            ids=tokenizer[MODEL].encode(prompt,add_special_tokens=False).ids
            if len(ids)>220 or any(t.encode(prompt,add_special_tokens=False).ids!=ids for t in tokenizer.values()):
                excluded['incompatible_or_oversized_prompt']+=1
                continue
            registered=idx in seen or template in prior_templates
            eligible.append({'id':row['id'],'official_test_index':idx,'question':subject,'gold':value,'input_ids':ids,
                             'prior_registered_test':registered})
    ordered=sorted(eligible,key=lambda q:sha256(f'{SALT}/{q["id"]}'.encode()).digest())
    cases,unique=[],set()
    for q in ordered:
        template=shape(q['question'])
        if template not in unique:
            cases.append(q);unique.add(template)
            if len(cases)==COUNT:
                break
    if len(cases)!=COUNT or COUNT%origin['batch']:
        raise ValueError('Not enough source-disjoint complete-B6 test cases')
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    refs=(Path(__file__),OFFICIAL,BASE.SOURCE,BASE.LOCK,EXP.REPORT,qualification.OUT,*historical)
    plan={'pins':{str(p):sha(p) for p in refs},'cases':cases,'models':models,'gpu':ROLES,
          'cap':origin['cap'],'batch':origin['batch'],'stops':origin['stops'],'salt':SALT,
          'raw_source_count':len(test),'author_train_count':len(train),'eligible':len(eligible),
          'prior_registered_test_ids':len(seen),'historical_exact_test_templates':len(prior_templates),
          'historical_metadata_count':len(historical),'excluded':excluded,
          'selected_prior_registered_test':sum(q['prior_registered_test'] for q in cases),
          'scope':'Official GSM8K author test disjoint from all author-train number-normalized templates. '
                  'The official test is broadly registered historically, so previous evaluation identities are '
                  'recorded, not excluded. Select 36 unique templates by fixed salted ID hash without '
                  'reading historical scores or using them for this checkpoint or test choice. '
                  'Use the same original native BOS-free input IDs, B6 order, 1024 generation cap, '
                  'BF16 greedy per-layer SDPA and exact extracted rational with physical EOS for all roles. '
                  'The candidate was fixed on distinct author-train data before this evaluation lock. '
                  'No project-wide prior unseen claim is implied by the registration inventory.'}
    write_json(LOCK,plan)
    print('official unseen math fixed',sha(LOCK),plan['eligible'],plan['excluded'],flush=True)
    return plan


@torch.inference_mode()
def run(plan,role):
    out,raw=REPORT/f'{role}.json',WORK/f'{role}_raw.json'
    if out.exists():
        receipt=PILOT.READ(out)
        verify(LOCK,receipt['protocol_sha256'])
        verify(raw,receipt['raw_sha256'])
        return receipt
    partial=WORK/f'{role}_partial.json'
    prior=PILOT.READ(partial) if partial.exists() else {'rows':[]}
    rows=prior['rows']
    if rows:
        verify(LOCK,prior['protocol_sha256'])
        if [r['id'] for r in rows]!=[q['id'] for q in plan['cases'][:len(rows)]] or len(rows)%plan['batch']:
            raise ValueError('Partial native batch identity/shape changed')
    started=monotonic()
    gpu=plan['gpu'][role]
    with BASE.models.leases.gpu_lease(gpu) as device:
        net,tok=BASE.models.open_role(plan,role,device)
        if net.dtype!=torch.bfloat16 or sum(p.numel() for p in net.parameters())!=BASE.models.PARAMS:
            raise ValueError('Physical native checkpoint drift')
        with MARGIN.guarded.olmo_layer_rope(net):
            for offset in range(len(rows),len(plan['cases']),plan['batch']):
                batch=plan['cases'][offset:offset+plan['batch']]
                row=BASE.prior.TRIAL.run_batch(net,tok,batch,plan)
                rows.extend(row)
                write_json(partial,{'role':role,'protocol_sha256':sha(LOCK),'rows':rows})
                print(role,len(rows),round(monotonic()-started,1),flush=True)
    write_json(raw,{'role':role,'protocol_sha256':sha(LOCK),'gpu':gpu,'rows':rows})
    summary={'role':role,'gpu':gpu,'protocol_sha256':sha(LOCK),'raw_sha256':sha(raw),
             'checkpoint_weights_sha256':plan['models'][role].get('weights_sha256',plan['models'][role].get('shards')),
             'rows':[{'id':r['id'],**BASE.prior.brief(r)} for r in rows]}
    write_json(out,summary)
    print('sealed raw role',role,sha(out),flush=True)
    return summary


def seal(plan):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)['protocol_sha256'])
        return PILOT.READ(OUT)
    summaries={role:PILOT.READ(REPORT/f'{role}.json') for role in ROLES}
    allrows={}
    for role,summary in summaries.items():
        verify(LOCK,summary['protocol_sha256'])
        verify(WORK/f'{role}_raw.json',summary['raw_sha256'])
        rows=summary['rows']
        if [r['id'] for r in rows]!=[q['id'] for q in plan['cases']]:
            raise ValueError('Unpaired official GSM8K comparison')
        allrows[role]=rows
    head=allrows[MODEL]
    comparison={}
    for role,base in allrows.items():
        if role==MODEL:
            continue
        gains=[a['id'] for a,b in zip(head,base,strict=True) if a['strict'] and not b['strict']]
        losses=[a['id'] for a,b in zip(head,base,strict=True) if b['strict'] and not a['strict']]
        n=len(gains)+len(losses)
        exact=min(1.,2.*sum(comb(n,k) for k in range(min(len(gains),len(losses))+1))/2**n)
        comparison[role]={'candidate_only':gains,'comparison_only':losses,'net_strict':len(gains)-len(losses),
                          'paired_exact_two_sided_sign_p':exact,
                          'candidate_minus_comparison_tokens':sum(a['tokens']-b['tokens'] for a,b in zip(head,base,strict=True))}
    outcome={'protocol_sha256':sha(LOCK),'role_receipts':{role:sha(REPORT/f'{role}.json') for role in ROLES},
             'roles':{role:{'strict':sum(r['strict'] for r in rows),'correct':sum(r['correct'] for r in rows),
                            'native_eos':sum(r['terminal'] in plan['stops'] for r in rows),
                            'tokens':sum(r['tokens'] for r in rows),'status':Counter(r['status'] for r in rows)}
                      for role,rows in allrows.items()},
             'paired_candidate_vs':comparison,'cases':len(head),'independent_opened':True}
    write_json(OUT,outcome)
    print('official unseen math paired',sha(OUT),outcome,flush=True)
    return outcome


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('freeze','run','seal'))
    a.add_argument('--role',choices=ROLES)
    args=a.parse_args()
    plan=freeze()
    if args.stage=='run':
        run(plan,args.role)
    elif args.stage=='seal':
        seal(plan)
