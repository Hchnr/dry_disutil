"""Try static same-size BF16 writeback of verified arithmetic state movements."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_semantic_arithmetic_state as source
from scripts import audit_olmo31_sorting_context_guard as code
from scripts.ifeval_run import sha, verify, write_json


BASE, PILOT = source.BASE, source.PILOT
REPORT, WORK = BASE.REPORT/'semantic_arithmetic_writeback', BASE.WORK/'semantic_arithmetic_writeback'
INITIAL, LOCK, OUT = REPORT/'protocol.json', REPORT/'runtime_protocol.json', REPORT/'paired.json'
CODE_ACTIVATIONS = code.REPORT/'fit_activations.json'
CODE_POINTS = (0, 1, 2, 4, 8, 16, 31, -1)


def freeze():
    if LOCK.exists():
        lock = PILOT.READ(LOCK)
        for path, digest in lock['pins'].items():
            verify(Path(path), digest)
        return lock
    if INITIAL.exists():
        original = PILOT.READ(INITIAL)
        lock = original | {'pins':original['pins'] | {str(Path(__file__)):sha(Path(__file__)),str(INITIAL):sha(INITIAL)},
                           'runtime_correction':'Take the authentic greedy prompt-head action before entering the '
                                                'shared native branch routine. The original attempt stopped at '
                                                'an empty branch prefix before any generated output. Fit, witnesses, '
                                                'foils, controls, and success gates remain fixed.'}
        write_json(LOCK,lock)
        return lock
    study, donor, native_code = BASE.freeze(), source.freeze(), PILOT.READ(code.LOCK)
    code_fit = code.cases(native_code, 'fit')
    code_history = {p['id']: p for p in PILOT.READ(CODE_ACTIVATIONS)['rows']}
    language = []
    for category in ('order', 'other'):
        choices = [p for p in code_fit if p['category'] == category]
        choices.sort(key=lambda p: not code_history[p['id']]['strict'])
        language.extend(choices[:max(4, sum(code_history[p['id']]['strict'] for p in choices))])
    fixed = BASE.raw_rows('fixed_masked')
    math = [row['id'] for row in fixed if row['strict']]
    if not math or any(q['id'] not in code_history for q in language):
        raise ValueError('Missing fixed-fusion guard history')
    refs = (Path(__file__), BASE.LOCK, source.LOCK, code.LOCK, CODE_ACTIVATIONS, BASE.REPORT/'fixed_masked.json')
    lock = {'pins': {str(p): sha(p) for p in refs}, 'fit_code_ids': [q['id'] for q in language],
            'protected_math_ids': math, 'train_witness_ids': [q['question']['id'] for q in donor['cases']],
            'guard_points': CODE_POINTS, 'gpu': 2,
            'stops': study['stops'], 'cap': study['cap'], 'minimum_exact_witnesses': 2,
            'independent_opened': False,
            'scope': 'Fit last FFN down projection by exact constraints at the original receiver B1 '
                     'features of strictly positive true-state witnesses. Remove the subspace of '
                     'eight prespecified early and EOS input positions from existing strictly-solved '
                     'train math and balanced code references. Use the minimum Frobenius exact solution '
                     'for true and foil, rescale foil weight movement to the true weight L2, materialize '
                     'full BF16 weights, and execute without hooks/interventions. Require every admitted '
                     'witness to succeed only with truthful static weights, plus existing math and code '
                     'retention before proposing a checkpoint. No adaptive fitting or independent test.'}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, lock)
    print('physical protocol', sha(LOCK), flush=True)
    return lock


def capture_guard(model, down, histories, points, stops):
    collected = []
    activation = None
    def stash(_layer, args):
        nonlocal activation
        activation = args[0][0].float().detach()
    hook = down.register_forward_pre_hook(stash)
    try:
        with olmo_layer_rope(model):
            for q, history in histories:
                prompt = q['input_ids']
                tokens = history['tokens']
                if tokens and tokens[-1] in stops:
                    tokens = tokens[:-1]
                # Next-token features at the prompt end, early continuation, and terminal prediction.
                positions = [len(tokens) if n < 0 else n for n in points if n < len(tokens)]
                positions = sorted({j + len(prompt) - 1 for j in positions})
                ids = torch.tensor([prompt+tokens], device=model.device)
                activation = None
                model.model(input_ids=ids, use_cache=False)
                if activation is None:
                    raise ValueError('Missing final FFN feature for causal pass')
                collected.append(activation[positions])
    finally:
        hook.remove()
    return torch.cat(collected)


def exact_basis(features, guards):
    guards = guards / torch.linalg.vector_norm(guards, dim=1)[:, None].clamp_min(1e-12)
    # Small SVD avoids imposing constraints for duplicate or numerically dependent guard rows.
    u, singular, _ = torch.linalg.svd(guards @ guards.T)
    keep = singular > singular[0] * 5e-6
    basis = (u[:,keep].T @ guards) / singular[keep].sqrt()[:,None]
    projected = features - (features @ basis.T) @ basis
    return torch.linalg.solve(projected @ projected.T, projected), int(keep.sum())


def by_id(rows):
    return {r['id']: r for r in rows}


def stats(model, module, original, movement, matched, targets, guards):
    update = (original.float()+movement).to(original.dtype)
    displacement = update.float()-original.float()
    module.weight.copy_(update)
    return {'l2': float(displacement.norm()), 'l2_fraction': float(displacement.norm()/original.float().norm()),
            'changed': int((update!=original).sum()), 'target_intended_max_error': float(
                ((targets @ displacement.T)-matched).norm(dim=-1).max()),
            'guard_max_residual_l2': float((guards @ displacement.T).norm(dim=-1).max()),
            'parameters': sum(p.numel() for p in model.parameters())}


def free_pair(model, tok, lock, cases):
    results = []
    with source.reviewed.primary.OLD.steppable(model) as step:
        for item in cases:
            q = item['question']
            prefill = step(q['input_ids'])
            first = int(prefill.logits[0,-1].argmax())
            trace, _, _ = PILOT.PROOF.branch_rollout(step,tok,q,lock,prefill,[],[first])
            complete = PILOT.all_tokens(trace)
            n = len(item['prefix'])
            same_prefix = complete[:n]==item['prefix']
            difference = next((i for i,(a,b) in enumerate(zip(complete,item['prefix'])) if a!=b),None)
            row = {'id':q['id'], 'exact_prefix':same_prefix, 'next':complete[n] if len(complete)>n else None,
                   'prefix_first_difference':difference, 'trace':trace}
            results.append(row)
            print('physical native', q['id'], row['exact_prefix'], row['next'], PILOT.brief(trace), flush=True)
    return results


@torch.inference_mode()
def run(lock):
    if OUT.exists():
        verify(LOCK, PILOT.READ(OUT)['protocol_sha256'])
        return
    donor = PILOT.READ(source.OUT)
    verify(source.LOCK, donor['protocol_sha256'])
    witnesses = set(donor['state_specific_whole_solve'])
    if len(witnesses) < lock['minimum_exact_witnesses']:
        write_json(OUT, {'protocol_sha256':sha(LOCK),'semantic_receipt_sha256':sha(source.OUT),
                        'positive_source_witnesses':sorted(witnesses),'status':'source_gate_failed',
                        'actual_weight_writes':0,'independent_opened':False})
        return
    plan, donor_plan = BASE.freeze(), source.freeze()
    features = source.WORK/'train_residual_witnesses.npz'
    verify(features, donor['features_sha256'])
    selected = [q for q in donor_plan['cases'] if q['question']['id'] in witnesses]
    ids = [q['question']['id'].split('-')[-1] for q in selected]
    fixed = by_id(BASE.raw_rows('fixed_masked'))
    native_code = PILOT.READ(code.LOCK)
    code_fit = by_id(code.cases(native_code,'fit'))
    code_history = by_id(PILOT.READ(CODE_ACTIVATIONS)['rows'])
    math = [(q,fixed[q['id']]) for q in plan['cases'] if q['id'] in lock['protected_math_ids']]
    language = [(code_fit[i],code_history[i]) for i in lock['fit_code_ids']]
    started = monotonic()
    with BASE.models.leases.gpu_lease(lock['gpu']) as device:
        torch.set_float32_matmul_precision('highest')
        model,tok = BASE.models.open_role(plan,'fixed_masked',device)
        down = model.model.layers[-1].mlp.down_proj
        original = down.weight.detach().clone()
        with np.load(features) as arrays:
            tensors = {name:torch.as_tensor(np.stack([arrays[f'{name}_{i}'] for i in ids]),device=device)
                       for name in ('z','delta','foil')}
        guards = capture_guard(model,down,[*math,*language],lock['guard_points'],lock['stops'])
        basis, constraint_rank = exact_basis(tensors['z'],guards)
        true_delta = tensors['delta'].T @ basis
        foil_delta = tensors['foil'].T @ basis
        foil_scale = true_delta.norm()/foil_delta.norm()
        foil_delta *= foil_scale
        proof, results = {}, {}
        try:
            for label, movement, target in (('correct_state',true_delta,tensors['delta']),
                                             ('wrong_state',foil_delta,foil_scale*tensors['foil'])):
                proof[label] = stats(model,down,original,movement,target,tensors['z'],guards)
                write_json(WORK/f'{label}_weight_audit.json',proof[label])
                print(label,proof[label],round(monotonic()-started,1),flush=True)
                results[label] = free_pair(model,tok,lock,selected)
        finally:
            down.weight.copy_(original)
        scores = {label:by_id(rows) for label,rows in results.items()}
        retained = []
        native_wins = [item['question']['id'] for item in selected if all(
            scores[label][item['question']['id']]['exact_prefix'] for label in scores)
            and scores['correct_state'][item['question']['id']]['trace']['strict']
            and not scores['wrong_state'][item['question']['id']]['trace']['strict']]
        if len(native_wins)==len(selected):
            down.weight.copy_((original.float()+true_delta).to(original.dtype))
            code_ret,_,_ = code.generate(model,tok,[q for q,_ in language],native_code,lock['stops'])
            by_guard = by_id(code_ret)
            retained = [q['id'] for q,baseline in language if baseline['strict'] and by_guard[q['id']]['strict']]
            all_code = sum(baseline['strict'] for _,baseline in language)==len(retained)
            limit = {q['id'] for q,_ in math}
            all_math, math_native = True, []
            with olmo_layer_rope(model):
                for offset in range(0,len(plan['cases']),plan['batch']):
                    batch = plan['cases'][offset:offset+plan['batch']]
                    math_native.extend(BASE.prior.TRIAL.run_batch(model,tok,batch,plan))
            all_math = all(row['strict'] for row in math_native if row['id'] in limit)
            down.weight.copy_(original)
        else:
            code_ret, math_native, all_code, all_math = [], [], False, False
    raw = WORK/'raw.json'
    write_json(raw, {'witnesses':results,'math_guard':math_native,'code_guard':code_ret})
    public = {label:[{k:v for k,v in row.items() if k!='trace'} | PILOT.brief(row['trace']) for row in items]
              for label,items in results.items()}
    write_json(OUT, {'protocol_sha256':sha(LOCK),'semantic_receipt_sha256':sha(source.OUT),'raw_sha256':sha(raw),
                    'positive_source_witnesses':sorted(witnesses),'actual_weight_writes':2,
                    'guard_positions':len(guards),'numerical_guard_rank':constraint_rank,'physical':proof,
                    'strict_physical_witnesses':native_wins,'witnesses':public,'retained_code_strict':retained,
                    'guard_math_counts':Counter(BASE.prior.status(row) for row in math_native),
                    'all_code_retained':all_code,'all_math_retained':all_math,
                    'eligible_checkpoint':len(native_wins)==len(selected) and all_code and all_math,
                    'seconds':round(monotonic()-started,2),'independent_opened':False})
    print('physical strict',native_wins,sha(OUT),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','run'))
    args = parser.parse_args()
    plan = freeze()
    if args.stage=='run':
        run(plan)
