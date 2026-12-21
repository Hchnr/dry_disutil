"""Materialize a verified train-guard arithmetic attention matrix into the fixed checkpoint."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import audit_olmo31_layer_arithmetic_attention_margin as margin
from scripts.ifeval_run import sha, verify, write_json


REPORT=margin.REPORT/'materialized_model.json'
CHECKPOINT=margin.WORK/'layer30_attention_math_candidate'
ASSET=margin.WORK/'physical_weight.safetensors'
FILES=('config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','merges.txt','vocab.json')


def export():
    lock=margin.freeze()
    result=margin.PILOT.READ(margin.OUT)
    verify(margin.LOCK,result['protocol_sha256'])
    if not result['witnesses'] or not result['train_code_keeps_known_strict'] or not result['weight_asset_sha256']:
        raise ValueError('The physical arithmetic source and math/code training-retention gate did not pass')
    verify(ASSET,result['weight_asset_sha256'])
    if REPORT.exists():
        prior=margin.PILOT.READ(REPORT)
        verify(margin.OUT,prior['fit_receipt_sha256'])
        verify(CHECKPOINT/'model.safetensors',prior['weights_sha256'])
        return prior
    parent=margin.BASE.freeze()['models']['fixed_masked']
    origin=Path(parent['path'])
    for name,key in (('model.safetensors','weights_sha256'),('config.json','config_sha256'),
                     ('tokenizer.json','tokenizer_sha256')):
        verify(origin/name,parent[key])
    tensor=f'model.layers.{lock["layer"]}.self_attn.o_proj.weight'
    with safe_open(ASSET,framework='pt',device='cpu') as matrix:
        if matrix.keys()!=[tensor]:
            raise ValueError('Unexpected extra physical tensor')
        weight=matrix.get_tensor(tensor)
    if not CHECKPOINT.exists():
        with TemporaryDirectory(dir=margin.WORK,prefix='arithmetic-staging-') as working:
            stage=Path(working)/'model'
            stage.mkdir()
            for name in FILES:
                if (origin/name).exists():
                    shutil.copy2(origin/name,stage/name)
            source=origin/'model.safetensors'
            with safe_open(source,framework='pt',device='cpu') as baseline:
                archive={k:baseline.get_tensor(k) for k in baseline.keys()}
                if weight.shape!=archive[tensor].shape or weight.dtype!=torch.bfloat16 or weight.dtype!=archive[tensor].dtype:
                    raise ValueError('Edited attention tensor changed shape or dtype')
                archive[tensor]=weight
                save_file(archive,stage/'model.safetensors',metadata=baseline.metadata())
            stage.rename(CHECKPOINT)
    tensor_count=0
    coordinate_count=0
    with safe_open(CHECKPOINT/'model.safetensors',framework='pt',device='cpu') as rebuilt, \
         safe_open(origin/'model.safetensors',framework='pt',device='cpu') as base:
        if rebuilt.keys()!=base.keys() or rebuilt.metadata()!=base.metadata():
            raise ValueError('Checkpoint tensor inventory or metadata changed')
        for key in base.keys():
            a,b=base.get_tensor(key),rebuilt.get_tensor(key)
            expected=weight if key==tensor else a
            if b.dtype!=expected.dtype or b.shape!=expected.shape or not torch.equal(b.view(torch.uint8),expected.view(torch.uint8)):
                raise ValueError(f'Tensor value mismatch {key}')
            if key==tensor:
                coordinate_count=int((b!=a).sum())
            tensor_count+=b.numel()
    if tensor_count!=margin.BASE.models.PARAMS or coordinate_count!=result['physical']['teacher_correct']['changed']:
        raise ValueError('Parameter total or changed coordinate count differs from executed BF16 weights')
    for name,key in (('config.json','config_sha256'),('tokenizer.json','tokenizer_sha256')):
        verify(CHECKPOINT/name,parent[key])
    manifest={'path':str(CHECKPOINT),'parameters':tensor_count,'dtype':'bfloat16','changed_tensor':tensor,
              'changed_coordinates':coordinate_count,'weight_patch_sha256':sha(ASSET),
              'fit_receipt_sha256':sha(margin.OUT),'weights_sha256':sha(CHECKPOINT/'model.safetensors'),
              'parent_weights_sha256':parent['weights_sha256'],'config_sha256':parent['config_sha256'],
              'tokenizer_sha256':parent['tokenizer_sha256'],'training_only':True,
              'independent_opened':False}
    write_json(REPORT,manifest)
    print('native checkpoint export',sha(REPORT),manifest,flush=True)
    return manifest


if __name__=='__main__':
    export()
