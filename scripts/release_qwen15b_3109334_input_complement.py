"""Release and independently verify the qualified 3.109334%-smaller Qwen checkpoint."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.qwen_input_complement import (
    MANIFEST, BatchedInputComplement, checkpoint_manifest, load_qwen_input_complement,
)
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_vocab_subspace_runtime import without_eos

from scripts.ifeval_run import sha, verify, write_json

BASE = Path("reports/query_compact/qwen15b_rank128_ffn_matched_merges")
REPORT = BASE / "deployment"
LEGACY = BASE.with_name("qwen15b_rank128_ffn_input_complement") / "deployment"
RELEASE = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_ffn_matched_merges/release")
ASSETS = ("generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json")
FIRST = ("model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.q_proj.weight",
         "model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.v_proj.weight")
ROWS, PARAMS, STEPS = 151936, 1495715072, 32
WORKSPACE = ":4096:8"


def read(path):
    return json.loads(Path(path).read_text())


def seal(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f"Immutable release evidence changed: {path}")
    if not path.exists():
        write_json(path, data)


def digest_tensor(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def physical_checks(build, prior_info):
    new = Path(build["path"])
    old_release = Path(read(LEGACY / "release_receipt.json")["release_checkpoint"])
    old_info = checkpoint_manifest(old_release)
    if old_info != prior_info:
        raise ValueError("The independent previous package and archived sidecar differ")
    for key, digest in build["files"].items():
        verify(new / key, digest)
    for key in ("tokenizer.json", "vocabulary.safetensors"):
        if build["files"][key] != prior_info["tensor_and_mapping_sha256"][key]:
            raise ValueError(f"Previously qualified factor decoder cannot be reused: {key}")
    previous, proposed = [read(root / "mapping.json") for root in (old_release, new)]
    fields = ("encoded_size", "logical_size", "physical_size", "tail_to_prototype", "subspace_rank",
              "subspace_rows", "subspace_original_physical_ids", "packed_tail_residual_format",
              "eight_term_cpu_dictionary_sha256")
    if any(previous[k] != proposed[k] for k in fields):
        raise ValueError("The original token-to-logical-layout or residual decoder metadata changed")
    if proposed["logical_size"] != ROWS or proposed["subspace_rank"] != 128 or proposed["parameters"] != PARAMS:
        raise ValueError("The physical source is not the qualified Qwen rank128 3.109334% student")
    first = {}
    with (safe_open(old_release / "model.safetensors", framework="pt") as prior,
          safe_open(new / "model.safetensors", framework="pt") as current):
        for name in FIRST:
            a, b = prior.get_tensor(name), current.get_tensor(name)
            if a.dtype != torch.bfloat16 or not a.view(torch.int16).equal(b.view(torch.int16)):
                raise ValueError(f"First-layer projection metric input differs: {name}")
            first[name] = {"shape": list(a.shape), "matched_bitwise": True, "bytes_sha256": digest_tensor(a)}
    for name in ASSETS:
        if sha(new / name) != sha(old_release / name):
            raise ValueError(f"Ancillary tokenizer/control asset changed: {name}")
    return {"first_layer_metric_inputs": first, "same_vocab_tensors": True, "same_tokenizer_bytes": True,
            "unchanged_logical_mapping_fields": list(fields), "logical_vocab_rows": proposed["logical_size"],
            "physical_dense_rows": proposed["physical_size"], "rank128_rows": proposed["subspace_rows"],
            "prior_manifest_sha256": sha(LEGACY / MANIFEST)}


def make_release():
    REPORT.mkdir(parents=True, exist_ok=True)
    build, qual = (read(BASE / f) for f in ("construction.json", "qualification_receipt.json"))
    for name, digest in qual["source_sha256"].items():
        verify(BASE / name, digest)
    if (qual["qualification"] != "pass" or qual["parameters"] != PARAMS or build["parameters"] != PARAMS
            or build["added_persisted_tensor_bytes"] != 0 or not qual["unchanged_persisted_vocabulary"]
            or build["native_BF16_logical_logits"] != ROWS):
        raise ValueError("The exact source checkpoint must pass the frozen BF16 quality gate")
    legacy = read(LEGACY / MANIFEST)
    check = physical_checks(build, legacy)
    if build["bank_sha256"] != legacy["bank_sha256"] or build["cpu_dictionary_sha256"] != legacy["dictionary_sha256"]:
        raise ValueError("The derived vocabulary geometry receipt does not match")
    manifest = legacy | {"parameters": PARAMS, "tensor_and_mapping_sha256": build["files"]}
    source = Path(build["path"])
    files = set(ASSETS) | set(build["files"])
    if not RELEASE.exists():
        RELEASE.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".release-", dir=RELEASE.parent) as directory:
            temp = Path(directory) / "package"
            temp.mkdir()
            for name in sorted(files):
                shutil.copy2(source / name, temp / name)
            seal(temp / MANIFEST, manifest)
            checkpoint_manifest(temp)
            temp.rename(RELEASE)
    if checkpoint_manifest(RELEASE) != manifest:
        raise ValueError("The deployed sidecar does not refer to the verified fresh checkpoints")
    stats = {}
    for name in sorted(files):
        target = RELEASE / name
        digest = sha(source / name)
        verify(target, digest)
        if target.is_symlink() or os.path.samefile(source / name,target):
            raise ValueError("Release files must be standalone independent copies")
        stats[name] = {"sha256":digest,"bytes":target.stat().st_size}
    if set(p.name for p in RELEASE.iterdir()) != files | {MANIFEST}:
        raise ValueError("Unexpected release assets or staged dependencies")
    seal(REPORT / MANIFEST,manifest)
    seal(REPORT / "old_manifest_applicability.json",check)
    rec={"release_checkpoint":str(RELEASE),"parameters":PARAMS,"logical_vocab_rows":ROWS,
         "physical_saved_pct":qual["physically_saved_pct"],"qualification_sha256":sha(BASE/"qualification_receipt.json"),
         "construction_sha256":sha(BASE/"construction.json"),"sidecar_bytes":(RELEASE/MANIFEST).stat().st_size,
         "manifest_sha256":sha(RELEASE/MANIFEST),"component_files":stats,
         "persistent_tensor_bytes":sum(stats[n]["bytes"]for n in ("model.safetensors","vocabulary.safetensors")),
         "independent_copy_no_symlinks_or_shared_inode":True,"added_persisted_parameters":0,
         "added_persisted_tensor_bytes":0,"source_vocabulary_suffix_dependency":False}
    seal(REPORT/"release_receipt.json",rec)
    print("verified independent package",RELEASE,rec["manifest_sha256"],flush=True)
    return rec


def freeze(device):
    old=read(LEGACY/"protocol.json")
    requests=old["requests"]
    want={"b2_en_ru_320","b2_c4_ru_320_mixed"}
    if {x["name"]for x in requests}!=want:
        raise ValueError("The two real request cases are not the previous paired native transactions")
    sources=(Path(__file__),LEGACY/"protocol.json",LEGACY/"release_receipt.json",LEGACY/MANIFEST,BASE/"qualification_receipt.json",
            BASE/"construction.json",REPORT/"old_manifest_applicability.json",REPORT/"release_receipt.json",REPORT/MANIFEST,
            Path("src/drydistill/qwen_input_complement.py"),Path("src/drydistill/width_search.py"),
            Path("src/drydistill/qwen_parent_prefill_input.py"),Path("src/drydistill/qwen_parent_residual_input_kernel.py"),
            Path("src/drydistill/qwen_parent_residual_input_batch2_kernel.py"),Path("src/drydistill/qwen_parent_residual_kernel.py"),
            Path("scripts/score_qwen15b_ffn_matched_merges.py"),Path("scripts/score_qwen15b_rank128_ffn_capacity.py"))
    plan={"device":str(device),"workspace":WORKSPACE,"source_sha256":{str(p):sha(p)for p in sources},
          "requests":requests,"bf16_logit_rows":ROWS,"steps":STEPS,"parameters":PARAMS,
          "scope":"Full context logits and valid KV; forced and native no-EOS free 32-step full vocabulary; ordinary unmasked "
                  "native generate probe with real EOS. Compare copied runtime reconstruction to the exact previously qualified "
                  "student. Probe optional decoder and hinted input for exactness only. No old measurements inherited."}
    seal(REPORT/"protocol.json",plan)
    return plan


def setup(device):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=WORKSPACE:
        raise ValueError("Use the same deterministic cuBLAS workspace as the quality entrant")
    torch.set_num_threads(8)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")


def arrays(request,device):
    span=request["context"]
    n=torch.tensor(request["request_ids"],dtype=torch.long,device=device)
    if n.shape!=(2,span+STEPS-1) or n[:,:span].cpu().tolist()!=request["ids"]:
        raise ValueError("The persisted real tokens changed from the original B2×320 request")
    return n[:,:span].contiguous(),n[:,span:].T.contiguous().unsqueeze(-1)


def valid_kv(a,b,length):
    if a.get_seq_length()!=length or b.get_seq_length()!=length:
        raise ValueError("The real native cache occupied a different number of positions")
    values,layers=0,[]
    for l,(r,t)in enumerate(zip(a.layers,b.layers,strict=True)):
        same=True
        for u,v in ((r.keys,t.keys),(r.values,t.values)):
            if u.shape[-2]<length or v.shape[-2]<length or u.dtype!=torch.bfloat16 or v.dtype!=torch.bfloat16:
                raise ValueError("A valid key/value cache was truncated or exported in a different dtype")
            u,v=u[..., :length,:],v[..., :length,:]
            same &= u.view(torch.int16).equal(v.view(torch.int16))
            values+=u.numel()
        if same:
            layers.append(l+1)
    return {"valid_positions_each_row":length,"valid_BF16_cache_values":values,
            "bitwise_layers":layers,"layer_count":len(a.layers)}


def logits_proof(a,b):
    if a.dtype!=torch.bfloat16 or b.dtype!=torch.bfloat16 or a.shape!=b.shape or a.shape[-1]!=ROWS:
        raise ValueError("The comparison must include every logical BF16 output column")
    flat1,flat2=a.reshape(-1,ROWS),b.reshape(-1,ROWS)
    exact=(flat1.view(torch.int16)==flat2.view(torch.int16)).all(-1)
    return {"shape":list(a.shape),"logical_BF16_values":a.numel(),"target_positions":len(exact),
            "bitwise_target_positions":int(exact.sum()),"max_abs_diff":0.0 if bool(exact.all()) else
            float((flat1[~exact].float()-flat2[~exact].float()).abs().max())}


def prefill(model,ids):
    return model(input_ids=ids,use_cache=True)


def trajectory(model,ids,forced,embedding=None):
    cache=None
    states,new_ids=[],[]
    for j in range(STEPS):
        item=ids if j==0 else (new_ids[-1] if forced is None else forced[j-1])
        inp={"inputs_embeds":embedding}if j==0 and embedding is not None else {"input_ids":item}
        out=model(**inp,use_cache=True,past_key_values=cache,logits_to_keep=1)
        states.append(out.logits)
        new_ids.append(without_eos(out.logits,model.config.eos_token_id))
        cache=out.past_key_values
        if out.logits.shape!=(2,1,ROWS) or cache.get_seq_length()!=ids.shape[1]+j:
            raise ValueError("The native recorded suffix cannot lose an output position or logical vocabulary row")
    return torch.stack(states),torch.stack(new_ids),cache


def compare(a,b,length):
    d={"logits":logits_proof(a[0],b[0]),"cache":valid_kv(a[2],b[2],length),
       "ids_exact":torch.equal(a[1],b[1]),"reference_preds":a[1].squeeze(-1).T.tolist(),
       "release_preds":b[1].squeeze(-1).T.tolist()}
    d["passed"]=(d["logits"]["bitwise_target_positions"]==d["logits"]["target_positions"]
                 and len(d["cache"]["bitwise_layers"])==d["cache"]["layer_count"]==28 and d["ids_exact"])
    return d


def generated(model,ids):
    return model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=8,do_sample=False,
                          return_dict_in_generate=True,output_logits=True,pad_token_id=model.config.eos_token_id)


@torch.inference_mode()
def standalone(path,device,output):
    setup(device)
    model=load_qwen_input_complement(path,str(device))
    token=Tokenizer.from_file(str(path/"tokenizer.json"))
    ids=token.encode("Unicode tokens stay aligned. 你好，世界。",add_special_tokens=False).ids
    x=torch.tensor([ids],device=device)
    out=model(x,use_cache=True,logits_to_keep=1)
    e,h=model.get_input_embeddings(),model.get_output_embeddings()
    result={"cwd":str(Path.cwd()),"artifact":str(path),"detached_from_source_directory":Path.cwd()!=path,
            "offline":os.environ.get("HF_HUB_OFFLINE")=="1","parameters":sum(w.numel()for w in model.parameters()),
            "physical_vocab_tied":all(getattr(e,k)is getattr(h,k)for k in ("weight","basis","coefficients")),
            "logit_shape":list(out.logits.shape),"dtype":str(out.logits.dtype),"valid_cache":out.past_key_values.get_seq_length(),
            "actual_input_ids":ids,"native_prediction":int(out.logits.argmax(-1).item())}
    assert result["parameters"]==PARAMS and result["physical_vocab_tied"] and result["logit_shape"]==[1,1,ROWS]
    seal(output,result)
    print("standalone outside source loaded",result["parameters"],flush=True)


@torch.inference_mode()
def run(gpu):
    release=make_release()
    device=torch.device(f"cuda:{gpu}")
    plan=freeze(device)
    for path,digest in plan["source_sha256"].items():
        verify(Path(path),digest)
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+")as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        setup(device)
        code=Path(__file__).resolve()
        root=Path.cwd()
        env=os.environ|{"PYTHONPATH":str(root)+":"+str(root/"src"),"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
        with tempfile.TemporaryDirectory(prefix="qwen-detached-")as cwd:
            subprocess.run([sys.executable,str(code),"standalone","--gpu",str(gpu),"--path",str(RELEASE),
                            "--out",str((REPORT/"standalone_reload.json").resolve())],cwd=cwd,env=env,check=True)
        from scripts import score_qwen15b_ffn_matched_merges as qualified
        # The archived quality runner intentionally uses its existing on-disk exact runtime.
        formal=qualified.native(str(device))
        package=load_qwen_input_complement(RELEASE,str(device))
        src,head=package.get_input_embeddings(),package.get_output_embeddings()
        refsrc,refhead=formal.get_input_embeddings(),formal.get_output_embeddings()
        attrs=("weight","basis","coefficients","logical_rows","indices","directions","correction")
        state={k:getattr(head,k).view(torch.uint8).equal(getattr(refhead,k).view(torch.uint8))for k in attrs}
        state["input_projection"]=src.right_projection.view(torch.uint8).equal(refsrc.right_projection.view(torch.uint8))
        widths=[z.mlp.intermediate_size for z in package.model.layers]
        state["variable_ffn_widths"]=widths==[z.mlp.intermediate_size for z in formal.model.layers]
        state["physical_tie"]=all(getattr(src,k)is getattr(head,k)for k in ("weight","basis","coefficients"))
        if not all(state.values()) or any(p.dtype!=torch.bfloat16 for p in package.parameters()):
            raise ValueError(f"Independently decoded package runtime differs from qualified state: {state}")
        q=torch.tensor(src.logical_rows.cpu().tolist())
        boundary=len(src.weight)
        optional_input=BatchedInputComplement(src).eval()
        optional_head=FusedParentResidualOutput(head,True).eval()
        results={}
        strict=True
        for case in plan["requests"]:
            prefix,forced=arrays(case,device)
            first_rows=q[prefix.cpu()]>=boundary
            later_rows=q[forced.squeeze(-1).T.cpu()]>=boundary
            low_prefix,low_suffix=first_rows.sum(1).tolist(),later_rows.sum(1).tolist()
            if low_prefix!=case["low_rank_prefix_counts"] or (
                    case["archived_forced_low_rank_counts"]is not None and low_suffix!=case["archived_forced_low_rank_counts"]):
                raise ValueError("The new package did not preserve actual exact/approximate input triggers")
            prefix_ref,prefix_actual=prefill(formal,prefix),prefill(package,prefix)
            entry={"real_request_documents":case["documents"],"approximate_prefix_counts":low_prefix,
                   "approximate_archived_suffix_counts":low_suffix,"prefill_full_vocab":logits_proof(prefix_ref.logits,prefix_actual.logits),
                   "prefill_valid_kv":valid_kv(prefix_ref.past_key_values,prefix_actual.past_key_values,prefix.shape[1]),
                   "real_full_greedy":{},"modes":{}}
            full=entry["prefill_full_vocab"]
            strict&=full["bitwise_target_positions"]==full["target_positions"] and len(entry["prefill_valid_kv"]["bitwise_layers"])==28
            del prefix_ref,prefix_actual
            direct=src.prefill(prefix,case["ids"],src.logical_rows.cpu().tolist())
            hinted_bitwise=torch.equal(direct.view(torch.int16),src(prefix).view(torch.int16))
            entry["hinted_prefill_embedding_bitwise"]=hinted_bitwise
            for mode,suffix in (("forced",forced),("free",None)):
                package.set_input_embeddings(src)
                package.set_output_embeddings(head)
                gold=trajectory(formal,prefix,suffix)
                actual=trajectory(package,prefix,suffix)
                c=compare(gold,actual,prefix.shape[1]+STEPS-1)
                if suffix is None:
                    c["actual_greedy_input_approximate_counts"]=(q[actual[1][:-1].squeeze(-1).T.cpu()]>=boundary).sum(1).tolist()
                strict &= c["passed"]
                optional={}
                package.set_output_embeddings(optional_head)
                for label,selected in (("fixed_b2_input",optional_input),("unmodified_cached_input",src)):
                    package.set_input_embeddings(selected)
                    try:
                        trial=trajectory(package,prefix,suffix,direct)
                        optional[label]=compare(actual,trial,prefix.shape[1]+STEPS-1)
                        del trial
                    except (RuntimeError,ValueError)as exc:
                        optional[label]={"passed":False,"error":str(exc)}
                entry["modes"][mode]={"native_package_vs_qualified":c,"optional":optional}
                print(case["name"],mode,c["passed"],{k:v["passed"]for k,v in optional.items()},flush=True)
                del gold,actual
            package.set_input_embeddings(src)
            package.set_output_embeddings(head)
            g1,g2=generated(formal,prefix),generated(package,prefix)
            entry["real_full_greedy"]={"generated_tokens":g2.sequences[:,prefix.shape[1]:].tolist(),
                "ordinary_native_eos":formal.config.eos_token_id,"ids_bitwise":g1.sequences.equal(g2.sequences),
                "whole_vocab_logit_steps_bitwise":len(g1.logits)==len(g2.logits)and all(
                    x.view(torch.int32 if x.dtype==torch.float32 else torch.int16).equal(
                       y.view(torch.int32 if y.dtype==torch.float32 else torch.int16))for x,y in zip(g1.logits,g2.logits))}
            strict &= entry["real_full_greedy"]["ids_bitwise"] and entry["real_full_greedy"]["whole_vocab_logit_steps_bitwise"]
            results[case["name"]]=entry
        quality={"protocol_sha256":sha(REPORT/"protocol.json"),"manifest_sha256":release["manifest_sha256"],
                 "independent_loader_probe_sha256":sha(REPORT/"standalone_reload.json"),"runtime_state_bitwise":state,
                 "derived_input_projection_sha256":digest_tensor(src.right_projection),"registered_widths":widths,
                 "requests":results,"strict_native_passed":bool(strict),"timed_runs":0}
        seal(REPORT/"exactness.json",quality)
        print("3.109334% portable native validation",strict,sha(REPORT/"exactness.json"),flush=True)
        if not strict:
            raise ValueError("The self-contained release failed equality to the exact qualified formal runtime")


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage",choices=("export","run","standalone"))
    arg.add_argument("--gpu",default=5,type=int)
    arg.add_argument("--path",type=Path)
    arg.add_argument("--out",type=Path)
    opts=arg.parse_args()
    if opts.stage=="export":
        make_release()
    elif opts.stage=="run":
        run(opts.gpu)
    else:
        standalone(opts.path,torch.device(f"cuda:{opts.gpu}"),opts.out)
