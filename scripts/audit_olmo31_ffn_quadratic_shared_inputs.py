"""Audit physical FFN repairs on identical native dense PG19/C4 inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from drydistill.eval_data import read_jsonl
from drydistill.eval_score import wiki_windows
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.single_export import keys
from scripts import export_olmo31_ffn_quadratic_budget as source
from scripts.ifeval_run import sha, verify, write_json


REPORT, WORK = source.REPORT/"shared_ffn_inputs", source.WORK/"shared_ffn_inputs"
LOCK, TOKENS = REPORT/"protocol.json", WORK/"windows.json"
TEXT = Path("reports/query_compact/layered_ffn_holdout_protocol.json")
TEXT_HASHES = TEXT.with_name("layered_ffn_holdout_freeze.sha256")
COHORTS = {"pg19":"pg19_2048","c4":"c4_2048"}
WIDTH, DOCS = 512,2
READ = source.READ


def frozen_windows(tok):
    history = READ(TEXT)
    hashes = {path:digest for digest,path in
              (line.split(maxsplit=1) for line in TEXT_HASHES.read_text().splitlines() if line.strip())}
    verify(TEXT,hashes[str(TEXT)])
    inputs, pins = {},{str(TEXT):hashes[str(TEXT)],str(TEXT_HASHES):sha(TEXT_HASHES)}
    for domain,name in COHORTS.items():
        cohort = history["cohorts"][name]
        path = Path(cohort["data"])/f"{cohort['task']}.jsonl"
        verify(path,hashes[str(path)])
        manifest = path.with_name("manifest.json")
        verify(manifest,hashes[str(manifest)])
        if READ(manifest)[cohort["task"]]["sha256"]!=hashes[str(path)]:
            raise ValueError("Held-out cohort differs from its old published hash")
        windows = []
        for row in read_jsonl(path):
            ids = tok.encode(row["text"],add_special_tokens=False).ids
            first = next(wiki_windows(row["id"],ids,cohort["context"]),None) if len(ids)>=2 else None
            if first is not None and len(first.ids)>=WIDTH:
                windows.append(first.ids[:WIDTH])
            if len(windows)==DOCS:
                break
        if len(windows)!=DOCS or len({tuple(w) for w in windows})!=DOCS:
            raise ValueError("Would need to alter the predeclared held-out document order")
        inputs[domain] = windows
        pins.update({str(path):hashes[str(path)],str(manifest):hashes[str(manifest)]})
    return inputs,pins


def freeze():
    plan, receipt = READ(source.LOCK),READ(source.RECEIPT)
    verify(source.LOCK,receipt["protocol_sha256"])
    layer = source.REPORT/"layer_evidence.json"
    verify(layer,receipt["layer_evidence_sha256"])
    roles = tuple(receipt["models"])
    if (set(roles)!=set(source.ROLES) or not receipt["non_ffn_bitwise_equal"] or
            not receipt["all_arms_same_ffn_indices"] or len(plan["widths"])!=32 or
            len({r["parameters"] for r in receipt["models"].values()})!=1):
        raise ValueError("The three published FFN artifacts are not exact budget/layout matches")
    token_path = Path(plan["source"]["path"])/"tokenizer.json"
    verify(token_path,plan["source"]["metadata"]["tokenizer.json"])
    if any(r["metadata"]["tokenizer.json"]!=plan["source"]["metadata"]["tokenizer.json"]
           for r in receipt["models"].values()):
        raise ValueError("Historical input tokenization cannot be shared")
    inputs,pins = frozen_windows(Tokenizer.from_file(str(token_path)))
    methods = (Path(__file__),source.LOCK,source.RECEIPT,layer,token_path,
               Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/eval_score.py"))
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if TOKENS.exists():
            if READ(TOKENS)!=inputs or TOKENS.stat().st_mode & 0o777 != 0o600:
                raise ValueError("Frozen local held-out token windows changed")
        else:
            with NamedTemporaryFile(mode="w",dir=WORK,delete=False,encoding="utf-8") as f:
                temporary = Path(f.name)
                json.dump(inputs,f,indent=2)
                f.write("\n")
            temporary.replace(TOKENS)
        setup = {
            "pins":pins|{str(p):sha(p) for p in methods},"tokens_sha256":sha(TOKENS),
            "cohorts":COHORTS,"domains_order":list(COHORTS),"windows_per_domain":DOCS,"tokens_per_window":WIDTH,
            "dense":plan["source"],"arms":receipt["models"],"layers":len(plan["widths"]),
            "ffn_widths":plan["widths"],
            "scope":"First 512 context tokens of the original first window, for each of the first two eligible "
                    "distinct documents in each hashed historical held-out corpus. Native dense BF16 prefill "
                    "with layer RoPE; cache each layer input and dense outputs before and after its true "
                    "post-feedforward RMSNorm. The three physical students run each isolated FFN only on "
                    "these identical inputs through the unchanged dense RMSNorm. Aggregate squared difference "
                    "over squared dense output norm, plus layer-wise and paired linear→quadratic decomposition. "
                    "No free decoding, scores, model fitting, weight changes or selection.",
        }
        if LOCK.exists() and READ(LOCK)!=setup:
            raise ValueError("Frozen shared-input local evaluation scope changed")
        if not LOCK.exists():
            write_json(LOCK,setup)
    print("frozen",LOCK,sha(LOCK),flush=True)


def locked():
    plan = READ(LOCK)
    for path,digest in plan["pins"].items():
        verify(path,digest)
    verify(TOKENS,plan["tokens_sha256"])
    return plan,READ(TOKENS)


def capture(model,inputs):
    cache = {}
    with ExitStack() as stack:
        stack.enter_context(decoder_layer_rope())
        for i,block in enumerate(model.model.layers):
            row = cache[i]={}
            stack.enter_context(block.mlp.register_forward_hook(
                lambda _module,args,y,row=row:row.update(x=args[0].detach().clone(),raw=y.detach().clone())))
            stack.enter_context(block.post_feedforward_layernorm.register_forward_hook(
                lambda _module,_args,y,row=row:row.update(post=y.detach().clone())))
        batch = len(inputs)
        decoder = Decoder(model,batch=batch,context=WIDTH,graph=False)
        decoder.prefill(inputs,list(range(batch)))
    for record in cache.values():
        if set(record)!={"x","raw","post"} or any(x.shape!=(len(inputs),WIDTH,4096) or
                                                x.dtype!=torch.bfloat16 for x in record.values()):
            raise ValueError("Dense hooks did not preserve all same-input native BF16 positions")
    return cache


def raw_error(predicted,reference):
    return predicted.double()-reference.double()


def ratios(reference, arms, domains):
    by_domain = {}
    for j,domain in enumerate(domains):
        rows = slice(j*DOCS,(j+1)*DOCS)
        reference_energy = float(reference[rows].double().square().sum())
        squared = {}
        for role,y in arms.items():
            squared[role] = float(raw_error(y[rows],reference[rows]).square().sum())
        linear = raw_error(arms[source.ROLE_LINEAR][rows],reference[rows])
        delta = raw_error(arms[source.ROLE_QUADRATIC][rows],arms[source.ROLE_LINEAR][rows])
        cross,step = float(2*(linear*delta).sum()),float(delta.square().sum())
        if abs(squared[source.ROLE_QUADRATIC]-squared[source.ROLE_LINEAR]-cross-step)>max(1.e-8,1.e-11*reference_energy):
            raise ValueError("Quadratic-minus-linear error decomposition did not close")
        by_domain[domain] = {"dense_squared_output_energy":reference_energy,
                             "squared_error":squared,
                             "relative_squared_error_pct":{r:100*v/reference_energy for r,v in squared.items()},
                             "quadratic_minus_linear_cross_term_pct":100*cross/reference_energy,
                             "quadratic_minus_linear_added_delta_squared_pct":100*step/reference_energy}
    return by_domain


def summarize(layers,domains):
    result = {}
    for point in ("before_post_ff_rms","after_post_ff_rms"):
        result[point] = {}
        for domain in (*domains,"pooled"):
            names = domains if domain=="pooled" else (domain,)
            cells = [row[point][g] for row in layers for g in names]
            total = sum(c["dense_squared_output_energy"] for c in cells)
            pooled = {r:100*sum(c["squared_error"][r] for c in cells)/total for r in source.ROLES}
            per_layer = [
                {r:100*sum(row[point][g]["squared_error"][r] for g in names)
                   /sum(row[point][g]["dense_squared_output_energy"] for g in names)
                 for r in source.ROLES}
                for row in layers
            ]
            comp = [x[source.ROLE_QUADRATIC]-x[source.ROLE_LINEAR] for x in per_layer]
            result[point][domain] = {
                "relative_squared_error_pct":pooled,
                "quadratic_relative_error_change_vs_linear_pct":
                    100*(pooled[source.ROLE_QUADRATIC]/pooled[source.ROLE_LINEAR]-1),
                "quadratic_layers_better_than_linear":sum(x<0 for x in comp),
                "quadratic_layers_worse_than_linear":sum(x>0 for x in comp),
                "quadratic_layers_better_than_slice":sum(x[source.ROLE_QUADRATIC]<x[source.ROLE_SLICE] for x in per_layer),
                "quadratic_minus_linear_median_layer_pp":float(torch.tensor(comp,dtype=torch.float64).quantile(.5)),
                "quadratic_minus_linear_cross_term_pct":sum(c["quadratic_minus_linear_cross_term_pct"]
                                                           *c["dense_squared_output_energy"] for c in cells)/total,
                "quadratic_minus_linear_added_delta_squared_pct":sum(c["quadratic_minus_linear_added_delta_squared_pct"]
                                                                    *c["dense_squared_output_energy"] for c in cells)/total,
            }
    return result


@torch.inference_mode()
def run(gpu):
    plan,windows = locked()
    device = torch.device(f"cuda:{gpu}")
    torch.set_num_threads(4)
    paths = {role:Path(spec["path"])/"model.safetensors" for role,spec in plan["arms"].items()}
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda role:verify(paths[role],plan["arms"][role]["shards"][paths[role].name]),source.ROLES))
    lease = source.native.native.official.linear.WORK.parent/f"cuda{gpu}.lease"
    with lease.open("a") as device_lock, ExitStack() as stack:
        fcntl.flock(device_lock,fcntl.LOCK_EX)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        net,_ = source.branch.load({"parent":plan["dense"]},device)
        net.eval()
        domains = plan["domains_order"]
        inputs = [win for domain in domains for win in windows[domain]]
        tape = capture(net,inputs)
        print("captured",len(tape),"layers on",len(inputs)*WIDTH,"dense token positions",flush=True)
        opened = {role:stack.enter_context(safe_open(path,framework="pt",device="cpu")) for role,path in paths.items()}
        layers = []
        for i,block in enumerate(net.model.layers):
            g,u,d = keys(i)
            saved = tape.pop(i)
            if not block.mlp(saved["x"]).equal(saved["raw"]) or not block.post_feedforward_layernorm(saved["raw"]).equal(saved["post"]):
                raise ValueError("Dense native FFN replay differs from its captured BF16 execution")
            sliced = opened[source.ROLE_SLICE]
            gate_cpu,up_cpu = (sliced.get_tensor(k) for k in (g,u))
            width = plan["ffn_widths"][i]
            if gate_cpu.shape!=(width,4096) or up_cpu.shape!=gate_cpu.shape:
                raise ValueError("Unexpected retained nonlinear width")
            for role in (source.ROLE_LINEAR,source.ROLE_QUADRATIC):
                if not gate_cpu.equal(opened[role].get_tensor(g)) or not up_cpu.equal(opened[role].get_tensor(u)):
                    raise ValueError("The exact physical repairs used different retained channels")
            x = saved["x"]
            active = block.mlp.act_fn(F.linear(x,gate_cpu.to(device)))*F.linear(x,up_cpu.to(device))
            outputs = {}
            for role in source.ROLES:
                down = opened[role].get_tensor(d).to(device)
                if down.shape!=(4096,width) or down.dtype!=torch.bfloat16:
                    raise ValueError("Unexpected physical down-projection storage")
                outputs[role] = F.linear(active,down)
            post = {key:block.post_feedforward_layernorm(value) for key,value in outputs.items()}
            layers.append({"layer_zero_based":i,"retained_width":width,
                           "before_post_ff_rms":ratios(saved["raw"],outputs,domains),
                           "after_post_ff_rms":ratios(saved["post"],post,domains)})
            if (i+1)%8==0:
                print("replayed layers",i+1,flush=True)
    result = {"protocol_sha256":sha(LOCK),"dense_replay_bit_exact_layers":len(layers),
              "layers":layers,"pooled_and_layer_summary":summarize(layers,domains)}
    out = REPORT/"result.json"
    write_json(out,result)
    print(out,sha(out),result["pooled_and_layer_summary"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage",required=True)
    sub.add_parser("freeze")
    launch = sub.add_parser("run")
    launch.add_argument("--gpu",type=int,choices=(2,),required=True)
    a = parser.parse_args()
    if a.stage=="freeze":
        freeze()
    else:
        run(a.gpu)
