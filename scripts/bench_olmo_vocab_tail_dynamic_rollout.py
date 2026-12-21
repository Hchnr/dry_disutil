"""Compare exact native-shape 31-step CUDA graphs on fixed OLMo 3 requests."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from hashlib import sha256 as digest
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_qk_transfer import LOCK as BASE_LOCK, RESULT as BASE_RESULT, METRICS, relative
from bench_olmo_vocab_tail_sides import qualify
from bench_qwen15b_compiled_subspace import graph_trace, measure, parity, row_storage, wall_token_trace
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import read, seal, verify
from tokenizers import Tokenizer

from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import CapturedDynamicDecode, SingleTokenSubspaceInput

ROOT = BASE_LOCK.parent.with_name("olmo3_vocab_tail_dynamic_rollout")
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
BASE_LOCK_SHA = "125a68a652167247a847cc94fc2b66f977fa6c5778e0241365565bc93e43333b"
BASE_RESULT_SHA = "53a1e4f0df5aa98038a4e059223782b47b8ee5682629e4bd1dfcdfe144f2098b"
C4 = BASE_LOCK.parent.with_name("olmo3_vocab_tail_sides") / "plan.json"
PG = Path("data/pg19/wiki_pg19_test.jsonl")
NAMESPACE = "drydistill/olmo3-vocab-tail-dynamic-rollout-v1/"
ARMS = ("teacher_native","teacher_graph","student_native","student_graph")
ROTATIONS = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = tuple(o for original in ROTATIONS for o in (original,original[::-1])) * 2


def new_cases(parent):
    student_path = Path(parent["student"]["path"])
    tokenizer_path = student_path / "tokenizer.json"
    verify(tokenizer_path,parent["student"]["sha256"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(tokenizer_path))
    old_ids = {c["id"] for c in parent["cases"]}
    old_heads = {tuple(c["ids"][:128]) for c in parent["cases"]}
    candidates = {"c4":read(C4)["fresh"]["records"],"pg19":list(read_jsonl(PG))}
    cases = {}
    for cohort, length in (("c4",128),("pg19",384)):
        eligible = []
        ordered = sorted(candidates[cohort],key=lambda row:digest(f"{NAMESPACE}{cohort}/{row['id']}".encode()).digest())
        for row in ordered:
            if row["id"] in old_ids:
                continue
            ids = row["ids"] if cohort == "c4" else tok.encode(row["text"],add_special_tokens=False).ids
            if tuple(ids[:128]) in old_heads or len(ids) < length + 31:
                continue
            eligible.append({"id":row["id"],"ids":ids[:length + 31]})
            old_ids.add(row["id"])
            old_heads.add(tuple(ids[:128]))
            if len(eligible) == 2:
                break
        if len(eligible) != 2:
            raise ValueError("Expected two genuinely distinct new real inputs per corpus")
        cases[cohort] = {"length":length,"measured":eligible[0],"seed":eligible[1]}
    return cases


def freeze():
    verify(BASE_LOCK,BASE_LOCK_SHA)
    verify(BASE_RESULT,BASE_RESULT_SHA)
    parent, proof = read(BASE_LOCK),read(BASE_RESULT)
    if proof["protocol_sha256"] != BASE_LOCK_SHA or not all(c["qualified"] for c in proof["cases"]):
        raise ValueError("Expected the exact accepted OLMo3 vocabulary and Q/K baseline")
    files = [Path(__file__),BASE_LOCK,BASE_RESULT,C4,PG,
             Path("src/drydistill/qwen_vocab_subspace_runtime.py"),Path("src/drydistill/compact_projection_runtime.py"),
             Path("src/drydistill/olmo_rope.py"),Path("scripts/bench_qwen15b_compiled_subspace.py")]
    ROOT.mkdir(parents=True,exist_ok=True)
    return seal(LOCK,{
        "sources_sha256":{str(p):sha256(p) for p in files},
        **{key:parent[key] for key in ("student","teacher","batch","steps_including_first","bootstrap")},
        "cases":new_cases(parent),
        "selection_namespace":NAMESPACE,
        "warmup":2,
        "orders":[list(order) for order in ORDERS],
        "precision":"Both weights must match their established native DynamicCache path for every full-vocabulary "
                    "BF16 vector, greedy IDs and final K/V in independent forced and free runs. Use a different "
                    "real prefix of identical length to initialize each graph, then replay the measured prefix.",
        "timing":"Native prefill remains unchanged per weight. Both graph arms capture the entire 31-step native "
                 "DynamicCache continuation, including every original growing shape, original SDPA and actual "
                 "positions. Student graph captures native compact arithmetic, removing all 64 nested launches "
                 "from Python per step. Both graph arms retain diagnostic logits writes and copy new prefill KV "
                 "into persistent seed buffers. First token is synchronized and remaining IDs delivered together "
                 "in all four arms. Graph creation and priming are measured separately.",
    })


def summaries(rows, conf):
    pairs = (("teacher_graph","teacher_native"),("student_graph","student_native"),
             ("student_native","teacher_native"),("student_graph","teacher_graph"))
    return {
        "medians":{r:{m:median(row[r][m] for row in rows) for m in METRICS} for r in ARMS},
        "contrasts":{f"{a}_vs_{b}":{m:relative(rows,a,b,m,conf) for m in METRICS} for a,b in pairs},
    }


def capture(model, seed, count):
    device = model.device
    torch.cuda.synchronize(device)
    before = (torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device))
    t0 = perf_counter()
    graph = CapturedDynamicDecode(model,seed,count)
    torch.cuda.synchronize(device)
    after = (torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device))
    return graph, {"setup_ms":1000*(perf_counter()-t0),"extra_allocated_bytes":after[0]-before[0],
                   "extra_reserved_bytes":after[1]-before[1],"final_seq_len":graph.final_cache.get_seq_length()}


def scope_at(runtime):
    return nullcontext if runtime is None else runtime.active


def check(model, scope, graph, prefix, suffix):
    answer = {}
    for mode, case_suffix in (("forced",suffix),("free",None)):
        with scope():
            old = wall_token_trace(model,prefix,case_suffix)
            new = graph_trace(graph,model,prefix,case_suffix)
        answer[mode] = parity(old,new)
        answer[mode]["native_seq_len"] = old[2].get_seq_length()
        answer[mode]["captured_seq_len"] = new[2].get_seq_length()
    expected = prefix.shape[-1] + len(suffix)
    if any(v["native_seq_len"] != expected or v["captured_seq_len"] != expected for v in answer.values()):
        raise ValueError("Position count changed when replaying the fixed-length trajectory")
    return answer


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    data = {"protocol_sha256":sha256(LOCK),"gpu_start":gpu_snapshot(device),"cases":[]}
    for role in ("student","teacher"):
        for name, expected in plan[role]["sha256"].items():
            verify(Path(plan[role]["path"])/name,expected)
    if torch.cuda.mem_get_info(device)[0] < 34 * 2**30:
        raise RuntimeError("Need 34 GiB free for two physical BF16 checkpoints and native graph pools")
    student = load_vocab_tail(Path(plan["student"]["path"]),device)
    student.set_input_embeddings(SingleTokenSubspaceInput(student.get_input_embeddings()))
    runtime = CompactProjectionRuntime(student)
    teacher = load_checkpoint(Path(plan["teacher"]["path"]),device)
    models = {"teacher":teacher,"student":student}
    scopes = {"teacher":scope_at(None),"student":scope_at(runtime)}
    for role, model in models.items():
        if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != plan[role]["params"]:
            raise ValueError("Changed checkpoint layout or dtype")
    data["storage_bytes"] = {role:row_storage(model) for role,model in models.items()}
    print("models loaded", {role:plan[role]["params"] for role in models},flush=True)
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model))
        for cohort, case in plan["cases"].items():
            n = case["length"]
            prefix = torch.tensor(case["measured"]["ids"][:n],device=device)[None]
            suffix = torch.tensor(case["measured"]["ids"][n:],device=device).reshape(-1,1,1)
            seed = torch.tensor(case["seed"]["ids"][:n],device=device)[None]
            if len(suffix) != plan["steps_including_first"] - 1 or seed.equal(prefix):
                raise ValueError("Expected exact frozen suffix length and a genuinely different graph seed")
            row = {"cohort":cohort,"context":n,"measured_id":case["measured"]["id"],"seed_id":case["seed"]["id"],
                   "gpu_before":gpu_snapshot(device),"capture":{},"parity":{},"qualified":False}
            data["cases"].append(row)
            graphs = {}
            for role, model in models.items():
                try:
                    graphs[role],row["capture"][role] = capture(model,seed,len(suffix))
                except RuntimeError as exc:
                    row["capture"][role] = {"error":str(exc)}
                    print("capture error",cohort,role,str(exc),flush=True)
                    continue
                row["parity"][role] = check(model,scopes[role],graphs[role],prefix,suffix)
                print("parity",cohort,role,row["capture"][role],
                      {k:(x["bitwise_positions"],x["same_ids"],x["same_final_cache_layers"])
                       for k,x in row["parity"][role].items()},flush=True)
                save(OUT,data)
            row["qualified"] = len(graphs) == 2 and all(
                qualify(x) for role in row["parity"].values() for x in role.values())
            save(OUT,data)
            if row["qualified"]:
                local = []
                for i, order in enumerate([ORDERS[-1],ORDERS[-2],*ORDERS]):
                    sample = {"order":list(order)}
                    for arm in order:
                        role, route = arm.split("_")
                        with scopes[role]():
                            sample[arm] = measure(models[role],prefix,suffix,graphs[role] if route=="graph" else None,device)
                    for role in models:
                        if sample[role+"_native"]["ids"] != sample[role+"_graph"]["ids"]:
                            raise ValueError("Paired timing delivered different same-weight tokens")
                    if i >= plan["warmup"]:
                        local.append(sample)
                row["rows"] = local
                row["stats"] = summaries(local,plan["bootstrap"])
                print("wall",cohort,{r:round(z["wall_ms"],2) for r,z in row["stats"]["medians"].items()},flush=True)
            row["gpu_after"] = gpu_snapshot(device)
            save(OUT,data)
            del graphs
            gc.collect()
            torch.cuda.empty_cache()
    data["gpu_final"] = gpu_snapshot(device)
    save(OUT,data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:2")
    options = parser.parse_args()
    if options.action == "freeze":
        freeze()
    else:
        run(torch.device(options.device))
