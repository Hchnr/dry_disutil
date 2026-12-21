"""Split PG-19 development loss into FFN arithmetic shape and structural change."""

import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import olmo32b_ffn_to_readout_budget as changed
from olmo32b_ffn_restored_arithmetic import RestoredFFNArithmetic
import torch
from tokenizers import Tokenizer


base, shared = changed.base, changed.shared
REPORT = changed.REPORT / "parent_shape_audit"
TASK = "wiki_pg19_validation"
ROLE = "temporary_parent_width"


def freeze(devices):
    construction = base.read(changed.REPORT/"construction.json")
    frozen = base.read(changed.REPORT/"protocol.json")
    admitted = base.read(changed.REPORT/changed.ROLE/"admission.json")
    if admitted["admitted"]:
        raise ValueError("The development-only diagnosis follows the completed structural gate failure")
    parent = changed.PARENT_REPORT/"development"/f"{TASK}.jsonl"
    candidate = changed.REPORT/changed.ROLE/"development"/f"{TASK}.jsonl"
    sources = (Path(__file__),Path(RestoredFFNArithmetic.__init__.__code__.co_filename),
               changed.REPORT/"protocol.json",changed.REPORT/"construction.json",
               changed.OUT/changed.ROLE/changed.first.accepted.MANIFEST,changed.PARENT/"overlay.json",
               parent,candidate,shared.REPORT/"protocol.json")
    old_widths = base.read(changed.PARENT/"overlay.json")["ffn_widths"]
    placement = {i: {"removed":row["selected"],"width":construction["widths"][int(i)]}
                 for i,row in construction["layers"].items()}
    plan = {"scope": "No fitting, admission or holdout. Use the same physical packed FFN weights and exact-zero removed "
                     "coordinates, restoring only original GEMM operand shape as temporary scratch.",
            "devices":list(map(str,devices)),"restored_widths":old_widths,"placement":placement,
            "native_pg19":str(candidate),"prior_pg19":str(parent),"check":frozen["check"],
            "source_sha256":{str(path):shared.sha256(path) for path in sources}}
    lock = REPORT/"protocol.json"
    if lock.exists() and base.read(lock)!=plan:
        raise ValueError("Do not update a frozen arithmetic diagnosis")
    if not lock.exists():
        shared.save(lock,plan)
    return plan


def delta_breakdown(previous,packed,restored):
    from drydistill.eval_data import read_jsonl

    def scores(path):
        rows = list(read_jsonl(path))
        return {r["id"]:r for r in rows}

    old, new, padded = map(scores,(previous,packed,restored))
    if not old.keys()==new.keys()==padded.keys():
        raise ValueError("Arithmetic attribution requires exactly the same documents")
    records = []
    for name in old:
        a,b,c = (group[name] for group in (old,new,padded))
        if len({r["tokens"] for r in (a,b,c)})!=1:
            raise ValueError("The diagnostic must preserve the same document token counts")
        records.append({"id": name,"tokens": a["tokens"],"native_minus_parent":b["nll"]-a["nll"],
                        "shape_only":b["nll"]-c["nll"],"structural_parent_shape":c["nll"]-a["nll"]})
    return {"documents":records,"totals":{field:sum(r[field] for r in records) for field in
                                          ("tokens","native_minus_parent","shape_only","structural_parent_shape")}}


@torch.inference_mode()
def run(devices):
    plan = freeze(devices)
    model = changed.anchors.load(changed.OUT/changed.ROLE,devices)
    restored = RestoredFFNArithmetic(model,plan["restored_widths"],{int(i):p for i,p in plan["placement"].items()})
    tokenizer = Tokenizer.from_file(str(changed.PARENT/"tokenizer.json"))
    scoring = base.read(shared.REPORT/"protocol.json")
    arithmetic = []
    with shared.olmo_layer_rope(model):
        for domain,rows in plan["check"].items():
            sample = torch.tensor([rows[0]["ids"][:128]],device=devices[0])
            normal = model(input_ids=sample,use_cache=False).logits
            with restored.active():
                padded = model(input_ids=sample,use_cache=False).logits
            residual = padded.float()-normal.float()
            arithmetic.append({"domain":domain,"tokens":sample.numel(),"logits":normal.numel(),
                               "different_bf16_values":int((normal.view(torch.int16)!=padded.view(torch.int16)).sum()),
                               "same_argmax":int((normal.argmax(-1)==padded.argmax(-1)).sum()),
                               "relative_l2":float(residual.norm()/normal.float().norm()),"max_abs":float(residual.abs().max())})
        shared.save(REPORT/"training_check_arithmetic.json",arithmetic)
        with restored.active(), patch.multiple(shared,REPORT=REPORT,TASKS={TASK:shared.TASKS[TASK]}):
            diagnostics = shared.evaluate(model,tokenizer,scoring,ROLE,"development")
    output = REPORT/ROLE/"development"/f"{TASK}.jsonl"
    result = {"parent_width_diagnostic":diagnostics,
              "restored_vs_packed":shared.compare(Path(plan["native_pg19"]),output),
              "restored_vs_old_rank1515":shared.compare(Path(plan["prior_pg19"]),output),
              "nll_attribution":delta_breakdown(Path(plan["prior_pg19"]),Path(plan["native_pg19"]),output),
              "holdout_opened":False}
    shared.save(REPORT/"result.json",result)
    print("PG arithmetic versus structural split",result["nll_attribution"]["totals"],flush=True)


if __name__=="__main__":
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for index in (5,6):
            fcntl.flock(locks.enter_context((base.ROOT.parent/f"cuda{index}.lease").open("r+")),fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices = [torch.device("cuda:5"),torch.device("cuda:6")]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(devices)
