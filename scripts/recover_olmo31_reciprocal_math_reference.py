"""Recover the unchanged Math teacher after an unused truncated-prefix probe discrepancy."""

from fractions import Fraction
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_math500_teacher_complementarity as exact
from scripts import olmo31_first_fork_state_patch as replay
from scripts import olmo31_numeric_gain_transfer as teachers
from scripts import olmo31_reciprocal_rope_gains as main
from scripts.ifeval_run import sha, verify, write_json

LOCK = main.REPORT / "math31_recovery.json"
FAILURE = main.ART / "run.log"
DONE = ("donor_only","reciprocal","equal_uniform","code31")


def freeze():
    if LOCK.exists():
        recovery=main.read(LOCK)
        for file,digest in recovery["sources"].items():
            verify(Path(file),digest)
        return recovery
    p=main.checked()
    if (main.RAW/"math31.json").exists():
        raise FileExistsError("Reference already scored")
    error=FAILURE.read_text()
    if "Native cached preflight failed" not in error:
        raise ValueError("Expected original sanity-check stop")
    src=[Path(__file__),main.PLAN,FAILURE,main.REPORT/"construction.json",*(main.RAW/f"{r}.json" for r in DONE)]
    lock={"protocol_sha256":sha(main.PLAN),"sources":{str(f):sha(f) for f in src},
          "reason":"Only the Math teacher hit the generic synthetic truncated-48 preflight top1 guard; it was not scored. "
                   "The actual generator uses stock SDPA prefill on complete prompts, so the guarded comparison is stock "
                   "cached next step versus Flash with the exact same stock cache and actual first action. Audit all originally "
                   "locked 32 full prompts with L2 <.06 and exact next argmax. Failed rows use ordinary B1 SDPA from start "
                   "to native EOS/length for that row. No weight/input/score or existing arm changes." ,
          "original_failure_excerpt":error.splitlines()[-12:],"same_rows":len(p["cohort"])}
    write_json(LOCK,lock)
    print("frozen recovery",sha(LOCK),flush=True)
    return lock


def initial_pair(model,decoder,case):
    output=replay.prefill(model,case)
    first=output.logits.argmax(-1)
    n=len(case["ids"])
    replay.put_cache(decoder,output.past_key_values,0,n)
    a=model(first,past_key_values=output.past_key_values,use_cache=True,logits_to_keep=1).logits.flatten().float()
    b=decoder.forward(first,decoder.slots[:1],torch.tensor([n],dtype=torch.int32,device=model.device)).flatten().float()
    err=float((a-b).norm()/a.norm())
    guard=bool(err<.06 and a.argmax()==b.argmax())
    return {"native_seed":int(first),"next_stock":int(a.argmax()),"next_flash":int(b.argmax()),
            "stock_top2_margin":float(a.topk(2).values.diff().abs().item()),"relative_logit_error":err,"passes":guard}


def plain(model,case,tok,stops):
    y=replay.prefill(model,case)
    first=int(y.logits.argmax(-1))
    row,ids=case["row"],[]
    finish=None
    while finish is None:
        ix=int(y.logits.argmax(-1))
        if ix in stops:
            finish="eos"
        else:
            ids.append(ix)
            if len(ids)==case["limit"]:
                finish="length"
            elif row["task"]=="mbpp_diag" and len(ids)%16==0 and early_stop(row,tok.decode(ids,skip_special_tokens=False)):
                finish="stop"
        if finish is None:
            y=model(torch.tensor([[ix]],device=model.device),past_key_values=y.past_key_values,
                    use_cache=True,logits_to_keep=1)
    text=tok.decode(ids,skip_special_tokens=False)
    verdict=score(row,text)
    strict=(finish=="eos" and exact.explicit_answer(text,True)==Fraction(row["answer"])) if row["task"]=="gsm_diag" else bool(verdict["correct"])
    return {"id":row["id"],"task":row["task"],"first_token":first,"raw":int(verdict["correct"]),
            "strict":int(strict),"finish":finish,"generated":ids,"new_after_fork":len(ids),"verdict":verdict}


@torch.inference_mode()
def run():
    lock=freeze()
    plan=main.checked()
    cases=plan["cohort"]
    target=main.RAW/"math31.json"
    if target.exists():
        raise FileExistsError(target)
    tokenizer=Tokenizer.from_file(plan["settings"]["tokenizer"])
    model=teachers.load("math31")
    if sum(w.numel() for w in model.parameters())!=plan["parameters"]:
        raise ValueError("Reference count changed")
    context=((max(len(x["ids"])+x["limit"] for x in cases)+63)//64)*64
    with olmo_layer_rope(model),decoder_layer_rope():
        decoder=Decoder(model,batch=16,context=context)
        try:
            legacy=decoder.verify(cases[0]["ids"][:48])
        except ValueError as error:
            legacy={"failure":str(error)}
        proofs={case["row"]["id"]:initial_pair(model,decoder,case) for case in cases}
        matched=[c for c in cases if proofs[c["row"]["id"]]["passes"]]
        safety=[c for c in cases if not proofs[c["row"]["id"]]["passes"]]
        preflight={"deprecated_truncated_probe":legacy,"actual_prompt_matched_cache":proofs,
                   "ordinary_sdpa_rows":[c["row"]["id"] for c in safety]}
        write_json(main.REPORT/"math31_native_preflight.json",preflight)
        print("preflight",legacy,"full prompts matched",len(matched),"fallbacks",len(safety),flush=True)
        stops=plan["settings"]["stops"]
        rows=replay.decode_batches(model,decoder,tokenizer,matched,{},stops,"math31",{})
        for case in safety:
            rows.append(plain(model,case,tokenizer,stops))
            print("finished exact native fallback",case["row"]["id"],flush=True)
    by_id={r["id"]:r for r in rows}
    order=[x["row"]["id"] for x in cases]
    if set(order)!=set(by_id) or len(rows)!=len(order):
        raise ValueError("Order or teacher reference cohort changed")
    write_json(target,{"protocol_sha256":sha(main.PLAN),"parameters":lock.get("parameters",plan["parameters"]),
                       "recovery_sha256":sha(LOCK),"preflight":preflight,"rows":[by_id[k] for k in order]})
    main.report()


if __name__=="__main__":
    run()
