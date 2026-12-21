"""Control whether one forced nonterminal fixes closed code in a fixed training pair."""

from pathlib import Path

import torch

from scripts import audit_olmo3_code_stop_frontier_native as native
from scripts.ifeval_run import sha, write_json


scan, prior, graft = native.scan, native.prior, native.graft
LOCK, OUT = (scan.REPORT / name for name in ("delay_control_protocol.json", "delay_control_outcome.json"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan = prior.pinned(native.LOCK)
    output = prior.pinned(native.OUT)
    if len(output["rows"]) != 4*len(plan["pairs"]):
        raise ValueError("The primary replay must finish before the separate wide-gap control")
    pair = plan["pairs"][0]
    tests = [row for row in output["rows"] if row["pair"]==0]
    if len(tests) != 4 or any(not any(x["mode"]=="native_eos" and x["complete_frame"] for x in row["events"])
                              for row in tests):
        raise ValueError("The fixed pair must have four replay-confirmed actual EOS positions")
    pins = (Path(__file__),native.LOCK,native.OUT,graft.MODEL,graft.FREE)
    result = {"pins":{str(path):sha(path) for path in pins},"fixed_pair":pair,"tests":tests,"gpu":plan["gpu"],
              "scope":"First matched pair by frozen archive ordering, both shapes. Deliberately ignore the near-gap "
                      "condition for one diagnostic control. Force exactly the native best nonterminal once where "
                      "the complete fenced program chose EOS, then release. This is not an admitted intervention "
                      "or evidence for weight fitting; it tests whether later text can change incorrect closed code."}
    write_json(LOCK,result)
    return result


@torch.inference_mode()
def run():
    locked = freeze()
    if OUT.exists():
        return prior.pinned(OUT)
    plan = prior.pinned(native.LOCK) | {"maximum_margin":100.0}
    records = []
    with prior.gpu_lease(locked["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        for target in locked["tests"]:
            source = locked["fixed_pair"][target["side"]]
            shape = target["shape"]
            group, lane = (source["group"],source["lane"]) if shape==4 else ([source["case"]],0)
            event, = (record for record in target["events"] if record["mode"]=="native_eos")
            rows,_,actual = native.generate(net,tok,plan,group,[lane],(lane,event))
            before, after = target["baseline"], rows[lane]
            text = tok.decode(after["tokens"],skip_special_tokens=False)
            bounds = scan.first_standalone_fence(text)
            same_first = bounds and text[:bounds[-1]].strip() == tok.decode(before["tokens"],skip_special_tokens=False).strip()
            records.append({"id":target["id"],"shape":shape,"side":target["side"],"batch":target["batch"],
                            "matched":actual is not None,"event":event,"applied":actual,"native":before,
                            "release":after,"same_first_block":bool(same_first)})
            print(target["id"],shape,"exact",actual is not None,"strict",before["strict"],after["strict"],
                  "length",len(before["tokens"]),len(after["tokens"]),"EOS",after["terminal"],flush=True)
    result = {"pins":{str(LOCK):sha(LOCK)},"rows":records}
    write_json(OUT,result)
    return result


if __name__=="__main__":
    run()
