"""Check the two observed math divergences by reverting only their changed rows."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts import audit_olmo31_static_body_public as public
from scripts import fit_olmo31_sparse_body_transport as fit
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = public.REPORT/"math_row_reversion"
WORK = public.WORK/"math_row_reversion"
LOCK = REPORT/"protocol.json"
OUT = REPORT/"outcome.json"


def freeze():
    base,plan,anchor = public.freeze()
    f = public.REPORT/"math.json"
    prior = public.phase.READ(f)
    verify(public.LOCK,prior["protocol_sha256"])
    verify(prior["raw"],prior["sha256"])
    observed = public.phase.READ(prior["raw"])
    changed = set(public.phase.READ(fit.RESULT)["geometry"]["rows"])
    examples, evidence = {}, {}
    for group,(rows,shape,kind,old,grade) in public.cases(plan,anchor,"math").items():
        affected = []
        for candidate in observed[group]:
            ref = old[candidate["id"]]
            if not ref[grade] or candidate[grade]:
                continue
            fork = next((z for z in enumerate(zip(ref["tokens"],candidate["tokens"])) if z[1][0] != z[1][1]),None)
            if fork is None:
                continue
            step,(before,after) = fork
            eligible = sorted({before,after}&changed)
            evidence[f"{group}/{ref['id']}"] = {"position":step,"base":before,"edited":after,"editable":eligible}
            affected.append(ref["id"])
        examples[group] = ([q for q in rows if q["id"] in affected],shape,kind)
    modes = sorted({j for q in evidence.values() for j in q["editable"]})
    if not modes:
        raise ValueError("No editable row in the recorded first divergence")
    protocol = {"pins":{str(p):sha(p) for p in (Path(__file__),public.LOCK,f,fit.LOCK,fit.RESULT)},
                "observed":evidence,"reversions":[[j] for j in modes]+[modes],
                "scope":"Restore exactly the frozen anchor rows involved in observed first divergences. "
                        "These same failed public cases are diagnostic. No independent confirmation."}
    if LOCK.exists() and public.phase.READ(LOCK) != protocol:
        raise ValueError("The diagnostic math row reversion changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True,mode=0o700)
        write_json(LOCK,protocol)
    return base,protocol,examples


@torch.inference_mode()
def run(base,protocol,examples,gpu):
    d = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(d)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,tok = public.study.load(base,public.hold.model_spec(base,"forward"),d)
    ids = protocol["reversions"][-1]
    with ExitStack() as stack:
        anchor = Checkpoint(stack,base["models"]["math_forward"])
        original = anchor.tensor("lm_head.weight")[ids].to(d)
    head = model.lm_head.weight
    adapted = head[ids].clone()
    response, report = {}, {}
    for rows in protocol["reversions"]:
        suffix = "_".join(map(str,rows))
        head[ids] = adapted
        mask = [ids.index(j) for j in rows]
        head[rows] = original[mask]
        response[suffix],report[suffix] = {},{}
        for group,(cases,shape,kind) in examples.items():
            q = base|{"shape":{kind:shape}}
            results = public.public_math.evaluation.native.packet(model,tok,cases,q,kind) if cases else []
            response[suffix][group] = results
            report[suffix][group] = {x["id"]:{"strict":x["strict"],"finish":x["finish"],"length":len(x["tokens"])}
                                     for x in results}
        print(suffix,report[suffix],flush=True)
    raw = WORK/"math.json"
    public.phase.SAVE(raw,response)
    write_json(OUT,{"protocol_sha256":sha(LOCK),"raw":str(raw),"sha256":sha(raw),"results":report})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,default=2)
    args = cli.parse_args()
    base,protocol,examples = freeze()
    lease = public.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        run(base,protocol,examples,args.gpu)
