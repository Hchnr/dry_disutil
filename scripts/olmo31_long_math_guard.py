"""Protect native long arithmetic decisions while retaining the sparse code edit."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors.torch import save_file

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo31_sparse_body_disjoint_math as disjoint
from scripts import export_olmo31_sparse_body_transport as physical
from scripts import olmo31_sparse_body_math_guard as prior
from scripts.ifeval_run import sha, verify, write_json

fit, parent, public = prior.fit, prior.parent, prior.public
READ, SAVE = parent.READ, parent.SAVE
REPORT, WORK = fit.REPORT / "long_math_guard", fit.WORK / "long_math_guard"
LOCK, ROWS = REPORT / "protocol.json", WORK / "development.json"
GROUPS = disjoint.GROUPS
RESULT = REPORT / "construction.json"
BUNDLE = WORK / "rows.safetensors"


def freeze():
    base, old, _ = public.freeze()
    _, earlier = prior.freeze()
    _, held = disjoint.freeze()
    if LOCK.exists():
        saved = READ(LOCK)
        for f, digest in saved["pins"].items():
            verify(f,digest)
        verify(ROWS,saved["rows_sha256"])
        return base,saved
    all_math = READ(disjoint.source.CASES)
    excluded = {q["id"] for g in GROUPS for q in READ(disjoint.ROWS)[g]}
    excluded.update(q["id"] for q in READ(old["math_cases"])[GROUPS[0]])
    selected = {q["id"] for q in all_math[GROUPS[0]]}-excluded
    if len(selected) < 12 or "gsm8k-509" in selected:
        raise ValueError("Insufficient nonoverlapping arithmetic development")
    rows = {g:[q for q in all_math[g] if q["id"] in selected] for g in GROUPS}
    if any({q["id"] for q in rows[g]} != selected for g in GROUPS):
        raise ValueError("The math development formats are not paired")
    shapes = {}
    for g in GROUPS:
        cap = held["shapes"][g]["cap"]
        width = (max(len(q["input_ids"]) for q in rows[g])+63)//64*64
        shapes[g] = {"prompt_width":width,"cap":cap,"context":(width+cap+127)//128*128}
    reports = READ(physical.RECEIPT)
    if not reports.get("models") or not prior.RECEIPT.is_file():
        raise ValueError("Both unguarded and seen-guard sparse checkpoints must exist")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True,mode=0o700)
    SAVE(ROWS,rows)
    refs = (Path(__file__),Path(parent.__file__), prior.LOCK,prior.OUT,prior.RECEIPT,prior.BUNDLE,
            public.LOCK,Path(old["math_cases"]),disjoint.LOCK,disjoint.ROWS,disjoint.source.LOCK,
            disjoint.source.CASES,fit.LOCK,fit.RESULT,physical.RECEIPT)
    cfg = {"pins":{str(p):sha(p) for p in refs}, "rows_sha256":sha(ROWS),
           "shape":shapes,"questions":len(selected),"excluded_ids":sorted(excluded),
           "source":base["models"]["math_forward"],"support":earlier["support"],
           "analytic_iterations":8,"active_per_round":96,"relative_correction_limit":.65,
           "raw_logits_drift_limit":.003,"math_margin":.0125,
           "scope":"Capture full native arithmetic rollouts from the original single-row parent on all public "
                   "archive questions excluded from both prior public and disjoint evaluations. Only successful "
                   "complete native trajectories may protect decisions. Fit the minimum sparse margin correction "
                   "in the nullspace of exact earlier code states and already restored math anchors. Source "
                   "correction does not read the held result or independent newly authored arithmetic."}
    write_json(LOCK,cfg)
    return base,cfg


class NativeTrajectoryCapture(FixedShapeDecoder):
    """Record original raw BF16 competition at each naturally visited state."""

    def __init__(self, model, batch, shape, rows, seen):
        self.capture, self.support = seen, rows
        mask = torch.ones(model.lm_head.weight.shape[0],device=model.device,dtype=torch.bool)
        mask[rows] = False
        self.outside = mask
        super().__init__(model,batch,shape["context"],physical_batch=batch,max_prompt=shape["prompt_width"])
        self.recurrent = seen[-1]

    def add(self, slots, hidden, scores):
        original = scores.index_select(1,self.support)
        protected,winners = scores.max(1)
        outside,outside_ids = scores.masked_fill(~self.outside,-torch.inf).max(1)
        for pos,slot in enumerate(slots):
            self.states[slot].append(hidden[pos].detach().clone())
            rivals = torch.stack((winners[pos].float(), protected[pos].float(),
                                  outside_ids[pos].float(), outside[pos].float()))
            self.decisions[slot].append(torch.cat((original[pos].float(), rivals)))

    def begin(self):
        self.states = [[] for _ in range(self.batch)]
        self.decisions = [[] for _ in range(self.batch)]

    def prefill(self, seq, slots):
        self.capture.clear()
        logits = super().prefill(seq,slots)
        h = parent.earlier.by_prefill_position(self.capture,seq,self.recurrent.dtype,self.recurrent.device)
        self.add(slots,h,logits)
        return logits

    def step(self,tokens,lengths):
        choices = super().step(tokens,lengths)
        # Store only active sites; EOS positions are recorded as ordinary decisions.
        members = [i for i,m in enumerate(lengths) if m]
        if members:
            self.add(members,self.recurrent[members],self.decode_logits[members])
        return choices


@torch.inference_mode()
def capture(base, plan, group, device):
    receipt = REPORT / f"{group}_capture.json"
    if receipt.exists():
        previous = READ(receipt)
        verify(LOCK,previous["protocol_sha256"])
        verify(previous["bundle"],previous["bundle_sha256"])
        verify(previous["raw"],previous["raw_sha256"])
        return
    net,tok = parent.study.load(base,plan["source"],device)
    rows = READ(ROWS)[group]
    shape, n = plan["shape"][group], base["batch"]
    ix = torch.tensor(plan["support"],device=device)
    cache, states, labels, trajectories, spans = [],[],[],[],[]
    with decoder_layer_rope(),net.lm_head.register_forward_pre_hook(lambda _,args:cache.append(args[0])):
        dec = NativeTrajectoryCapture(net,n,shape,ix,cache)
        for start in range(0,len(rows),n):
            batch = rows[start:start+n]
            witness = public.public_math.evaluation.native.official.BASE.common.WitnessTokenizer(tok)
            dec.begin()
            slots = {q["id"]:i for i,q in enumerate(batch)}
            prompts = [(q,q["input_ids"],shape["cap"]) for q in batch]
            for q,text,number,finish in dec.generate(prompts,base["stops"],witness,lambda *_:False):
                ids = list(witness.ids)
                if len(ids)!=number or tok.decode(ids,skip_special_tokens=False)!=text:
                    raise ValueError("The complete native arithmetic answer changed")
                grade = public.public_math.evaluation.native.official.judge("math_canonical",q,text)
                strict = grade["correct"] and finish=="eos"
                trajectories.append({"id":q["id"],"tokens":ids,"finish":finish,"strict":strict,**grade})
                if strict:
                    i = slots[q["id"]]
                    observed = torch.stack(dec.decisions[i]).cpu()
                    winners = observed[:,-4].to(torch.int64).tolist()
                    if winners[:-1] != ids or winners[-1] not in base["stops"]:
                        raise ValueError("The state capture did not replay each delivered action and EOS")
                    spans.append({"id":q["id"],"states":len(winners)})
                    states.append(torch.stack(dec.states[i]).cpu())
                    labels.append(observed)
            print(group,start,"captured",sum(r["states"] for r in spans),"passed",len(spans),flush=True)
    dest = WORK/f"{group}_native.safetensors"
    if not states:
        raise ValueError("No complete arithmetic trajectory could be protected")
    save_file({"hidden":torch.cat(states),"related":torch.cat(labels)},str(dest),
              metadata={"protocol_sha256":sha(LOCK)})
    raw = WORK/f"{group}_native.json"
    SAVE(raw,trajectories)
    write_json(receipt,{"protocol_sha256":sha(LOCK),"bundle":str(dest),"bundle_sha256":sha(dest),
                        "raw":str(raw),"raw_sha256":sha(raw),"spans":spans,
                        "states":sum(q["states"] for q in spans)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group",choices=(*GROUPS,"freeze"))
    cli.add_argument("--gpu",type=int,default=2)
    args = cli.parse_args()
    base,plan = freeze()
    if args.group == "freeze":
        print(sha(LOCK),plan["questions"],flush=True)
    else:
        lease = parent.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            capture(base,plan,args.group,device)
