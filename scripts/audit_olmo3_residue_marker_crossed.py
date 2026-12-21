"""Cross native body states and full vocabulary heads on frozen residue source forks."""

from itertools import product
from pathlib import Path

from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_residue_marker_forks as forks
from scripts.ifeval_run import sha, verify, write_json


study, prior = forks.study, forks.prior
LOCK,OUT = (study.REPORT/f"{name}.json" for name in ("crossed_source_protocol","crossed_source_outcome"))
GPU = 3


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    base = prior.pinned(study.LOCK)
    roster = study.WORK/"source.json"
    verify(roster,base["suites"]["source"]["sha256"])
    cases = prior.READ(roster)
    native, files = {}, [Path(__file__),Path(forks.__file__),Path(forks.census.__file__),study.LOCK,roster]
    for shape in (4,1):
        raw = study.WORK/f"student_b{shape}.json"
        receipt = study.REPORT/raw.name
        verify(raw,prior.pinned(receipt)["raw_sha256"])
        native[shape] = prior.READ(raw)["rows"]
        files.extend((raw,receipt))
    path = Path(base["models"][study.STUDENT]["path"])/"tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    proposals = forks.proposals(tokenizer,cases,[(native[s],None) for s in (4,1)],
                                study.panel.runner.source.panel.program_score)
    result = {"pins":{str(path):sha(path) for path in files},"gpu":GPU,"proposals":proposals,
              "native_source_rows":native,"models":base["models"],"stops":base["stops"],
              "scope":"Source-only. Preserve actual student prompt, cached generated prefixes, sibling lanes, and B1/B4 "
                      "shape. Wrapped proposals use the repaired action, literal flank proposals use the native action. "
                      "Cross Think and student body states against both complete readouts, demand stride-preserving "
                      "same-head A/A at every state, and record full-vocabulary rank, alias semantics, and argmax. "
                      "No fresh panel output, full-model decode changes, or weight writes."}
    write_json(LOCK,result)
    print("frozen crossed source proposals",[(k,r["stratum"],r["family"]) for k,r in proposals.items()],flush=True)
    return result


class FollowSource(LogitsProcessor):
    def __init__(self,width,schedules,pad):
        self.width,self.schedules,self.pad = width,schedules,pad

    def __call__(self,ids,scores):
        offset = ids.shape[-1]-self.width
        forced = scores.clone()
        for lane,schedule in enumerate(self.schedules):
            expected = schedule[:offset] + [self.pad]*max(0,offset-len(schedule))
            if ids[lane,self.width:].tolist()!=expected:
                raise ValueError(f"Native group lost archived prefix in lane {lane} at {offset}")
            desired = schedule[offset] if offset<len(schedule) else self.pad
            forced[lane].fill_(-torch.inf)
            forced[lane,desired] = 0.
        return forced


@torch.inference_mode()
def capture(net, plan, cases, schedules, offsets):
    inputs = [row["input_ids"] for row in cases]
    width = max(map(len,inputs))
    pad = net.config.pad_token_id
    padded = [[pad]*(width-len(seq))+seq for seq in inputs]
    masks = [[0]*(width-len(seq))+[1]*len(seq) for seq in inputs]
    captured = {}
    counter = 0

    def collect(_module,args,logits):
        nonlocal counter
        if counter in offsets:
            state = args[0]
            same = torch.empty_strided(state.shape,state.stride(),device=state.device,dtype=state.dtype)
            same.copy_(state)
            captured[counter] = (same,logits.detach().clone())
        counter+=1

    handle = net.lm_head.register_forward_hook(collect)
    settings = GenerationConfig(max_new_tokens=max(offsets)+1,do_sample=False,pad_token_id=pad,
                                eos_token_id=plan["stops"],use_cache=True)
    try:
        with olmo_layer_rope(net):
            net.generate(input_ids=torch.tensor(padded,device=net.device),attention_mask=torch.tensor(masks,device=net.device),
                         generation_config=settings,logits_processor=[FollowSource(width,schedules,pad)])
    finally:
        handle.remove()
    if set(captured)!=offsets:
        raise ValueError("Some registered native fork positions were never reached")
    return captured


def metrics(row, correct, alternate, tokens):
    scores = row.float()
    winner = int(scores.argmax())
    rank = 1+int((scores>scores[correct]).sum())+int((scores[:correct]==scores[correct]).sum())
    other = scores.clone()
    other[correct] = -torch.inf
    rival = int(other.argmax())
    return {"winner":winner,"winner_token":tokens[0].id_to_token(winner),
            "winner_shared_semantics":tokens[0].id_to_token(winner)==tokens[1].id_to_token(winner),
            "correct_rank":rank,"correct_logit":float(scores[correct]),
            "pair_margin":float(scores[correct]-scores[alternate]),"best_rival":rival,
            "correct_minus_all_rivals":float(scores[correct]-scores[rival])}


def shared(tokenizers,ids):
    first,second = tokenizers
    return all(first.id_to_token(i)==second.id_to_token(i) and first.id_to_token(i) is not None for i in ids)


@torch.inference_mode()
def run():
    plan = freeze()
    if OUT.exists():
        return prior.pinned(OUT)
    numbers = {}
    measurements = []
    for key,case in plan["proposals"].items():
        for shape,event in case["shapes"].items():
            batch = tuple(row["id"] for row in event["batch"])
            numbers.setdefault((shape,batch),[]).append((key,case,event))
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        student,student_tok = prior.model(plan,study.STUDENT,device)
        teacher,teacher_tok = study.official.open_role(plan,study.TEACHER,device)
        tokenizers = (student_tok,teacher_tok)
        names = ("student","think")
        models = dict(zip(names,(student,teacher),strict=True))
        for (shape,batch),events in numbers.items():
            records = {r["id"]:r for r in plan["native_source_rows"][shape]}
            offsets = {r[2]["offset"] for r in events}
            schedules = [forks.bridge.tokens(records[k]) for k in batch]
            group = events[0][2]["batch"]
            for i, case in enumerate(group):
                prefix = case["input_ids"]+schedules[i][:max(offsets)+1]
                if not shared(tokenizers,prefix):
                    raise ValueError(f"Source prompt or sibling history uses a tokenizer alias: {case['id']}")
            state = {role:capture(net,plan,group,schedules,offsets) for role,net in models.items()}
            for key,case,event in events:
                offset,lane = event["offset"],event["lane"]
                if event["prefix"]!=schedules[lane][:offset]:
                    raise ValueError("Recorded proposed prefix differs from the same scoring history")
                a,b = (event["target"],event["native"]) if case["stratum"]=="wrapped" else (
                    event["native"],event["target"])
                if not shared(tokenizers,(a,b)):
                    raise ValueError(f"The mathematically classified actions cross tokenizer aliases: {key}")
                observed, aa = {},{}
                for weight,body in product(names,repeat=2):
                    hidden,actual = state[body][offset]
                    logits = models[weight].lm_head(hidden)
                    if weight==body:
                        different = int((logits!=actual).count_nonzero())
                        aa[weight] = different
                        if different:
                            raise ValueError(f"Native full-vocabulary A/A diverged {key}/{shape}/{body}: {different}")
                    observed[f"{weight}_W_{body}_h"] = metrics(logits[lane,-1],a,b,tokenizers)
                st = observed["student_W_student_h"]["winner"]
                result = {"id":key,"shape":int(shape),"stratum":case["stratum"],"family":case["family"],
                          "batch":batch,"offset":offset,"correct":a,"alternate":b,"reproduced_native":st==event["native"],
                          "correct_text":student_tok.decode([a],skip_special_tokens=False),
                          "alternate_text":student_tok.decode([b],skip_special_tokens=False),"a_a":aa,"arms":observed}
                measurements.append(result)
                print(key,shape,case["stratum"],"native exact",result["reproduced_native"],
                      {k:(v["winner"],v["correct_rank"],v["pair_margin"]) for k,v in observed.items()},flush=True)
            write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"gpu":plan["gpu"],"expected":sum(
                len(v["shapes"]) for v in plan["proposals"].values()),"rows":measurements})
    return prior.pinned(OUT)


if __name__=="__main__":
    run()
