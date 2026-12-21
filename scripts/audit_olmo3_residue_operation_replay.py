"""Release competing operations from recorded student histories."""

from pathlib import Path

import torch
from transformers import GenerationConfig, LogitsProcessor

from scripts import audit_olmo3_residue_operation_forks as trial
from scripts.ifeval_run import sha, write_json


forks, study, prior = trial.forks, trial.study, trial.prior
OUTCOME = study.REPORT / "operation_replay.json"


class Replay(LogitsProcessor):
    def __init__(self, width, histories, lane, offset, action, stops):
        self.width, self.histories, self.lane = width, histories, lane
        self.offset, self.action, self.stops = offset, action, stops
        self.replayed = 0
        self.event = None

    def __call__(self, ids, scores):
        step = ids.shape[1]-self.width
        if step < self.offset:
            edited = scores.clone()
            for lane, sequence in enumerate(self.histories):
                if step < len(sequence) and int(scores[lane].argmax()) != sequence[step]:
                    token = sequence[step]
                    edited[lane].fill_(-torch.inf)
                    edited[lane,token] = scores[lane,token]
                    self.replayed += 1
            return edited
        if step != self.offset:
            return scores
        row = scores[self.lane]
        top = int(row.argmax())
        order = row.float().argsort(descending=True,stable=True)[:forks.MAX_RANK].tolist()
        choices = [a for a in order[1:] if a not in self.stops and row[top]-row[a] <= forks.MAX_GAP]
        word = self.action if self.action in choices else None
        self.event = {"top":top,"choice":word,"near":choices,"row":row.detach().clone()}
        if word is None:
            return scores
        edited = scores.clone()
        edited[self.lane].fill_(-torch.inf)
        edited[self.lane,word] = row[word]
        return edited


def generated(net, tok, plan, event, raw, action):
    prompts = [q["input_ids"] for q in event["batch"]]
    width = max(map(len,prompts))
    pad = net.config.pad_token_id
    masks = [[0]*(width-len(q))+[1]*len(q) for q in prompts]
    ids = [[pad]*(width-len(q))+q for q in prompts]
    histories = [forks.bridge.tokens(raw[q["id"]])[:event["offset"]] for q in event["batch"]]
    lane = event["lane"]
    hook = Replay(width,histories,lane,event["offset"],action,plan["stops"])
    settings = GenerationConfig(max_new_tokens=plan["cap"],do_sample=False,pad_token_id=pad,
                                eos_token_id=plan["stops"],use_cache=True)
    with forks.bridge.olmo_layer_rope(net):
        result = net.generate(input_ids=torch.tensor(ids,device=net.device),
                              attention_mask=torch.tensor(masks,device=net.device),
                              generation_config=settings,logits_processor=[hook],
                              stopping_criteria=[forks.bridge.EndWithFocal(
                                  lane,torch.tensor(plan["stops"],device=net.device))]).tolist()
    if result[lane][width:width+event["offset"]] != event["prefix"] or hook.event is None:
        raise ValueError("The selected history changed")
    response = prior.OLD.score(event["batch"][lane],tok,prompts[lane],result[lane][width:],set(plan["stops"]))
    return response | {"replayed_per_batch":hook.replayed}, hook.event


@torch.inference_mode()
def run():
    plan, records, sealed = forks.inventory("source")
    frozen = trial.freeze(plan,records,sealed)
    pins = {str(p):sha(p) for p in (Path(__file__),trial.LOCK,*(f for _,f in sealed))}
    results = {}
    with prior.gpu_lease(frozen["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = prior.model(plan,study.STUDENT,device)
        for case, events in frozen["events"].items():
            results[case] = {}
            for shape,(rows,_) in zip((4,1),sealed,strict=True):
                event = events[str(shape)]
                raw = {r["id"]:r for r in rows}
                baseline, frame = generated(net,tok,plan,event,raw,None)
                token = event["target"]
                target = frame["row"][token]
                result = {"offset":event["offset"],"top":frame["top"],"expected_top":event["native"],
                          "target":token,"gap":float(frame["row"][frame["top"]]-target),
                          "rank":1+int((frame["row"]>target).sum())+int((frame["row"][:token]==target).sum()),
                          "baseline":baseline,"arms":{}}
                if frame["top"] == event["native"] and token in frame["near"]:
                    repeated, aa = generated(net,tok,plan,event,raw,None)
                    exact = torch.equal(frame["row"],aa["row"]) and repeated["tokens"] == baseline["tokens"]
                    result["aa_exact"] = exact
                    foil = next((t for t in frame["near"] if t!=token),None)
                    if exact:
                        for label, action in (("repair",token),("foil",foil)):
                            if action is None:
                                continue
                            output, actual = generated(net,tok,plan,event,raw,action)
                            result["arms"][label] = output | {"action":actual["choice"],
                                                              "exact_scores":torch.equal(frame["row"],actual["row"])}
                results[case][str(shape)] = result
                print(case,shape,{k:v for k,v in result.items() if k not in ("baseline","arms")},
                      "replayed",baseline["replayed_per_batch"],
                      {k:(v["strict"],v["action"],v["exact_scores"]) for k,v in result["arms"].items()},flush=True)
                write_json(OUTCOME,{"pins":pins,"gpu":device.index,"results":results,
                                    "scope":"Replay earlier source history where needed. Release with unchanged "
                                            "three-logit gate and identical A/A before accepted alternatives."})


if __name__ == "__main__":
    run()
