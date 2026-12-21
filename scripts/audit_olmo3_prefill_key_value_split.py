"""Compare isolated key and value prefill transport on one frozen B1 decoder."""

import argparse
from pathlib import Path

import torch
from transformers import DynamicCache

from scripts import audit_olmo3_prefill_cache_transfer as original
from scripts.ifeval_run import sha, verify, write_json

PRIOR = original.prior
REPORT = original.REPORT / "key_value_split"
WORK = original.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
OUT = REPORT / "outcome.json"
GPU = 3
ARMS = {"K1V1": (0,0), "K4V4": (1,1), "K4V1": (1,0), "K1V4": (0,1)}


def freeze():
    if LOCK.exists():
        return PRIOR.pinned(LOCK)
    source = PRIOR.pinned(original.LOCK)
    old = PRIOR.pinned(original.RESULT)
    previous = PRIOR.freeze()
    cases = {q["id"]:q for q in PRIOR.pinned(original.archive.LOCK)["cases"]}
    if source["ids"]!=[q["id"] for q in old["rows"]]:
        raise ValueError("Previous source cohort changed")
    layout = {}
    for record in previous["calibration"]:
        rows = record["rows"]
        for lane,q in enumerate(rows):
            key = q["id"]
            if key not in source["ids"]:
                continue
            if key in layout or len(rows)!=4 or q["kind"]=="filler" or q["input_ids"]!=cases[key]["input_ids"]:
                raise ValueError(f"The archived B4 batch/lane changed for {key}")
            layout[key] = {"lane":lane,"rows":[{"id":x["id"],"input_ids":x["input_ids"]} for x in rows]}
    if set(layout)!=set(source["ids"]):
        raise ValueError("Missing archived B4 prefill layout")
    source_tape = original.WORK/"tapes.json"
    verify(source_tape,old["raw_sha256"])
    deps = (Path(__file__),Path(original.__file__),original.LOCK,original.RESULT,source_tape,PRIOR.LOCK,
            original.archive.LOCK,original.native.VERIFIED,original.native.REPORT/f"{original.native.ROLE}.json")
    protocol = {"pins":{str(x):sha(x) for x in deps},"gpu":GPU,"source_gpu":source["gpu"],"ids":source["ids"],"layout":layout,
                "arms":ARMS,"continuation_cap":previous["cap"],"first_token":"Native B1 prefill argmax, unchanged in every arm",
                "scope":"Same model, three already-revealed geometry-divergent prompts, same original B4 lane and left padding, "
                        "same B1 native greedy continuation and exact position/cache length. Include an independently native B1 trajectory "
                        "and original same-card full B4 K/V seeded reference. Change either source tensor alone at every matching layer. "
                        "Do not open a new program evaluation, modify weights or fine-tune anything."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,protocol)
    return protocol


def source_layout(net,one,four,width1,width4):
    a,b = one.past_key_values,four.past_key_values
    layer_types = net.config.layer_types
    if len(a.layers)!=len(b.layers) or len(a.layers)!=len(net.model.layers) or len(a.layers)!=len(layer_types):
        raise ValueError("The cached batch geometries do not have the same model layer sequence")
    for i,(la,lb) in enumerate(zip(a.layers,b.layers,strict=True)):
        if (type(la)!=type(lb) or a.get_seq_length(i)!=width1 or b.get_seq_length(i)!=width4
            or la.keys.shape[0]!=1 or lb.keys.shape[0]!=4 or la.values.shape!=la.keys.shape or lb.values.shape!=lb.keys.shape
            or la.keys.shape[1]!=lb.keys.shape[1] or la.keys.shape[-1]!=lb.keys.shape[-1]
            or net.model.layers[i].self_attn.attention_type!=layer_types[i]):
            raise ValueError(f"Layer identity, logical positions, or tensor layout changed at layer {i}")
    return [{"layer":i,"attention_type":layer_types[i],"native_cache_type":type(x).__name__}
            for i,x in enumerate(a.layers)]


def hybrid_cache(net,layout,layers,choice,length):
    keys,values = choice
    result = []
    for i,(a,b) in enumerate(zip(layers[keys],layers[values],strict=True)):
        key,value = a[0],b[1]
        if (key.shape!=value.shape or key.shape[-2]!=length or key.shape[0]!=1 or key.dtype!=torch.bfloat16
            or value.dtype!=torch.bfloat16 or key.device!=value.device):
            raise ValueError(f"Invalid hybrid shape at layer {i}")
        result.append((key.clone(memory_format=torch.contiguous_format),value.clone(memory_format=torch.contiguous_format)))
    check = DynamicCache(ddp_cache_data=result,config=net.config)
    for i,entry in enumerate(layout):
        cache_layer = check.layers[i]
        if check.get_seq_length(i)!=length or cache_layer.keys.shape!=result[i][0].shape or cache_layer.values.shape!=result[i][1].shape:
            raise ValueError(f"Reconstructed cache geometry changed at layer {i}")
        entry.setdefault("reconstructed_cache_type",type(cache_layer).__name__)
        if type(cache_layer).__name__!=entry["reconstructed_cache_type"]:
            raise ValueError(f"A hybrid changed native cache layer classes at layer {i}")
    return result


def emission(row):
    out = list(row["tokens"])
    if row["terminal"] is not None:
        out.append(row["terminal"])
    return out


@torch.inference_mode()
def measure(device):
    protocol = freeze()
    if OUT.exists():
        return PRIOR.pinned(OUT)
    previous = PRIOR.freeze()
    net,tok = PRIOR.model(previous|{"models":original.archive.existing_models(previous)},original.native.ROLE,device)
    cases = {q["id"]:q for q in PRIOR.pinned(original.archive.LOCK)["cases"]}
    old = PRIOR.pinned(original.RESULT)
    earlier = {x["id"]:x for x in PRIOR.READ(original.WORK/"tapes.json")["tapes"]}
    rows,raw = [],[]
    for key in protocol["ids"]:
        case = cases[key]
        registration = protocol["layout"][key]
        ids = case["input_ids"]
        lane = registration["lane"]
        batches = [x["input_ids"] for x in registration["rows"]]
        if lane not in range(4) or len(batches)!=4 or batches[lane]!=ids:
            raise ValueError(f"Invalid preserved B4 lane for {key}")
        native = PRIOR.OLD.generate(net,tok,[case],previous|{"batch":1})[0]
        with PRIOR.OLD.olmo_layer_rope(net):
            b1,w1 = original.prefill(net,previous,[ids])
            b4,w4 = original.prefill(net,previous,batches)
            layout = source_layout(net,b1,b4,w1,w4)
            length = len(ids)
            first = int(b1.sequences[0,w1])
            four_first = int(b4.sequences[lane,w4])
            if w1!=length or w4!=max(map(len,batches)) or not emission(native) or emission(native)[0]!=first:
                raise ValueError(f"The first unforced same-device B1 action did not match the seeded action for {key}")
            own = original.logical_suffix(b1.past_key_values,0,length)
            mixed = original.logical_suffix(b4.past_key_values,lane,length)
            del b1,b4
            tapes = {}
            for arm,choice in ARMS.items():
                values = hybrid_cache(net,layout,(own,mixed),choice,length)
                path = original.continue_native_b1(net,tok,previous,case,first,values)
                if not emission(path) or emission(path)[0]!=first:
                    raise ValueError(f"The fixed B1 initial token changed at {key}/{arm}")
                tapes[arm] = path
        previously_observed = earlier[key]
        original_gpu_strict = {"native":previously_observed["native_b1"]["strict"],"K4V4":previously_observed["seeded_cross"]["strict"]}
        result = {"id":key,"logical_prompt_length":length,"B4_padded_width":w4,"B4_lane":lane,"layer_layout":layout,
                  "fixed_B1_first":first,"B4_first_reference":four_first,
                  "same_native_replay":emission(tapes["K1V1"])==emission(native),"native_strict":native["strict"],
                  "prior_gpu_strict":original_gpu_strict,
                  "K4V4_exact_against_prior_gpu_full":emission(tapes["K4V4"])==emission(previously_observed["seeded_cross"]),
                  "branches":{arm:{"strict":path["strict"],"termination":path["finish"],"suffix_tokens":len(emission(path)),
                           "full_prefix_matching_same_gpu_native":PRIOR.OLD.oracle.common_prefix(emission(path),emission(native)),
                           "full_prefix_matching_same_gpu_full_copy":PRIOR.OLD.oracle.common_prefix(emission(path),emission(tapes["K4V4"]))}
                           for arm,path in tapes.items()}}
        rows.append(result)
        raw.append({"id":key,"native_B1":native,"branches":tapes})
        print({k:v for k,v in result.items() if k!="layer_layout"},flush=True)
    tape_file = WORK/"hybrid_tapes.json"
    write_json(tape_file,{"gpu":GPU,"tapes":raw})
    output = {"pins":{str(LOCK):sha(LOCK)},"gpu":GPU,"original_gpu":old["gpu"],"raw_sha256":sha(tape_file),"rows":rows,
              "same_gpu_exact_native_controls":sum(x["same_native_replay"] for x in rows),
              "strict_by_arm":{arm:sum(x["branches"][arm]["strict"] for x in rows) for arm in ARMS},
              "same_gpu_strict_native":sum(x["native_strict"] for x in rows)}
    write_json(OUT,output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","measure"))
    args = parser.parse_args()
    if args.mode=="freeze":
        freeze()
        return
    with PRIOR.gpu_lease(GPU) as device:
        output = measure(device)
    print(output["strict_by_arm"],output["same_gpu_exact_native_controls"],flush=True)


if __name__ == "__main__":
    main()
