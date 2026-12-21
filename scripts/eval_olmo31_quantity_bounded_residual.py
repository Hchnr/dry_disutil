"""Verify a bounded-RMS static writeback after standard checkpoint reload."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_quantity_answer_boundary as framing
from scripts import eval_olmo31_quantity_retrieval_query as compare
from scripts import fit_olmo31_quantity_bounded_residual as fit
from scripts import fit_olmo31_quantity_retrieval_query as qfit
from scripts import olmo31_quantity_retrieval_cases as design
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT
LOCK = REPORT / "cold_protocol.json"
READ = design.previous.data.read


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for k,v in p["pins"].items():
            verify(Path(k),v)
        return p
    outer = design.freeze()
    case_paths = [REPORT / f"{role}_candidate.json" for role in fit.KEYS]
    physics = READ(fit.RESULTS)
    verify(fit.LOCK, physics["protocol_sha256"])
    models = outer["models"]
    for role,path in zip(fit.KEYS, case_paths, strict=True):
        ref = READ(path)
        verify(fit.RESULTS,ref["physical_sha256"])
        models[role] = ref["model"]
    framing.freeze()
    refs = (Path(__file__), fit.LOCK, fit.RESULTS, design.LOCK, framing.LOCK, *case_paths)
    plan = {"pins": {str(q):sha(q) for q in refs}, "models": models, "batch": outer["batch"],
            "cap": outer["cap"], "stops": outer["stops"],
            "scope": "Cold-reload original 7B tensor architecture with one standard FFN down projection changed. "
                     "Check filed first-token source counts again, then run the raw source, raw independent "
                     "two-digit prompts and the frozen investigator Solution wrapper without a token override "
                     "or suffix changed. Both physical controls are compared at the recorded Frobenius dose. "
                     "The initial full number is a separate output-content metric from true-EOS strict pass."}
    write_json(LOCK,plan)
    return plan


@torch.inference_mode()
def run(role, gpu):
    plan = freeze()
    desired = ["source","held","solution"]
    todo = [k for k in desired if not (REPORT / f"{role}_{k}_cold.json").exists()]
    check = REPORT / f"{role}_cold_source_geometry.json"
    if not todo and check.exists():
        return
    native = design.previous.BASE.models
    source_lock = design.freeze()
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net,tok = native.open_role(plan,role,device)
        if not check.exists():
            geometry = qfit.dense_probe(net, plan, design.load_cases(source_lock, "source"))
            counts = {"base_wins": sum(q["role"] in design.BASE_ROLE and q["first_correct"] for q in geometry),
                      "net_wins": sum(q["role"] == "net" and q["first_correct"] for q in geometry)}
            original = READ(fit.RESULTS)["physical"][role]
            if any(original[k] != val for k,val in counts.items()):
                raise ValueError(f"Physical Q/FFN slot did not reproduce under cold reload: {counts} != {original}")
            write_json(check,{"role":role,"slots":counts,"geometry":geometry,"protocol_sha256":sha(LOCK)})
        for stage in todo:
            if stage == "solution":
                ref, outcomes = framing.CASES, []
                items = READ(ref)
                with olmo_layer_rope(net):
                    for at in range(0,len(items),plan["batch"]):
                        group = items[at:at+plan["batch"]]
                        native_rows = design.previous.TRIAL.run_batch(net,tok,group,plan)
                        outcomes.extend(compare.single_record(q,r) for q,r in zip(group,native_rows,strict=True))
            else:
                outcomes,ref = compare.synth(net,tok,plan,stage)
            result = {"pins":{str(q):sha(q) for q in (LOCK, ref)}, "role":role, "panel":stage, "rows":outcomes,
                      "correct":sum(q["correct"] for q in outcomes), "strict":sum(q["strict"] for q in outcomes)}
            write_json(REPORT / f"{role}_{stage}_cold.json",result)
            print(role,stage,len(outcomes),result["correct"],result["strict"],flush=True)


def initial_counts(tok, rows):
    by_role = {}
    for mode in design.previous.QUERIES:
        numbers = []
        for r in rows:
            hit = framing.FIRST_NUMBER.match(tok.decode(r["tokens"], skip_special_tokens=False))
            if r["role"] == mode and hit and int(hit.group(1)) == int(r["gold"]):
                numbers.append(r["id"])
        by_role[mode] = numbers
    return by_role


def summarize():
    p = freeze()
    main_ref = Path(p["models"]["fixed_masked"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(main_ref))
    output, pins = {}, {str(LOCK):sha(LOCK),str(main_ref):sha(main_ref)}
    for stage in ("source","held","solution"):
        base_path = (framing.REPORT / "fixed_masked_solution.json" if stage == "solution" else
                     design.REPORT / f"fixed_masked_{stage}_cold.json")
        if not base_path.exists():
            continue
        native = READ(base_path)["rows"]
        pins[str(base_path)] = sha(base_path)
        arms = {}
        for key in fit.KEYS:
            d = REPORT / f"{key}_{stage}_cold.json"
            if d.exists():
                data = READ(d)
                verify(LOCK,data["pins"][str(LOCK)])
                arms[key] = data["rows"]
                pins[str(d)] = sha(d)
        output[stage] = {"cases":len(native), "summaries":{arm:compare.count_group(rows)
                         for arm, rows in ({"fixed_masked":native} | arms).items()},
                         "initial_numbers":{arm:initial_counts(tok,rows)
                         for arm, rows in ({"fixed_masked":native} | arms).items()},
                         "pairing":{key: compare.paired_delta(native,rows) for key,rows in arms.items()}}
    write_json(REPORT / "paired.json",{"pins":pins,"panels":output})
    for part,info in output.items():
        print(part,info["summaries"], {k:{m:len(v) for m,v in pair.items()}
              for k,pair in info["initial_numbers"].items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","report"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    parser.add_argument("--role",choices=fit.KEYS)
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="report":
        summarize()
    else:
        if args.gpu is None or args.role is None:
            parser.error("run requires arm and GPU")
        run(args.role,args.gpu)
