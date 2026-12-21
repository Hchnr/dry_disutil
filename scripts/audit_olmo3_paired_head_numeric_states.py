"""Measure a physical two-row difference on identical native arithmetic states."""

import argparse
import fcntl
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn.functional import linear

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_reciprocal_numeric_holdout as bench
from scripts.ifeval_run import sha, verify, write_json


OUT = bench.REPORT / "same_state_head_and_native_repeat.json"
ARCHIVE_GPU = 3


def first_difference(left, right):
    a = left["tokens"] + ([] if left["terminal"] is None else [left["terminal"]])
    b = right["tokens"] + ([] if right["terminal"] is None else [right["terminal"]])
    return next(((i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)


@torch.inference_mode()
def run(plan,device):
    q = bench.cases_on(plan,"holdout",ARCHIVE_GPU)[:bench.BATCH]
    base = bench.checked(plan,"baseline","holdout",ARCHIVE_GPU)[:len(q)]
    joint = bench.checked(plan,"joint","holdout",ARCHIVE_GPU)[:len(q)]
    net,tok = bench.open_model(plan,"baseline",device)
    candidate = bench.spec_for(plan,"joint")
    tensor_file = Path(candidate["path"])/"model.safetensors"
    verify(tensor_file,candidate["files"][tensor_file.name])
    ids = torch.tensor(candidate["changed_readout_rows"],device=device)
    target = net.lm_head.weight.detach().clone()
    with safe_open(tensor_file,framework="pt",device="cpu") as weights:
        layer = weights.get_slice("lm_head.weight")
        rows = torch.cat([layer[i:i+1,:] for i in ids.tolist()]).to(device)
    target.index_copy_(0,ids,rows)
    state_checks = []

    def compare(_layer, inputs, output):
        if inputs[0].shape[1] != 1 or output.shape[-1] != target.shape[0]:
            raise ValueError("Expected native last-position full-vocabulary output in the hook")
        alternate = linear(inputs[0],target).squeeze(1)
        logits = output.squeeze(1)
        same = logits == alternate
        same[:,ids] = True
        state_checks.append(torch.stack((logits.argmax(-1),alternate.argmax(-1),same.all(-1).long()),-1))

    with olmo_layer_rope(net):
        # First do the same-weight repeat without adding any extra GPU dispatch.
        same_card_reference = base if device.index == ARCHIVE_GPU else bench.run_batch(net,tok,q,device)
        repeat = bench.run_batch(net,tok,q,device)
        handle = net.lm_head.register_forward_hook(compare)
        try:
            controlled = bench.run_batch(net,tok,q,device)
        finally:
            handle.remove()
    compared = torch.stack(state_checks).cpu().tolist()
    cases = []
    for j,(before,after,reference,again,trace) in enumerate(zip(base,joint,same_card_reference,repeat,controlled,strict=True)):
        if len({x["id"] for x in (before,after,reference,again,trace)}) != 1:
            raise ValueError("Wrong comparison item alignment")
        sequence = trace["tokens"] + ([] if trace["terminal"] is None else [trace["terminal"]])
        trajectories = [stage[j] for stage in compared[:len(sequence)]]
        if len(trajectories) != len(sequence) or [s[0] for s in trajectories] != sequence:
            raise ValueError("The native selected IDs do not match the observed full-vocabulary state")
        first = next(((i,x,y) for i,(x,y,_) in enumerate(trajectories) if x!=y),None)
        cases.append({"id":before["id"],"strict":[r["strict"] for r in (before,after,reference,again,trace)],
                      "original_pair_first_difference":first_difference(before,after),
                      "baseline_AA_first_difference":first_difference(reference,again),
                      "baseline_instrumented_first_difference":first_difference(reference,trace),
                      "same_hidden_head_first_difference":first,"logit_checks":len(trajectories),
                      "unmodified_rows_equal_checks":sum(s[2] for s in trajectories),
                      "eos_with_hooks":trace["terminal"]})
    raw=bench.WORK/"same_state_head_native_replays.json"
    write_json(raw,{"same_card_reference":same_card_reference,"repeat":repeat,"with_paired_head_hook":controlled})
    summary={"scope":"First entire native GPU3 batch, selected by frozen order. The arithmetic holdout and all "
             "new observations are diagnostics only and never read into an intervention solver. Candidate head "
             "predictions use the exact same baseline hidden states until the first counterfactual divergence.",
             "gpu":device.index,"archived_paired_gpu":ARCHIVE_GPU,"raw_sha256":sha(raw),
             "holdout_protocol_sha256":sha(bench.LOCK),
             "baseline_raw_sha256":sha(bench.raw_path("baseline","holdout",ARCHIVE_GPU)),
             "joint_raw_sha256":sha(bench.raw_path("joint","holdout",ARCHIVE_GPU)),"cases":cases}
    write_json(OUT,summary)
    print({"n":len(cases),"changed_rows":ids.tolist(),
           **{key:sum(x[key] is not None for x in cases) for key in ("baseline_AA_first_difference",
               "baseline_instrumented_first_difference","same_hidden_head_first_difference")},
           "matched_untouched_states":sum(x["unmodified_rows_equal_checks"] for x in cases),
           "total_states":sum(x["logit_checks"] for x in cases)},flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,choices=(1,2,3,4),default=ARCHIVE_GPU)
    gpu=cli.parse_args().gpu
    plan=bench.freeze()
    registration=bench.REPORT/"same_state_head_protocol.json"
    locked={"gpu":gpu,"source_protocol_sha256":sha(bench.LOCK),"source_code_sha256":sha(__file__),
            "source_card":ARCHIVE_GPU,"condition":"Exact first complete native batch before fit outcomes, two same-card "
                        "unchanged executions and one instrumented execution with both physical heads on identical hidden states.",
            "case_ids":[q["id"] for q in bench.cases_on(plan,"holdout",ARCHIVE_GPU)[:bench.BATCH]]}
    if registration.exists():
        if bench.read(registration)!=locked:
            raise ValueError("Supplemental native diagnostic registration changed")
    else:
        write_json(registration,locked)
    with (bench.WORK.parents[3]/f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device=torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        run(plan,device)
