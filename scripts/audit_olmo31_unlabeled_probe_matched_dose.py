"""Score matched physical-dose BF16 controls on the existing unlabeled probe tape."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path

from safetensors import safe_open
import torch

from scripts import fit_olmo31_unlabeled_readout_probes as fitted
from scripts.ifeval_run import sha, verify, write_json


REPORT, WORK = fitted.REPORT / "matched_dose", fitted.WORK / "matched_dose"
LOCK = REPORT / "protocol.json"
PROBES, SEED, READ = fitted.probes, fitted.SEED, fitted.READ
EXPOSURE, SMALL = fitted.ROLES
SCALED_SMALL, SCALED_EXPOSURE = "small_gap_at_exposure_dose", "exposure_at_small_gap_dose"
SOLVER = fitted.SOLVER
KEY = "lm_head.weight"


def source_info():
    protocol = READ(PROBES.LOCK)
    verify(PROBES.ROWS,protocol["prompts_sha256"])
    original = READ(fitted.LOCK)
    for path,digest in (protocol["pins"] | original["pins"]).items():
        verify(path,digest)
    captures = {}
    for body,view in PROBES.DEVICES:
        name = f"{body}_{view}"
        path = fitted.REPORT/f"{name}.json"
        proof = READ(path)
        verify(PROBES.LOCK,proof["protocol_sha256"])
        verify(proof["bundle"],proof["bundle_sha256"])
        if (proof["body"],proof["view"])!=(body,view):
            raise ValueError("The source tape body or wording changed")
        captures[name] = {"receipt":str(path),"sha256":sha(path),"bundle":proof["bundle"],
                          "bundle_sha256":proof["bundle_sha256"]}
    return protocol, original, captures


def freeze():
    source, original, tapes = source_info()
    pins = (Path(__file__),PROBES.LOCK,PROBES.ROWS,fitted.LOCK,SEED,Path(fitted.__file__),
            Path(fitted.previous.__file__),Path(SOLVER.__file__),Path(SOLVER.long.__file__))
    plan = {"pins":{str(p):sha(p) for p in pins},"tapes":tapes,"support":source["support"],
            "source_models":source["sources"],"audit_questions":source["audit_questions"],
            "fit_questions":source["fit_questions"],"native_b8":source["batch"],
            "near_limit":original["near_limit"],"half_gap_fraction":original["margin_fraction"],
            "heads":["seed",EXPOSURE,SMALL,SCALED_SMALL,SCALED_EXPOSURE],
            "matched_controls":{SCALED_SMALL:{"direction":SMALL,"physical_dose_target":EXPOSURE},
                                SCALED_EXPOSURE:{"direction":EXPOSURE,"physical_dose_target":SMALL}},
            "dose_rule":"A single nonnegative multiplier on the physical BF16 fitted-minus-seed direction. "
                        "Round the full row block back to BF16, then measure absolute FP64 L2 to the same seed. "
                        "Expand an initial [0,1] scale bracket by powers of two as necessary, bisect forty " 
                        "times, and choose the smaller L2 residual among the two boundary points. Resolve equal "
                        "residuals in favor of the smaller boundary scale. No tape or activation enters scaling.",
            "scope":"Fixed teacher-free arithmetic probe states only. Same native B8 original competition, "
                    "the frozen mutable rows and best immutable rival, the original positive gap mask and "
                    "half-gap threshold. The six held audit questions are assessed in both bodies and both "
                    "wordings. Fit partition counts are diagnostic. No answer labels, free generation, or exports."}
    if plan["native_b8"] != 8 or plan["audit_questions"] != 6 or len(plan["tapes"]) != 4:
        raise ValueError("Unexpected native probe geometry")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("Frozen fit-independent dose protocol changed")
        if not LOCK.exists():
            write_json(LOCK,plan)
    print("frozen",LOCK,sha(LOCK),flush=True)


def load():
    plan = READ(LOCK)
    for path,digest in plan["pins"].items():
        verify(path,digest)
    for tape in plan["tapes"].values():
        verify(tape["receipt"],tape["sha256"])
        verify(tape["bundle"],tape["bundle_sha256"])
    return plan


def tensor_from_receipt(proof, ids):
    verify(proof["weights"],proof["weights_sha256"])
    with safe_open(proof["weights"],framework="pt",device="cpu") as f:
        if not f.get_tensor("row_ids").equal(ids):
            raise ValueError("A physical row block does not match the fixed mutable support")
        weights = f.get_tensor("rows")
    if weights.dtype!=torch.bfloat16 or not torch.isfinite(weights).all():
        raise ValueError("Expected finite physical BF16 mutable rows")
    return weights


def curve(seed, fitted_rows, target_norm):
    base = seed.double()
    direction = fitted_rows.double()-base
    if float(direction.norm()) <= 0 or target_norm <= 0:
        raise ValueError("A zero correction cannot serve as the equal-dose direction or target")

    def evaluate(scale):
        rows = (base+scale*direction).bfloat16()
        return float((rows.double()-base).norm()),rows

    low,high = 0.,1.
    while evaluate(high)[0] < target_norm:
        high *= 2.
    for _ in range(40):
        middle = (low+high)/2.
        if evaluate(middle)[0] < target_norm:
            low = middle
        else:
            high = middle
    residual,scale,actual,weights = min(
        ((abs(norm-target_norm),s,norm,rows) for s,(norm,rows) in ((t,evaluate(t)) for t in (low,high))),
        key=lambda r:(r[0],r[1]))
    written = weights.double()-base
    return weights,{"scale":scale,"actual_l2":actual,"target_l2":target_norm,
                    "signed_relative_error":(actual-target_norm)/target_norm,
                    "absolute_relative_error":residual/target_norm,
                    "bracket_scales":[low,high],"bracket_l2":[evaluate(low)[0],evaluate(high)[0]],
                    "cosine_with_physical_source_direction":float((written*direction).sum()/(written.norm()*direction.norm())),
                    "nonzero_bf16_coefficients":int((weights!=seed).sum()),
                    "in_memory_bf16_sha256":sha256(weights.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()}


def fitted_heads(plan):
    ids = torch.tensor(plan["support"],dtype=torch.int64)
    seed_proof = READ(SEED)
    if seed_proof["admitted"] is not True:
        raise ValueError("The original margin seed must be the admitted physical row block")
    seed = tensor_from_receipt(seed_proof,ids)
    weights, receipts, provenance, norm = {"seed":seed},{},{},{}
    for role in fitted.ROLES:
        path = fitted.REPORT/f"{role}.json"
        proof = READ(path)
        verify(fitted.LOCK,proof["protocol_sha256"])
        if proof["role"] != role or proof["support"] != plan["support"]:
            raise ValueError("A fitted result belongs to an unexpected direction or support")
        for name,tape in plan["tapes"].items():
            verify(tape["receipt"],proof["capture_sha256"][name])
        end = proof["trials"][-1]
        if any(end[z]!=0 for z in ("code_unmet","historical_winner_unmet","new_winner_unmet","pair_unmet")):
            raise ValueError("Both frozen equal-budget numerical fits must have converged")
        weights[role] = tensor_from_receipt(proof,ids)
        norm[role] = float((weights[role].double()-seed.double()).norm())
        receipts[role] = proof
        provenance[str(path)] = sha(path)
        provenance[proof["weights"]] = proof["weights_sha256"]
    actual_counts = [{k:v["pairs"] for k,v in receipts[role]["selection"].items()} for role in fitted.ROLES]
    if actual_counts[0] != actual_counts[1] or norm[EXPOSURE] <= norm[SMALL]:
        raise ValueError("These artifacts do not implement the registered equal-budget two-dose comparison")
    dose = {}
    for label,d in plan["matched_controls"].items():
        weights[label],dose[label] = curve(seed,weights[d["direction"]],norm[d["physical_dose_target"]])
    return ids,weights,receipts,provenance,norm,dose,actual_counts[0]


def tally_tape(body,view,plan,weights,head,device,rows,prompt_registry):
    name = f"{body}_{view}"
    tape = plan["tapes"][name]
    proof = READ(tape["receipt"])
    spans = sorted(proof["spans"],key=lambda x:x["offset"])
    expected = {r["id"]:r["part"] for r in prompt_registry[view]}
    if ({span["id"]:span["part"] for span in spans}!=expected or len(spans)!=len(expected) or
            Counter(x["part"] for x in spans)!={"fit":plan["fit_questions"],"audit":plan["audit_questions"]}):
        raise ValueError("Untouched audit questions do not match the sealed cohort in this tape")
    with safe_open(tape["bundle"],framework="pt",device="cpu") as f:
        if f.metadata()!={"protocol_sha256":sha(PROBES.LOCK),"body":body,"view":view}:
            raise ValueError("Hidden-state tape does not identify its native B8 capture")
        hidden,native = (f.get_tensor(k).to(device) for k in ("hidden","native"))
    cursor = 0
    parts = []
    for s in spans:
        if s["offset"]!=cursor or s["length"]<=0:
            raise ValueError("A probe span changed original tape offsets")
        cursor += s["length"]
        parts.extend([s["part"]=="audit"]*s["length"])
    if cursor!=len(hidden) or len(native)!=cursor or hidden.dtype!=torch.bfloat16:
        raise ValueError("Native hidden tape size or physical dtype changed")
    part = torch.tensor(parts,device=device,dtype=torch.bool)
    native_winner = native[:,-4].long()
    base,ids = SOLVER.full_competition(hidden,head,rows)
    fitted.previous.verify_tape(base,ids,native)
    at = ids.eq(native_winner[:,None]).int().argmax(1)
    floor = fitted.previous.math_pairs(base,ids,at,len(rows),plan["near_limit"],plan["half_gap_fraction"])
    eligible = torch.isfinite(floor)
    original = head[rows].clone()
    failures, flips = {},{}
    for role,weight in weights.items():
        head[rows] = weight.to(device)
        score = SOLVER.shared_scores(hidden,head,rows,base)
        margin = score.gather(1,at[:,None])-score
        failures[role] = floor > margin
        flips[role] = SOLVER.winner_positions(score,ids)!=native_winner
    head[rows] = original
    totals = {}
    for label,keep in (("fit",~part),("audit",part)):
        reduced = {"paths":sum(s["part"]==label for s in spans),"states":int(keep.sum()),
                   "eligible_pairs":int(eligible[keep].sum()),
                   "roles":{}}
        for role in weights:
            bad,flip = failures[role][keep],flips[role][keep]
            seed_bad,seed_flip = failures["seed"][keep],flips["seed"][keep]
            reduced["roles"][role] = {
                "native_top1_flips":int(flip.sum()),"half_gap_failures":int(bad.sum()),
                "states_with_half_gap_failure":int(bad.any(1).sum()),
                "seed_flips_restored":int((seed_flip & ~flip).sum()),
                "new_flips_vs_seed":int((~seed_flip & flip).sum()),
                "seed_failed_pairs_restored":int((seed_bad & ~bad).sum()),
                "new_failed_pairs_vs_seed":int((~seed_bad & bad).sum()),
            }
        totals[label] = reduced
    return totals


@torch.inference_mode()
def run():
    plan = load()
    torch.set_num_threads(4)
    ids,weights,original_receipts,pins,norm,dose,selection = fitted_heads(plan)
    compact = plan["source_models"]["compact"]
    larger = plan["source_models"]["larger"]
    file = Path(compact["path"])/"model.safetensors"
    larger_file = Path(larger["path"])/"model.safetensors"
    for artifact,spec in ((file,compact),(larger_file,larger)):
        verify(artifact,spec["shards"][artifact.name])
    with safe_open(file,framework="pt",device="cpu") as f, safe_open(larger_file,framework="pt",device="cpu") as g:
        original = f.get_tensor(KEY)
        if original.dtype!=torch.bfloat16 or not original.equal(g.get_tensor(KEY)):
            raise ValueError("The native compact body variants do not have identical original physical heads")
        original_norm = float(original[ids].double().norm())
        for role in fitted.ROLES:
            archived = original_receipts[role]["trials"][-1]["relative_correction"]
            if abs(norm[role]/original_norm-archived)>1e-12:
                raise ValueError("The saved fitted native correction differs from its frozen measured dose")
        lease = PROBES.previous.capture.public.public_math.evaluation.native.official.linear.WORK.parent/"cuda6.lease"
        with lease.open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            device = torch.device("cuda:6")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            head,rows = original.to(device),ids.to(device)
            prompts = READ(PROBES.ROWS)
            by_capture = {}
            for body,view in PROBES.DEVICES:
                name = f"{body}_{view}"
                by_capture[name] = tally_tape(body,view,plan,weights,head,device,rows,prompts)
                print(name,"verified native states",by_capture[name]["audit"]["states"],flush=True)
    aggregate = {}
    for part in ("fit","audit"):
        sources = [v[part] for v in by_capture.values()]
        combined = {k:sum(v[k] for v in sources) for k in ("paths","states","eligible_pairs")}
        combined["roles"] = {r:{key:sum(v["roles"][r][key] for v in sources)
                                for key in sources[0]["roles"][r]} for r in weights}
        aggregate[part] = combined
        for role in fitted.ROLES:
            archived = original_receipts[role]["probe_audit"][part]
            checks = [combined["states"],combined["eligible_pairs"],combined["roles"]["seed"]["half_gap_failures"],
                      combined["roles"][role]["half_gap_failures"],combined["roles"]["seed"]["native_top1_flips"],
                      combined["roles"][role]["native_top1_flips"],combined["paths"]]
            if checks != [archived[key] for key in ("states","pairs","seed_half_gap_unmet","learned_half_gap_unmet",
                                                    "seed_top_changed","learned_top_changed","paths")]:
                raise ValueError("Original seed or fitted-head scores do not exactly reproduce their independent receipts")
    out = {"protocol_sha256":sha(LOCK),"fit_artifact_sha256":pins,"numerical_fit_admission":{
               role:proof["admitted"] for role,proof in original_receipts.items()},
           "equal_selected_pairs_by_capture":selection,"original_selected_rows_l2":original_norm,
           "original_correction_l2":norm,"original_relative_correction":{
               role:value/original_norm for role,value in norm.items()},"matches":dose,
           "by_capture":by_capture,"aggregate":aggregate}
    result = REPORT/"result.json"
    write_json(result,out)
    print(result,sha(result),aggregate["audit"],dose,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run"))
    if cli.parse_args().stage=="freeze":
        freeze()
    else:
        run()
