"""Compare four physical heads on shared native compact pre-fork states."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import audit_olmo31_projected_earlier_arithmetic_forks as forks
from scripts import eval_olmo31_hard_transport_fifth as transport
from scripts.ifeval_run import sha, verify, write_json


REPORT = transport.fit.REPORT / "retrospective_fork_edges"
WORK = transport.fit.WORK / "retrospective_fork_edges"
LOCK = REPORT / "protocol.json"
KEY, MODEL = "lm_head.weight", "model.safetensors"
ROLES = ("original","projected","hard","margin")
READ = forks.READ


def paired_controls(packs):
    selections, uses = {}, Counter()
    for bank,packets in packs.items():
        for packet in packets:
            key = f"{bank}_{packet['group']}_{packet['start']:02d}"
            selected = []
            a = packet["original"][forks.PARENT]
            b = packet["original"][forks.PROJECTED]
            for point in sorted(packet["forks"],key=lambda x:(-x["step"],x["lane"])):
                step, lane = point["step"],point["lane"]
                real = a[packet["cases"][lane]["id"]]
                choices = []
                for control, r in enumerate(packet["cases"]):
                    old,new = a[r["id"]],b[r["id"]]
                    if old["strict"] and new["strict"] and step<len(old["tokens"]) and (
                            old["tokens"],old["finish"]) == (new["tokens"],new["finish"]):
                        choices.append((uses[key,control],abs(len(old["tokens"])-len(real["tokens"])),control))
                if not choices:
                    raise ValueError("A fixed fork lacks a matched same-position strict unchanged control")
                control = min(choices)[-1]
                uses[key,control] += 1
                selected.append({"step":step,"loss_lane":lane,"control_lane":control})
            selections[key] = selected
    return selections, len(uses)


def register():
    source, packets = forks.load()
    control = transport.locked()
    physical_root = forks.published.fit.REPORT / forks.published.fit.ROLE
    projected_receipt = physical_root / "checkpoints.json"
    projected_audit = physical_root / "physical_audit.json"
    projected = READ(projected_receipt)
    audit = READ(projected_audit)
    verify(forks.published.fit.LOCK,projected["protocol_sha256"])
    verify(forks.published.fit.LOCK,audit["protocol_sha256"])
    if audit["matched_full_pre_overlay_head_sha256"] != control["parent_full_head_sha256"]:
        raise ValueError("The projected parent LM-head identity differs from the registered transport parent")
    specs, pinned = {}, {}
    for bank in source["models_and_geometry"].values():
        a,b = bank["models"][forks.PARENT],bank["models"][forks.PROJECTED]
        if specs and (a != specs["original"] or b != specs["projected"]):
            raise ValueError("Earlier arithmetic packets used different physical bodies")
        specs.update(original=a,projected=b)
    if (specs["original"] != control["parent"]
            or specs["projected"] != transport.native.model_record(projected["models"][forks.PROJECTED])
            or specs["projected"]["shards"] != {MODEL:audit["model_sha256"]}):
        raise ValueError("The four-head diagnostic is not on the same compact parent and released projection")
    for arm,target in (("hard",transport.HARD),("margin",transport.MARGIN)):
        specs[arm], evidence = transport.physical_model(control,target,verify_shards=False)
        pinned.update(evidence)
    sources = (Path(__file__),forks.LOCK,forks.CASES,forks.REPORT/"result.json",transport.LOCK,
               projected_receipt,projected_audit,Path(forks.__file__),Path(transport.__file__),
               Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_fixed_shape_decode.py"))
    pinned.update({str(s):sha(s) for s in sources})
    result = READ(forks.REPORT/"result.json")
    verify(forks.LOCK,result["protocol_sha256"])
    for path,digest in result["packet_receipts"].items():
        verify(path,digest)
    pinned.update(result["packet_receipts"])
    pairs, n_controls = paired_controls(packets)
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    private = WORK/"pairs.json"
    with (WORK/"freeze.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if private.exists():
            if private.stat().st_mode & 0o777 != 0o600 or READ(private) != pairs:
                raise ValueError("Fixed pairs differ from the original matched rows")
        else:
            private.write_text(json.dumps(pairs,indent=2)+"\n")
            private.chmod(0o600)
        plan = {"pins":pinned,"models":specs,"pairs_sha256":sha(private),
                "registered_output_support":[r["row"] for r in audit["exact_changed_rows"]],
                "lost_states":sum(map(len,pairs.values())),"distinct_control_lanes":n_controls,
                "match_rule":"Same frozen eight-lane packet and same generated-token offset; the control is strict "
                             "under parent and projection and has identical full generated IDs and stop. "
                             "Process deepest loss positions first; prefer an unused eligible control, "
                             "then closest parent generated length, then lower physical lane.",
                "comparison":"Use actual BF16 full-vocabulary scores on the same parent activation for each head. "
                             "For loss events use the archived projected winning rival; for controls use "
                             "the parent full-vocabulary runner-up. Decompose each pair margin by FP64 dot "
                             "products of the physically stored weight difference and BF16 hidden state.",
                "scope":"Retrospective diagnostic on the previously published six earlier arithmetic losses "
                        "and their fixed unchanged packet controls. No fitted rank rule, no candidate selection, "
                        "no new held-out cases, labels, or training."}
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("Retrospective scoring design changed after its freeze")
        if not LOCK.exists():
            write_json(LOCK,plan)
    print("frozen",sha(LOCK),"matched states",plan["lost_states"],"distinct controls",n_controls,flush=True)


def locked():
    plan = READ(LOCK)
    for path,digest in plan["pins"].items():
        verify(path,digest)
    private = WORK/"pairs.json"
    verify(private,plan["pairs_sha256"])
    return plan,READ(private)


def data_for(packet,bank):
    values = {}
    for arm in ("original_parent","native_noop"):
        path = forks.REPORT / f"{bank}_{packet['group']}_{packet['start']:02d}_{arm}.json"
        proof = READ(path)
        verify(forks.LOCK,proof["protocol_sha256"])
        verify(proof["raw"],proof["raw_sha256"])
        values[arm] = READ(proof["raw"])
    return values


def score_pair(heads, scores, state, lane, winner, rival):
    h = state[lane].double()
    # Convert before subtraction: subtracting two BF16 values can otherwise round the contrast.
    original = heads["original"][winner].double() - heads["original"][rival].double()
    first = float(h @ original)
    measurements = {}
    for role in ROLES:
        native = scores[role][lane].float()
        new = heads[role][winner].double() - heads[role][rival].double()
        ideal = float(h @ new)
        delta = new-original
        best_other = float(torch.cat((native[:winner],native[winner+1:])).max())
        rounded = float(native[winner]-native[rival])
        measurements[role] = {
            "keeps_parent_winner":int(native.argmax()) == winner,
            "parent_winner_rank_with_tie_break":int((native>native[winner]).sum()+(native[:winner]==native[winner]).sum())+1,
            "parent_winner_signed_full_vocab_gap":float(native[winner])-best_other,
            "pair_margin_bf16":rounded,"pair_margin_fp64":ideal,
            "margin_shift_fp64":float(h @ delta),"rounding_residual":rounded-ideal,
            "pair_update_cosine_with_hidden":float((h @ delta)/(h.norm()*delta.norm())) if delta.norm() else 0.,
        }
        if abs(ideal-first-measurements[role]["margin_shift_fp64"])>1e-10:
            raise ValueError("FP64 displacement did not reproduce the exact same-state margin shift")
    return measurements


def packet_audit(net,layout,packet,events,heads,bank):
    cases = packet["cases"]
    n, b = len(cases),layout["batch"]
    shape = layout["shapes"][packet["group"]]
    prompts = [r["input_ids"] for r in cases]
    old = [packet["original"][forks.PARENT][r["id"]] for r in cases]
    chosen = {t:[e for e in events if e["step"]==t] for t in {e["step"] for e in events}}
    prior = data_for(packet,bank)
    support = {(p["lane"],p["step"]):p for p in packet["forks"]}
    captured, records = [], []
    with decoder_layer_rope(), net.lm_head.register_forward_pre_hook(lambda _,args:captured.append(args[0])):
        dec = forks.new_decoder(net,layout,shape)
        graph_head = captured[-1].reshape(b,-1)
        captured.clear()
        logits = dec.prefill(prompts,list(range(n)))
        if min(chosen) <= 0:
            raise ValueError("This exact native replay was frozen for post-prefill fork states")
        rows_seen = 0
        for step in range(max(chosen)+1):
            baseline_winner = logits.argmax(-1).tolist()
            moves,positions = [0]*b,[0]*b
            for i,r in enumerate(old):
                seq = r["tokens"]
                if step < len(seq):
                    if baseline_winner[i] != seq[step]:
                        raise ValueError("Parent native B8 did not match the archived greedy token")
                    moves[i],positions[i] = seq[step],len(prompts[i])+step
                    rows_seen += 1
                elif step == len(seq) and r["finish"]=="eos" and baseline_winner[i] not in layout["stops"]:
                    raise ValueError("An archived native EOS did not replay before the comparison window")
            if step in chosen:
                score = {role:F.linear(graph_head,heads[role]) for role in ROLES}
                if graph_head.dtype!=torch.bfloat16 or not score["original"][:n].equal(logits):
                    raise ValueError("Same B8 shape did not reproduce the entire original native vocabulary logits")
                for event in chosen[step]:
                    for kind,lane in (("loss",event["loss_lane"]),("control",event["control_lane"])):
                        winner = baseline_winner[lane]
                        point = support.get((lane,step))
                        if kind == "loss":
                            rival = point["projected"]
                            if point["parent"]!=winner or int(score["projected"][lane].argmax())!=rival:
                                raise ValueError("Physical projected BF16 readout did not reproduce the archived fork")
                        else:
                            without = score["original"][lane].clone()
                            without[winner] = -torch.inf
                            rival = int(without.argmax())
                            if int(score["projected"][lane].argmax()) != winner:
                                raise ValueError("Matched unchanged projected control does not replay")
                        values = score_pair(heads,score,graph_head,lane,winner,rival)
                        if kind == "loss":
                            for arm,role in (("original_parent","original"),("native_noop","projected")):
                                previous = prior[arm][lane]["action"]["parent_minus_projected_margin"]
                                if previous != values[role]["pair_margin_bf16"]:
                                    raise ValueError("Same-state BF16 pair margin differs from the archived native gap")
                        records.append({"kind":kind,"bank":bank,"roles":values})
            if step<max(chosen):
                dec.step(moves,positions)
                logits = dec.decode_logits[:n]
    return records,rows_seen


def describe(values):
    x = torch.tensor(values,dtype=torch.float64)
    return {"min":float(x.min()),"median":float(x.quantile(.5)),"max":float(x.max())}


@torch.inference_mode()
def run():
    plan,pairs = locked()
    previous,packets = forks.load()
    device = torch.device("cuda:6")
    paths = {role:Path(spec["path"])/MODEL for role,spec in plan["models"].items()}
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda role:verify(paths[role],plan["models"][role]["shards"][MODEL]),ROLES))
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    lease = forks.math.native.official.linear.WORK.parent / "cuda6.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        net = load_variable(paths["original"].parent,device)
        if sum(x.numel() for x in net.parameters()) != plan["models"]["original"]["parameters"]:
            raise ValueError("The original native compact parameter inventory changed")
        heads = {"original":net.lm_head.weight}
        for role in ROLES[1:]:
            with safe_open(paths[role],framework="pt",device="cpu") as f:
                heads[role] = f.get_tensor(KEY).to(device)
            if heads[role].shape != heads["original"].shape or heads[role].dtype != torch.bfloat16:
                raise ValueError("An alternate physical LM head has a different loaded native layout")
        row_ids = torch.tensor(plan["registered_output_support"],device=device)
        old_sparse = heads["original"][row_ids].double()
        changes = {k:heads[k][row_ids].double()-old_sparse for k in ROLES[1:]}
        z = changes["projected"]
        geometry = {k:{"nonzero_coefficients":int((v!=0).sum()),"frobenius":float(v.norm()),
                       "correction_from_projected_frobenius":float((v-z).norm()),
                       "cosine_to_projected":float((v*z).sum()/(v.norm()*z.norm()))}
                    for k,v in changes.items()}
        records,native_tokens = [],0
        for bank,grouped in packets.items():
            for packet in grouped:
                key = f"{bank}_{packet['group']}_{packet['start']:02d}"
                rows, count = packet_audit(net,previous["models_and_geometry"][bank],packet,pairs[key],heads,bank)
                records.extend(rows)
                native_tokens += count
                print(bank,packet["group"],"verified states",len(rows),"all-lane parent tokens",count,flush=True)
    categories = {}
    for group in ("loss","control"):
        observations = [r for r in records if r["kind"]==group]
        by_role = {}
        for role in ROLES:
            m = [r["roles"][role] for r in observations]
            by_role[role] = {
                "keeps_parent_winner":sum(o["keeps_parent_winner"] for o in m),
                "exact_bf16_pair_ties":sum(o["pair_margin_bf16"]==0 for o in m),
                "exact_bf16_full_vocab_ties":sum(o["parent_winner_signed_full_vocab_gap"]==0 for o in m),
                "pair_order_sign_changes_due_to_bf16_rounding":sum((o["pair_margin_bf16"]>0)-(o["pair_margin_bf16"]<0)
                                                                    != (o["pair_margin_fp64"]>0)-(o["pair_margin_fp64"]<0)
                                                                    for o in m),
                **{key:describe([o[key] for o in m]) for key in (
                    "pair_margin_bf16","pair_margin_fp64","margin_shift_fp64","rounding_residual",
                    "pair_update_cosine_with_hidden","parent_winner_signed_full_vocab_gap",
                    "parent_winner_rank_with_tie_break")},
            }
        categories[group] = {"states":len(observations),"readouts":by_role,
                             "correction_from_projected_pair_margin_fp64":{role:describe([
                                 r["roles"][role]["pair_margin_fp64"]-r["roles"]["projected"]["pair_margin_fp64"]
                                 for r in observations]) for role in ("hard","margin")}}
    if any(x["states"]!=plan["lost_states"] for x in categories.values()):
        raise ValueError("Retrospective matched state count changed")
    out = {"protocol_sha256":sha(LOCK),"checked_full_parent_vocabulary_equal_states":len(records),
           "checked_original_parent_generated_tokens_all_lanes":native_tokens,
           "controls_unique_packet_lanes":plan["distinct_control_lanes"],
           "checked_against_archived_parent_and_projection_pair_scores":plan["lost_states"],
           "readout_update_geometry":geometry,"matched_aggregates":categories}
    write_json(REPORT/"result.json",out)
    print("result",sha(REPORT/"result.json"),{k:{r:v["keeps_parent_winner"] for r,v in s["readouts"].items()}
                                               for k,s in categories.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    if parser.parse_args().stage=="freeze":
        register()
    else:
        run()
