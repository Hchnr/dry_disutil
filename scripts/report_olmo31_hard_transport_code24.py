"""Pair the original Code24 hard and margin registrations without rewriting them."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_hard_transport_fifth as diagnostic
from scripts.ifeval_run import sha, verify, write_json


CODE = diagnostic.code
READ = diagnostic.READ
PARENT, HARD, MARGIN = diagnostic.PARENT, diagnostic.ROLE, f"{diagnostic.MARGIN}_compact"
FOLDER = diagnostic.REPORT / "code24"
COMPARISON_LOCK = FOLDER / "source_protocol.json"
PACKET_FIELDS = ("id", "correct", "finish", "tokens", "joint", "single_python_block")


def freeze():
    plan = diagnostic.locked()
    FOLDER.mkdir(exist_ok=True)
    provenance = {"original_code24_protocol_sha256":sha(CODE.LOCK),
                  "isolated_diagnostic_sha256":sha(diagnostic.LOCK),
                  "analysis_source_sha256":sha(Path(__file__)),
                  "roles":[PARENT,HARD,MARGIN],
                  "role_source":"original Code24 role registrations with exact admitted checkpoint identities",
                  "n_tasks":plan["panels"]["code24"]["underlying_tasks"],
                  "draws":plan["panels"]["code24"]["draws"],"seed":plan["panels"]["code24"]["seed"],
                  "wordings":plan["panels"]["code24"]["groups"]}
    if COMPARISON_LOCK.exists() and READ(COMPARISON_LOCK) != provenance:
        raise ValueError("The conventional Code24 pairing was already frozen")
    if not COMPARISON_LOCK.exists():
        write_json(COMPARISON_LOCK,provenance)
    print(COMPARISON_LOCK,sha(COMPARISON_LOCK),flush=True)
    return plan


def comparison():
    plan = freeze()
    original = READ(CODE.LOCK)
    models = {PARENT:plan["parent"],HARD:diagnostic.registered(plan)}
    models[MARGIN], pins = diagnostic.physical_model(plan,diagnostic.MARGIN,verify_shards=False)
    for role,arm in ((HARD,diagnostic.HARD),(MARGIN,diagnostic.MARGIN)):
        file = CODE.REPORT / role / "model.json"
        role_receipt = READ(file)
        receipt = diagnostic.fit.REPORT / arm / "checkpoints.json"
        verify(CODE.LOCK,role_receipt["protocol_sha256"])
        verify(receipt,role_receipt["external_sha256"])
        verify(role_receipt["external_receipt"],role_receipt["external_sha256"])
        if (role_receipt["external_key"] != role or role_receipt["model"] != models[role] or
                Path(role_receipt["external_receipt"]).resolve() != receipt.resolve()):
            raise ValueError("An original Code24 slot differs from the intended compact export")
        pins[str(file)] = sha(file)
    source_ids = diagnostic.io.project(CODE.ROWS,"with_entries(.value |= map(.id))")
    groups = original["groups"]
    ids = source_ids[groups[0]]
    if len(ids) != original["n_tasks"] or any(source_ids[g] != ids for g in groups):
        raise ValueError("The original Code24 cohort has changed packet order or wording pairing")
    board = {}
    with patch.multiple(CODE.previous,REPORT=CODE.REPORT,WORK=CODE.WORK,LOCK=CODE.LOCK,ROWS=CODE.ROWS):
        for arm in models:
            board[arm] = {}
            for group in groups:
                records = {}
                for start in range(0,len(ids),original["batch"]):
                    path,_ = CODE.previous.packet(arm,group,start)
                    rows = CODE.previous.read_packet({"models":models},arm,group,start,ids[start:start+original["batch"]])
                    records.update({x["id"]:{k:x[k] for k in PACKET_FIELDS} for x in rows})
                    pins[str(path)] = sha(path)
                board[arm][group] = records
    outcomes = {arm:np.array([[board[arm][g][i]["joint"] for i in ids] for g in groups],dtype=int) for arm in board}
    counts = {
        arm:{"strict":int(a.sum()),"both":int(a.all(0).sum()),
             "wordings":{g:{"strict":int(a[j].sum()),"execution":sum(x["correct"] for x in board[arm][g].values()),
                            "natural_eos":sum(x["finish"]=="eos" for x in board[arm][g].values()),
                            "single_python_block":sum(x["single_python_block"] for x in board[arm][g].values())}
                         for j,g in enumerate(groups)}}
        for arm,a in outcomes.items()
    }
    draws = np.random.default_rng(original["seed"]).integers(len(ids),size=(original["draws"],len(ids)))
    paired = {}
    for left,right in ((HARD,MARGIN),(HARD,PARENT),(MARGIN,PARENT)):
        diffs = outcomes[left]-outcomes[right]
        effect = 100*diffs.mean(0)
        both = 100*(outcomes[left].all(0).astype(int)-outcomes[right].all(0).astype(int))
        pairs = [(board[left][g][i],board[right][g][i]) for g in groups for i in ids]
        exact = [(x,y) for x,y in pairs if (x["tokens"],x["finish"])==(y["tokens"],y["finish"])]
        paired[f"{left}_minus_{right}"] = {
            "delta_pp":float(effect.mean()),"ci95_pp":np.quantile(effect[draws].mean(1),[.025,.975]).tolist(),
            "both_wordings_delta_pp":float(both.mean()),
            "both_wordings_ci95_pp":np.quantile(both[draws].mean(1),[.025,.975]).tolist(),
            "gains_by_wording":{g:int((diffs[j]>0).sum()) for j,g in enumerate(groups)},
            "losses_by_wording":{g:int((diffs[j]<0).sum()) for j,g in enumerate(groups)},
            "same_tokens_and_finish":len(exact),
            "execution_disagreement_on_identical_output":sum(x["correct"]!=y["correct"] for x,y in exact),
        }
    document = {"protocol_sha256":sha(COMPARISON_LOCK),"hard_registry_sha256":sha(diagnostic.REGISTRY),
                "counts":counts,"paired":paired,"verified_packets_and_registries":pins}
    path = FOLDER / "comparison.json"
    write_json(path,document)
    print(path,sha(path),counts,paired,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","compare"))
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        comparison()
