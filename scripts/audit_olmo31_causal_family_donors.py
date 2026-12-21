"""Check whether full donors solve non-transferable rewritten family instances."""

import argparse
from pathlib import Path

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_causal_decision_transfer as study

LOCK = study.REPORT / "full_donor_diagnostic_protocol.json"


def freeze():
    if LOCK.exists():
        z = study.trial.read(LOCK)
        for path, digest in z["pins"].items():
            study.io.verify(Path(path), digest)
        return z
    family = study.freeze()
    previous = study.trial.read(study.WORK / "pre_intervention.json")
    failed = [q["id"] for q in family["stimuli"]["code"] if not previous["rows"]["code"][q["id"]]["primary"]]
    roles = {q["proposal_role"] for q in family["stimuli"]["code"] if q["id"] in failed}
    z = {
        "pins": {str(f): study.io.sha(f) for f in (Path(__file__), study.LOCK,
                                                   study.WORK / "pre_intervention.json", study.REPORT / "results.json")},
        "failed_before_any_intervention": failed, "donors_registered_at_failed_families": sorted(roles),
        "scope": (
            "Secondary same-family read-only control. Run each full donor associated with failed perturbed code "
            "cases on all 12 fixed code variants. Audit whether its preferred token at a prelocked comparable "
            "phase is actually in the receiving native top4. Do not change or add a causal endpoint."
        ),
    }
    study.io.write_json(LOCK, z)
    return z


@torch.inference_mode()
def run(device):
    audit = freeze()
    panel = study.freeze()
    anchor = study.previous.freeze()
    pre = study.trial.read(study.WORK / "pre_intervention.json")
    done = {}
    for role in audit["donors_registered_at_failed_families"]:
        model, tokenizer = study.native.load_model(anchor["models"][role], device)
        queue = panel["stimuli"]["code"]
        raw, _, _ = study.previous.trace(model, tokenizer, anchor, "code", queue)
        outcomes = {
            q["id"]: study.evaluate_text("code", q, raw[q["id"]]["text"], raw[q["id"]]["finish"])
            | {"finish": raw[q["id"]]["finish"], "length": len(raw[q["id"]]["tokens"])}
            for q in queue
        }
        diagnostic = {}
        with olmo_layer_rope(model):
            for q in queue:
                k = q["id"]
                if k not in audit["failed_before_any_intervention"] or q["proposal_role"] != role:
                    continue
                phases = pre["found_phases"]["code"][k]
                proof = []
                if phases:
                    steps = [int(j) for j in phases]
                    prompt = q["input_ids"]
                    seq = prompt + pre["rows"]["code"][k]["tokens"][:max(steps)]
                    indices = torch.tensor([len(prompt) - 1 + j for j in steps], device=device)
                    hidden = model.model(input_ids=torch.tensor([seq], device=device), use_cache=False).last_hidden_state[0]
                    logits = model.lm_head(hidden[indices]).float()
                    for i, step in enumerate(steps):
                        z = logits[i]
                        original = phases[str(step)]
                        receiver_winner = original["winner"]
                        t = int(z.argmax())
                        evidence = [
                            (word, float(z[word] - z[receiver_winner]))
                            for word in original["ids"] if word != receiver_winner
                        ]
                        proof.append({
                            "position_zero_based": step, "teacher_top1": t, "receiver_top1": receiver_winner,
                            "teacher_top1_in_receiver_top4": t in original["ids"],
                            "teacher_delta_over_receiver_choice": float(z[t] - z[receiver_winner]),
                            "teacher_margin_of_receiver_top4_alternatives": evidence,
                        })
                diagnostic[k] = proof
        done[role] = {"scores": outcomes, "failed_case_phase_diagnostics": diagnostic}
        path = study.WORK / f"full_{role}_family_raw.json"
        study.io.write_json(path, {"protocol_sha256": study.io.sha(LOCK), "rows": raw})
        done[role]["raw_sha256"] = study.io.sha(path)
        print("full teacher strict family scores", role, sum(q["primary"] for q in outcomes.values()), len(queue), flush=True)
    study.io.write_json(study.REPORT / "full_donor_diagnostic.json", {"protocol_sha256": study.io.sha(LOCK), "roles": done})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    freeze()
    print("same-family donor diagnostic frozen", study.io.sha(LOCK), flush=True)
    if args.action == "run":
        run(args.device)
