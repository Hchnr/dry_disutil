"""Score ended failed programs against the opposite independently authored order."""

from pathlib import Path

from tokenizers import Tokenizer

from drydistill import generation
from scripts import eval_olmo31_sorting_gate_rounding as evaluation
from scripts.ifeval_run import sha, write_json

original, fit, study = evaluation.original, evaluation.fit, evaluation.study
REPORT = evaluation.REPORT


def run():
    lock = original.freeze()
    cases = study.READ(Path(lock["prospective"]))
    family = {(q["family"], q["mode"]): q for q in cases}
    tasks = {q["id"]: q for q in cases}
    roles = (fit.ROLE, "fixed_masked", original.control.prior.fitted.previous.ROLE, "code31", "math31")
    specs = [REPORT / f"{role}_prospective.json" for role in roles]
    refs = [original.LOCK, Path(__file__), fit.OUT, *specs]
    records = {}
    for role, receipt in zip(roles, specs, strict=True):
        data = study.leases.pinned(receipt)["rows"]
        if role == fit.ROLE:
            model = study.leases.pinned(fit.OUT)["model"]
        else:
            model = original.plans(role)["models"][role]
        stops = set(study.freeze()["stops"])
        vocab = Path(model["path"]) / "tokenizer.json"
        refs.append(vocab)
        tok = Tokenizer.from_file(str(vocab))
        per_shape = {}
        for shape, rows in data.items():
            if [q["id"] for q in rows] != [q["id"] for q in cases]:
                raise ValueError("A stored generated program lost its original task identity")
            decisions = {}
            for row in rows:
                task = tasks[row["id"]]
                if row["strict"]:
                    decisions[row["id"]] = "correct_eos"
                elif row["correct"]:
                    decisions[row["id"]] = "correct_at_cap"
                elif not row["natural_eos"]:
                    decisions[row["id"]] = "incorrect_at_cap"
                else:
                    if row["tokens"][-1] not in stops:
                        raise ValueError("End marker missing from stored natural trajectory")
                    emitted = tok.decode(row["tokens"][:-1], skip_special_tokens=False)
                    opposite = "index" if task["mode"] == "visit" else "visit"
                    foil = family[(task["family"], opposite)]
                    matches_foil = generation.score(foil, emitted)["correct"]
                    decisions[row["id"]] = "inverse_order_eos" if matches_foil else "other_failure_eos"
            per_shape[shape] = decisions
        cells = ("correct_eos", "correct_at_cap", "inverse_order_eos", "incorrect_at_cap", "other_failure_eos")
        summary = {shape: {cell: sum(value == cell for value in labels.values()) for cell in cells}
                   for shape, labels in per_shape.items()}
        records[role] = {"counts": summary, "classification": per_shape}
        print(role, summary, flush=True)
    result = {"pins": {str(p): sha(p) for p in refs}, "records": records,
              "scope": "Retrospective classification only. Run the inverse order assertions on each failed "
                       "naturally stopped generated program without changing the prompt, text, or model."}
    write_json(REPORT / "prospective_error_order_audit.json", result)
    return result


if __name__ == "__main__":
    run()
