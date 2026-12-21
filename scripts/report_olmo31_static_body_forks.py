"""Describe where the independently evaluated static readout first alters generation."""

from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo31_static_body_holdout as hold
from scripts import fit_olmo31_sparse_body_transport as sparse
from scripts.ifeval_run import sha, verify, write_json


def divergence(a, b):
    first = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    if first is not None:
        return first
    return min(len(a),len(b)) if len(a)!=len(b) else None


def main():
    base,plan = hold.freeze()
    tok = Tokenizer.from_file(str(Path(base["models"]["math_forward"]["path"])/"tokenizer.json"))
    fitted = hold.phase.READ(sparse.RESULT)
    verify(sparse.LOCK,fitted["protocol_sha256"])
    changed = set(fitted["geometry"]["rows"])
    data, pins = {}, {}
    for role in ("math_forward","forward","reverse"):
        data[role] = {}
        for view in plan["views"]:
            receipt_path = hold.REPORT/f"{role}_{view}.json"
            receipt = hold.phase.READ(receipt_path)
            verify(hold.LOCK,receipt["protocol_sha256"])
            verify(receipt["raw"],receipt["sha256"])
            data[role][view] = {q["id"]:q for q in hold.phase.READ(receipt["raw"])}
            pins[str(receipt_path)] = sha(receipt_path)
    results = {}
    for role in ("forward","reverse"):
        results[role] = {}
        for view in plan["views"]:
            anchor, updated = data["math_forward"][view],data[role][view]
            if anchor.keys() != updated.keys():
                raise ValueError("Incomplete pairing for the first-divergence audit")
            table = {}
            for key,left in anchor.items():
                right = updated[key]
                a,b = left["tokens"],right["tokens"]
                pivot = divergence(a,b)
                fields = {"previous_joint":left["strict"] and left["strict_format"],
                          "new_joint":right["strict"] and right["strict_format"],
                          "previous_early_close":hold.phase.temporal.early_closure(tok,left),
                          "new_early_close":hold.phase.temporal.early_closure(tok,right),
                          "same_tokens_and_stop":a==b and left["finish"]==right["finish"],
                          "pivot":pivot}
                if pivot is not None:
                    x = a[pivot] if pivot < len(a) else None
                    y = b[pivot] if pivot < len(b) else None
                    fields["old_token"],fields["new_token"] = x,y
                    fields["edited_contender"] = bool({x,y}&changed)
                    prefix = tok.decode(a[:pivot],skip_special_tokens=False)
                    start = hold.phase.HEADER.match(prefix)
                    fields["before_complete_body"] = bool(start and
                        not hold.phase.CLOSING.search(prefix,start.end()) and
                        not hold.phase.has_function_body(prefix[start.end():]))
                table[key] = fields
            counts = {"first_divergences":sum(r["pivot"] is not None for r in table.values()),
                      "edited_contender":sum(r.get("edited_contender",False) for r in table.values()),
                      "pre_body":sum(r.get("before_complete_body",False) for r in table.values()),
                      "old_early_close":sum(r["previous_early_close"] for r in table.values()),
                      "new_early_close":sum(r["new_early_close"] for r in table.values()),
                      "joint_gain":sum(r["new_joint"] and not r["previous_joint"] for r in table.values()),
                      "joint_loss":sum(r["previous_joint"] and not r["new_joint"] for r in table.values())}
            results[role][view] = {"counts":counts,"per_case":table}
    write_json(hold.REPORT/"first_divergence.json",{"protocol_sha256":sha(hold.LOCK),"pins":pins,"results":results})
    print({r:{v:o["counts"] for v,o in by.items()} for r,by in results.items()},flush=True)


if __name__ == "__main__":
    main()
