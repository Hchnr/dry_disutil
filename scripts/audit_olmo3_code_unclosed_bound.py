"""Bound whether closing an already emitted program could fix an archived cap."""

from pathlib import Path

from tokenizers import Tokenizer

from scripts import audit_olmo3_code_stop_frontier as scan
from scripts.ifeval_run import sha, write_json


LOCK, OUT = (scan.REPORT / name for name in ("unclosed_protocol.json", "unclosed_outcome.json"))


def freeze():
    if LOCK.exists():
        return scan.prior.pinned(LOCK)
    parent = scan.freeze()
    plan = {"pins":{str(path):sha(path) for path in (Path(__file__),scan.LOCK)},
            "scope":"For every historical source path at the fixed generation cap, require a real Python fence open "
                    "in the post-thought response and no fence close. Consider every actual token prefix ending "
                    "on a complete code line or immediately before the next newline. Scoring the original emitted "
                    "program with a synthetic closure only bounds semantic completeness. It is never a native "
                    "completion, successful intervention, or token-cost reduction."}
    write_json(LOCK,plan)
    return parent


def run():
    if OUT.exists():
        return scan.prior.pinned(OUT)
    freeze()
    plan = scan.freeze()
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    rows = []
    for source in plan["sources"]:
        lookup = {case["id"]:case for b in plan["cohorts"][source["cohort"]] for case in b["cases"]
                  if case["id"] in b["screen"]}
        for record in scan.prior.READ(source["raw"])[source["rows_key"]]:
            if record["id"] not in lookup or record["finish"]=="eos":
                continue
            tokens = record["tokens"]
            rendered = tokenizer.decode(tokens,skip_special_tokens=False)
            marker = "</think>"
            last = rendered.rfind(marker)
            offset = 0 if last<0 else last+len(marker)
            opened = scan.OPEN.match(rendered[offset:])
            if not opened or scan.first_standalone_fence(rendered):
                continue
            start = opened.end()+offset
            seen, checked = set(), []
            before = ""
            for i in range(1,len(tokens)+1):
                after = tokenizer.decode(tokens[:i],skip_special_tokens=False)
                possibilities = []
                if after.endswith("\n"):
                    possibilities.append((i,after))
                if after[len(before):].startswith("\n"):
                    possibilities.append((i-1,before))
                if i==len(tokens):
                    possibilities.append((i,after))
                for n,prefix in possibilities:
                    code = prefix[start:].strip()
                    if not code or code in seen:
                        continue
                    seen.add(code)
                    valid, verdict = scan.source_score(lookup[record["id"]],code)
                    checked.append({"offset":n,"executable_pass":valid,"verdict":verdict})
                before = after
            rows.append({"id":record["id"],"role":source["role"],"cohort":source["cohort"],"shape":source["shape"],
                         "actual_cap_tokens":len(tokens),"prefixes":checked})
            print(rows[-1]["id"],source["role"],len(checked),sum(r["executable_pass"] for r in checked),flush=True)
    data = {"pins":{str(LOCK):sha(LOCK)},"rows":rows}
    write_json(OUT,data)
    return data


if __name__=="__main__":
    run()
