"""Test an actual donor recheck action on a fixed wrong-arithmetic history."""

import argparse
import fcntl
import re
from pathlib import Path

import torch

from scripts import audit_olmo31_arithmetic_operation_fork as arithmetic
from scripts import eval_olmo31_arithmetic_final_quantity_canonical as canonical
from scripts import eval_olmo31_numeric_body_recheck as prior
from scripts import olmo31_recheck_action_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = arithmetic.REPORT.with_name("native_recheck_action")
WORK = arithmetic.WORK.with_name(REPORT.name)
LOCK, CASES, MATCH = REPORT / "protocol.json", WORK / "cases.json", REPORT / "matched.json"
READ, PRIVATE = arithmetic.READ, arithmetic.PRIVATE
NATIVE, GROUP = arithmetic.handoff, arithmetic.GROUP
ANCHOR, DONOR = prior.ANCHOR, prior.DONOR
ROLES = (ANCHOR, DONOR)
LOCI = {
    "numeric-body/archive/0": ("But the question is about the assigned tray", "assigned"),
    "numeric-body/archive/1": ("The question is asking for the total number of seats", "total"),
}
FORM = re.compile(r"^(?P<pad>\s*)(?P<word>[A-Za-z][A-Za-z'-]+)(?P<tail>[,.?!:]*)$")
MAX_DELTA = .75
TOP = 64


def token_class(tok, ident):
    found = FORM.fullmatch(tok.decode([ident], skip_special_tokens=False))
    if found is None:
        return None
    return found["pad"], found["word"][0].isupper(), found["tail"]


def action_at(chars, tokens, tok):
    k = arithmetic.cut_for(tok, tokens, chars+1) - 1
    prefix = tok.decode(tokens[:k], skip_special_tokens=False)
    decoded = tok.decode(tokens, skip_special_tokens=False)
    if k < 1 or len(prefix) > chars or decoded[len(prefix):chars].strip():
        raise ValueError("The semantic onset is not at a native single-token boundary")
    action = tokens[k]
    if token_class(tok, action) is None:
        raise ValueError("The actual recheck action is not a lexical token")
    return k


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        verify(CASES, p["cases_sha256"])
        for f,h in p["pins"].items():
            verify(f,h)
        return p
    original = prior.freeze()
    both = original["models"]
    tok = prior.tokenizer(both[DONOR])
    other = prior.tokenizer(both[ANCHOR])
    archive = READ(prior.CASES)["archive"]
    actual = prior.load(original, DONOR, "history", "archive", "all")
    records = {q["id"]: q for q in archive}
    old = []
    for pair, (phrase, scope) in LOCI.items():
        wrong, peer = (records[f"{pair}/{j}"] for j in range(2))
        source = actual[wrong["id"]]
        if not source["strict"]:
            raise ValueError("The archived source must naturally complete the target recheck")
        tokens = source["tokens"]
        text = tok.decode(tokens, skip_special_tokens=False)
        k0 = len(wrong["draft_tokens"])
        start = text.find(phrase, len(tok.decode(tokens[:k0], skip_special_tokens=False)))
        if start < 0:
            raise ValueError("The archived role wording did not reproduce")
        math = arithmetic.semantic(text, wrong)["equations"]
        if len(math) < 2 or math[0]["sign"] == wrong["sign"]:
            raise ValueError("The supplied real history must contain a verifiable opposite-scope equation")
        target = next(m for m in math[1:] if m["sign"] == wrong["sign"] and m["true_equality"])
        for name, chars in (("turn", start), ("scope", start+phrase.index(scope))):
            pos = action_at(chars, tokens, tok)
            fixed = tokens[:pos]
            action = tokens[pos]
            if not k0 < pos or chars >= target["start"]:
                raise ValueError("A donor cue must precede the first correct recalculation and follow the wrong equation")
            if action in original["stops"] or any(tok.id_to_token(t)!=other.id_to_token(t) for t in (*fixed, action)):
                raise ValueError("Donor history uses incompatible vocabulary coordinates")
            for j,q in enumerate((wrong,peer)):
                entry = f"recheck-action/{pair.rsplit('/',1)[-1]}/{name}"
                old.append(q | {"id": f"{entry}/{j}", "peer": f"{entry}/{1-j}", "pair": entry,
                                "locus": name, "history": fixed, "code_action": action,
                                "scope_wrong": j == 0, "witness": phrase, "original_draft_tokens": k0})
    cases = {"archive": old}
    prior_tokens = {tuple(q["input_ids"]) for s in READ(arithmetic.CASES).values() for q in s}
    prior_tokens.update(tuple(q["input_ids"]) for s in READ(prior.CASES).values() for q in s)
    for split in ("dev", "confirm"):
        rows = list(author.rows(split))
        for q in rows:
            q["prompt"] = canonical.TEMPLATE.format(q["question"])
            ids = tok.encode(q["prompt"], add_special_tokens=False).ids
            if ids != other.encode(q["prompt"], add_special_tokens=False).ids or tuple(ids) in prior_tokens:
                raise ValueError("New independent question unexpectedly reused an original prompt")
            if NATIVE.probe.safety.outside_scope(q["question"]):
                raise ValueError("Only ordinary arithmetic may enter the sealed question book")
            q["input_ids"] = ids
            prior_tokens.add(tuple(ids))
        cases[split] = sorted(rows, key=lambda q: (NATIVE.order("native-recheck-action/" + q["pair"]), q["id"]))
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    PRIVATE(CASES, cases)
    paths = (Path(__file__), Path(author.__file__), Path(prior.__file__), Path(arithmetic.__file__),
             Path(NATIVE.__file__), prior.LOCK, prior.CASES, canonical.LOCK,
             prior.REPORT / "code_history_archive_all.json", Path("src/drydistill/olmo_prefix_splice.py"),
             Path("src/drydistill/olmo_fixed_shape_decode.py"))
    p = {k: original[k] for k in ("models", "parameters", "batch", "stops", "archive_limits")}
    p.update(pins={str(f): sha(f) for f in paths}, cases_sha256=sha(CASES),
             counts={split: len(q) for split,q in cases.items()}, maximum_logit_distance=MAX_DELTA,
             scope="The two old observed repairs are diagnostic. Fix the first recheck and early scope-word "
                   "positions from the recorded freely emitted Code histories, before their verified recalculation. "
                   "Repeat both old question targets with the same prefix, using original BF16 physical B8. An "
                   "eligible source action must still be the Code full-vocabulary argmax on the real same history "
                   "and different from Math's own current action. No number, punctuation-only target, or EOS.",
             opposite="Copy only the one real Code action, the recipient's A/A self token, or one nonidentical lexical "
                      "foil from the recipient top 64. Prefer the alternate target's own Code action where valid. "
                      "Match regex surface class, case, separating whitespace and punctuation, and require within "
                      "0.75 logit of the source action under the same actual recipient history. All further "
                      "generation is native. Unmatched cases can be reported diagnostically, not promoted.",
             gate="An eligible aligned intervention must produce a true target equation followed by a single "
                  "unambiguous exact final answer and native EOS, with neutral/dose and self paths failing. "
                  "Both genuinely correct native opposites must retain their exact correctness under the same "
                  "intervention before extrapolating. Two observed archive families can justify additional "
                  "author discovery and a fresh reserved confirmation, not a static fit by themselves. "
                  "The archived data do not enter a static writer." )
    write_json(LOCK,p)
    print(sha(LOCK), p["counts"], [(q["id"],len(q["history"]),tok.decode([q["code_action"]])) for q in old], flush=True)
    return p


def record(p, role, run, data=None, bound=None):
    ref, raw = REPORT / f"{role}_{run}.json", WORK / f"{role}_{run}.json"
    if data is not None:
        PRIVATE(raw, data)
        payload = {"protocol": sha(LOCK), "model": p["models"][role], "path": str(raw), "sha256": sha(raw)}
        if bound:
            payload["bound"] = {"path": str(bound), "sha256": sha(bound)}
        write_json(ref, payload)
        return data
    seal = READ(ref)
    verify(LOCK, seal["protocol"])
    verify(seal["path"], seal["sha256"])
    if main := seal.get("bound"):
        verify(main["path"], main["sha256"])
    if seal["model"] != p["models"][role]:
        raise ValueError("Native physical checkpoint identity changed")
    return READ(seal["path"])


class NativeFork(prior.CertifiedDraft):
    native_head = None
    site_top = None
    requested_margin = None

    def __init__(self, prefix, candidate=None, desired=None):
        super().__init__(forced_tokens=tuple(prefix))
        self.action = candidate
        self.desired = desired

    def choice(self, winner, logits):
        if len(self.emitted) != len(self.forced_tokens):
            return super().choice(winner, logits)
        self.native_head = winner
        peak = logits[winner].float()
        vals, ids = logits.topk(TOP)
        self.site_top = dict(zip(ids.tolist(), (vals.float()-peak).tolist(), strict=True))
        self.requested_margin = float(logits[self.desired].float()-peak)
        if self.action is None:
            return super().choice(winner, logits)
        self.emitted.append(self.action)
        self.applied.append(self.action)
        return self.action


def run_probe(p, role, gpu):
    rows = READ(CASES)["archive"]
    dev = torch.device(f"cuda:{gpu}")
    model,tok = NATIVE.open_model(role,dev,p)
    NATIVE.check_tokenizer(tok,rows)
    profiles = {q["id"]: NativeFork(q["history"], desired=q["code_action"]) for q in rows}
    raw = NATIVE.generation(model, tok, GROUP, rows, p, profiles)
    for q in rows:
        key = q["id"]
        r = raw[key]
        obs = profiles[key]
        i = len(q["history"])
        if r["tokens"][:i] != q["history"] or r["applied"] != q["history"] or obs.native_head is None:
            raise ValueError("The native diagnostic did not emit the registered frozen prefix")
        r.update(actual_next=obs.native_head, top64=obs.site_top, donor_token_margin=obs.requested_margin)
    record(p,role,"probe",raw)


def choose(p):
    if MATCH.exists():
        j=READ(MATCH)
        verify(LOCK,j["protocol"])
        for f,h in j["pins"].items():
            verify(f,h)
        return j
    rows = READ(CASES)["archive"]
    a,c = (record(p,role,"probe") for role in ROLES)
    tok = prior.tokenizer(p["models"][ANCHOR])
    selected = {}
    for q in rows:
        key, partner, source = q["id"], q["peer"], q["code_action"]
        mine, code = a[key],c[key]
        rule=token_class(tok,source)
        need=float(mine["donor_token_margin"])
        options = [
            (abs(need-gap), -gap, int(t)) for t,gap in mine["top64"].items()
            if int(t) not in {*p["stops"], source, mine["actual_next"]} and token_class(tok,int(t)) == rule
            and abs(need-gap) <= p["maximum_logit_distance"]
        ]
        peer = c[partner]["actual_next"]
        # A computed natural alternate target action is stronger evidence than an unrelated tied foil.
        match = next((x for x in options if x[-1] == peer), min(options,default=None))
        aligned = code["actual_next"] == source
        changes = mine["actual_next"] != source
        selected[key] = {"archive_source_repeated": aligned, "donor_changes_recipient": changes,
                         "current": mine["actual_next"], "donor": source, "donor_margin": need,
                         "foil": None if match is None else match[-1], "foil_margin": None if match is None else -match[1],
                         "foil_same_history_other_code_action": bool(match and match[-1] == peer),
                         "recheck_baseline_strict": mine["strict"]}
    proof = {"protocol": sha(LOCK), "pins": {str(f): sha(f) for f in (
        REPORT/"anchor_probe.json",REPORT/"code_probe.json")},
        "selection": selected}
    write_json(MATCH,proof)
    print([(q["id"], selected[q["id"]]["archive_source_repeated"],selected[q["id"]]["donor_changes_recipient"],
            tok.decode([selected[q["id"]]["current"]]),selected[q["id"]]["donor_margin"],
            None if selected[q["id"]]["foil"] is None else tok.decode([selected[q["id"]]["foil"]])) for q in rows], flush=True)
    return proof


def selected_actions(p):
    match = choose(p)["selection"]
    rows = READ(CASES)["archive"]
    origins = {q["pair"]: q["id"] for q in rows if q["scope_wrong"]}
    actions={}
    for q in rows:
        original=match[origins[q["pair"]]]
        here=match[q["id"]]
        if not original["archive_source_repeated"] or not original["donor_changes_recipient"]:
            continue
        actions[q["id"]] = {"donor":original["donor"],"self":here["current"]}
        if here["foil"] is not None:
            actions[q["id"]]["foil"]=here["foil"]
    return actions


def run_actions(p,gpu):
    actions=selected_actions(p)
    if not actions:
        record(p,ANCHOR,"actions",{},MATCH)
        return
    rows=READ(CASES)["archive"]
    model,tok=NATIVE.open_model(ANCHOR,torch.device(f"cuda:{gpu}"),p)
    NATIVE.check_tokenizer(tok,rows)
    result={}
    for arm in ("donor","self","foil"):
        restored={}
        for q in rows:
            key=q["id"]
            item=actions.get(key,{})
            restored[key]=NativeFork(q["history"],item.get(arm),q["code_action"])
        compiled=NATIVE.generation(model,tok,GROUP,rows,p,restored)
        result[arm]={}
        for q in rows:
            key=q["id"]
            if arm not in actions.get(key,{}):
                continue
            outcome=compiled[key]
            common=q["history"]+[actions[key][arm]]
            if outcome["applied"]!=common or outcome["tokens"][:len(common)]!=common:
                raise ValueError("Expected one actually emitted lexical intervention at the original fork")
            outcome["intervened_token"]=actions[key][arm]
            result[arm][key]=outcome
        print("actual intervention",arm,len(result[arm]),flush=True)
    record(p,ANCHOR,"actions",result,MATCH)


def evaluate(q, raw, tok):
    outcome=arithmetic.scored(q,raw,tok)
    cut=len(tok.decode(q["history"],skip_special_tokens=False))
    equalities=[eq for eq in outcome["equations"] if eq["op_start"] >= cut]
    correct=next((eq["text"] for eq in equalities if eq["true_equality"] and eq["sign"]==q["sign"]),None)
    return {"strict":outcome["strict"],"strict_single_terminal_eos":outcome["strict_unambiguous"],
            "eos":outcome["eos"],"answer":outcome["explicit_answer"],
            "first_free_equation":equalities[0]["text"] if equalities else None,
            "correct_free_equation":correct,
            "strict_recomputed": bool(correct and outcome["strict_unambiguous"]),
            "length":len(raw["tokens"])-len(q["history"])}


def summarize(p):
    rows=READ(CASES)["archive"]
    match=choose(p)
    a,c=(record(p,role,"probe") for role in ROLES)
    tok=prior.tokenizer(p["models"][ANCHOR])
    interventions=record(p,ANCHOR,"actions")
    stats={}
    verified=[]
    for q in rows:
        key=q["id"]
        seen={arm:evaluate(q,new[key],tok) for arm,new in interventions.items() if key in new}
        original=evaluate(q,a[key],tok)
        donor=evaluate(q,c[key],tok)
        exact="self" in seen and (interventions["self"][key]["tokens"],interventions["self"][key]["finish"])==(
            a[key]["tokens"],a[key]["finish"])
        if "self" in seen and not exact:
            raise ValueError("Forcing the native self action changed an exact calibrated source trajectory")
        peer=str(q["peer"])
        mirror=a[peer]["strict"] and peer in interventions.get("donor",{}) and interventions["donor"][peer]["strict"]
        success=(q["scope_wrong"] and exact and {"donor","foil","self"}<=seen.keys()
                 and seen["donor"]["strict_recomputed"] and not seen["foil"]["strict_recomputed"]
                 and not seen["self"]["strict_recomputed"] and mirror)
        if success:
            verified.append(q["pair"])
        stats[key]={"locus":q["locus"],"original_family":q["family"],"scope_wrong":q["scope_wrong"],
                    "selected":match["selection"][key],"history_tokens":len(q["history"]),
                    "scope_correct_mirror_protected":bool(mirror),"actual_anchor_unchanged_with_self":exact,
                    "native_anchor":original,"native_code":donor,"arms":seen,
                    "strict_controlled_repair":success}
    families={q["family"] for q in rows if q["pair"] in verified}
    result={"protocol":sha(LOCK),"matched":sha(MATCH),"verified_sources":verified,
            "family_count":len(families),"qualifies_new_discovery":len(families)>=2,"rows":stats}
    write_json(REPORT/"archive_result.json",result)
    print("qualified",verified,"role-private source retention",[
        (key,v["native_anchor"]["strict_recomputed"],v["native_code"]["strict_recomputed"],
         {k:x["strict_recomputed"] for k,x in v["arms"].items()}) for key,v in stats.items()],flush=True)


if __name__=="__main__":
    app=argparse.ArgumentParser(description=__doc__)
    app.add_argument("stage",choices=("freeze","probe","choose","actions","summarize"))
    app.add_argument("--role",choices=ROLES)
    app.add_argument("--gpu",type=int,choices=(0,1))
    opt=app.parse_args()
    plan=freeze()
    if opt.stage=="choose":
        choose(plan)
    elif opt.stage=="summarize":
        summarize(plan)
    elif opt.stage in {"probe","actions"}:
        if opt.gpu is None:
            app.error("Use an authorized GPU")
        root=prior.row_study.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent
        with (root/f"cuda{opt.gpu}.lease").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            torch.cuda.set_device(opt.gpu)
            torch.backends.cuda.matmul.allow_tf32=False
            if opt.stage=="probe":
                run_probe(plan,opt.role,opt.gpu)
            else:
                run_actions(plan,opt.gpu)
