"""Find single-branch causal teacher witnesses before a late-layer writeback."""

import argparse
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_guarded_coupled_ov_fresh as safety
from scripts import eval_olmo3_think_closed_code_prompt as exposed_code
from scripts.ifeval_run import sha, verify, write_json

BASE = safety.BASE
REPORT = BASE.REPORT / "causal_late_margin"
WORK = BASE.WORK / "causal_late_margin"
LOCK = REPORT / "development_protocol.json"
REVIEW = REPORT / "development_scope_review.json"
CASES = WORK / "development_cases.json"
DOMAINS = ("math", "code")
NOISE_MARGIN = 0.25
CANDIDATE_CAP = {"math": 2048, "code": 1536}
MAX_MATH_PROBES = 10
MAX_CODE_PROBES = 4


def stable(text):
    return hashlib.sha256(f"causal-late-margin-v1/{text}".encode()).digest()


def safe_item(row):
    marker = row.get("subject", "") + " " + row["id"]
    return "number_theory" not in marker and not safety.outside_scope(row["question"])


def paths_and_rows():
    history = safety.reserved
    original = fit_read(BASE.LOCK)
    reserved = fit_read(history.PRIVATE)
    closed = fit_read(exposed_code.LOCK)["rows"]
    alias = BASE.WORK / "weight_only_row_transport" / "anchor_alias_rows"
    arch = {
        ("reserved", "math"): (history.WORK / "admitted_candidate_math_sealed.json", history.WORK / "anchor_math_sealed.json"),
        ("reserved", "code"): (history.WORK / "admitted_candidate_code_sealed.json", history.WORK / "think_code_sealed.json"),
        ("exposed", "math"): (alias / "interpolate_75_math.json", BASE.WORK / "math31_shared_math.json"),
        ("exposed", "code"): (alias / "interpolate_75_code.json", BASE.WORK / "think_closed_code.json"),
    }
    return arch, {"reserved": reserved, "exposed": {"math": original["rows"]["math"], "code": closed}}


def fit_read(path):
    return BASE.read(Path(path))


def freeze():
    if LOCK.exists():
        p = fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(CASES, p["cases_sha256"])
        return p
    archives, cases = paths_and_rows()
    model_file = safety.historical.PARENT
    root_assets = fit_read(model_file)["model"]
    donor_info = fit_read(safety.reserved.LOCK)["models"]
    pos, held = {d: [] for d in DOMAINS}, {d: [] for d in DOMAINS}
    origin = {"reserved": {"math": "anchor", "code": "think"}, "exposed": {"math": "math31", "code": "think"}}
    for (cohort, domain), (parent, donor) in archives.items():
        a, b = ({r["id"]: r for r in fit_read(f)["rows"]} for f in (parent, donor))
        lookup = {r["id"]: r for r in cases[cohort][domain]}
        if set(a) != set(b) or set(a) != set(lookup):
            raise ValueError(f"Archive case inventory differs for {cohort}/{domain}")
        for i, candidate in a.items():
            example = lookup[i]
            if not safe_item(example):
                continue
            teacher = b[i]
            if candidate["strict"]:
                held[domain].append({"case": example, "source": cohort, "tokens": candidate["tokens"]})
                continue
            if not teacher["strict"]:
                continue
            pivot = next((j for j, (u, v) in enumerate(zip(candidate["tokens"], teacher["tokens"])) if u != v), None)
            if pivot is None or pivot > 192 or pivot + 3 > len(teacher["tokens"]):
                continue
            pos[domain].append({"case": example, "source": cohort, "teacher": origin[cohort][domain],
                                "pivot": pivot, "common": candidate["tokens"][:pivot],
                                "old_token": candidate["tokens"][pivot], "teacher_tokens": teacher["tokens"][pivot:pivot + 3]})
    private = {"probes": {}, "guards": {}}
    for domain in DOMAINS:
        ordered = sorted(pos[domain], key=lambda r: stable(r["case"]["id"]))
        private["probes"][domain] = ordered[:MAX_MATH_PROBES if domain == "math" else MAX_CODE_PROBES]
        private["guards"][domain] = sorted(held[domain], key=lambda r: stable(r["case"]["id"] + "guard"))[:4]
    if len(private["probes"]["math"]) < 4 or any(len(rows) != 4 for rows in private["guards"].values()):
        raise ValueError("Not enough ordinary archived teacher or guard paths")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    safety.reserved.write_private(CASES, private)
    files = [Path(__file__), model_file, BASE.LOCK, safety.reserved.LOCK, safety.reserved.PRIVATE, exposed_code.LOCK,
             Path(BASE.__file__), Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             *(f for entry in archives.values() for f in entry)]
    fit = {"pins": {str(f): sha(f) for f in files}, "cases_sha256": sha(CASES), "model": root_assets,
           "teachers": donor_info, "sizes": {g: {d: len(rows) for d, rows in entry.items()} for g, entry in private.items()},
           "stops": BASE.STOPS, "caps": CANDIDATE_CAP, "max_forced_actions": [1, 3],
           "target_margin": NOISE_MARGIN, "relative_body_dose_cap": .0015, "physical_scale_candidates": [.5, 1., 2.],
           "guard_starts": [8, 32, 96, 192],
           "source_scope": "Only old reserved 48+32 and initial exposed archives are development. No latest 64/56 "
                           "outputs used. Code witness, when present, comes from Think. Arithmetic witnesses come "
                           "from the verified math endpoint. Strict successful mixed paths give guards.",
           "admission": "Fix a native B1 shape and same case context for unedited and forced trials. A positive "
                        "witness requires that the old common prefix and old greedy choice actually reproduce, "
                        "the unaltered mixed remains wrong, then forcing one or exactly three early teacher actions "
                        "yields a strict pass. Select the first qualifying dose; no extra paths are searched.",
           "writeback_gate": "Proceed only with two or more independent causal witnesses, actual positive-margin "
                             "movement at at least half their first actions, better own-margin changes than equal "
                             "physical-dose reverse direction, and preservation of at least 90% of guard winners."}
    write_json(LOCK, fit)
    return fit


class ForcedFirstActions(Decoder):
    """Intervene on one frozen native branch and leave every subsequent action free."""

    def __init__(self, model, context, item, dose):
        self.item, self.dose = item, dose
        self.offset = 0
        self.path = []
        self.executed = []
        self.native = None
        super().__init__(model, batch=1, context=context, graph=True)

    def _step(self):
        self.logits = self.forward(self.token, self.slots, self.position)
        return self.logits.argmax(-1)

    def choose(self, winner):
        offset, pivot = self.offset, self.item["pivot"]
        reference = self.item["common"]
        out = winner
        if offset == pivot and self.path == reference:
            self.native = winner
        if (self.dose and self.native == self.item["old_token"] and pivot <= offset < pivot + self.dose
                and self.path == reference + self.item["teacher_tokens"][:offset - pivot]):
            out = self.item["teacher_tokens"][offset - pivot]
            self.executed.append(out)
        self.path.append(out)
        self.offset += 1
        return out

    def step(self, tokens, lengths):
        value, = super().step(tokens, lengths)
        return [self.choose(value)]

    def prefill(self, seq, slots):
        values = super().prefill(seq, slots)
        actual = int(values[0].argmax())
        selected = self.choose(actual)
        if selected != actual:
            values = values.clone()
            values[0, selected] = torch.inf
        return values


@torch.inference_mode()
def sample(model, tokenizer, item, p, domain, n):
    row = item["case"]
    cap = p["caps"][domain]
    context = ((len(row["input_ids"]) + cap + 127) // 128) * 128
    with decoder_layer_rope():
        decoder = ForcedFirstActions(model, context, item, n)
        witness = BASE.common.WitnessTokenizer(tokenizer)
        entries = [(row, row["input_ids"], cap)]
        (_, text, count, finish), = decoder.generate(entries, p["stops"], witness, lambda *_: False)
        generated = list(witness.ids)
        if len(generated) != count or text != tokenizer.decode(generated, skip_special_tokens=False):
            raise ValueError("Native intervention response witness changed")
        correct, detail = BASE.score(domain, row, text)
        return {"tokens": generated, "finish": finish, "correct": correct, "strict": correct and finish == "eos",
                "detail": detail, "native_first_choice": decoder.native, "applied": decoder.executed}


@torch.inference_mode()
def probe(part, device):
    p = freeze()
    review = fit_read(REVIEW)
    verify(LOCK, review["development_protocol_sha256"])
    verify(CASES, review["development_cases_sha256"])
    spec = p["model"]
    root = Path(spec["path"])
    for f, digest in spec["shards"].items():
        verify(root / f, digest)
    net = BASE.common.load_model(root, device)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    outcomes = {}
    file = WORK / f"probe_part{part}.json"
    if file.is_file():
        record = fit_read(file)
        verify(LOCK, record["protocol_sha256"])
        outcomes = record["outcomes"]
    for domain, all_rows in fit_read(CASES)["probes"].items():
        for item in all_rows[part::2]:
            key = item["case"]["id"]
            if key in outcomes:
                continue
            natural = sample(net, tok, item, p, domain, 0)
            trials, selected = {}, None
            if not natural["strict"] and natural["native_first_choice"] == item["old_token"]:
                for n in p["max_forced_actions"]:
                    branch = sample(net, tok, item, p, domain, n)
                    trials[str(n)] = branch
                    if len(branch["applied"]) == n and branch["strict"]:
                        selected = n
                        break
            outcome = {"natural": natural, "trials": trials, "selected": selected, "domain": domain}
            outcomes[key] = outcome
            write_json(file, {"protocol_sha256": sha(LOCK), "outcomes": outcomes})
            print(domain, key, "native strict", natural["strict"], "prefix reproduced",
                  natural["native_first_choice"] == item["old_token"], "winning intervention", selected, flush=True)
    write_json(REPORT / f"probe_part{part}_completion.json",
               {"protocol_sha256": sha(LOCK), "path": str(file), "sha256": sha(file), "n": len(outcomes),
                "witnesses": sum(r["selected"] is not None for r in outcomes.values())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "probe"))
    parser.add_argument("--part", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        print(freeze()["sizes"], sha(LOCK))
    else:
        probe(args.part, args.device)
