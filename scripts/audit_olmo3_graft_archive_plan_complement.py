"""Test true teacher algorithm sketches on previously exposed MATH500 development cases."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_graft_native_arithmetic_pivots as previous
from scripts.ifeval_run import sha, verify, write_json


PILOT = previous
REPORT = PILOT.REPORT / "hard_algorithm_plan"
WORK = PILOT.WORK / REPORT.name
OLD = Path("reports/delta_geometry/math500_teacher_complementarity")
RAW = Path("results/ifeval_fusion/math500_teacher_complementarity/trajectory_math31.json")
LOCK = REPORT / "protocol.json"
ARMS = ("native", "teacher", "incorrect", "neutral")
# Each donor fragment is literal, before the donor's 256th output token, and leaves
# the actual arithmetic to the receiver. Alternatives are syntactically local.
SPEC = (
    ("algebra/1199", "inverse", "the inverse function f⁻¹ basically undoes what f does.",
     "undoes", ("repeats", "duplicates", "mirrors", "just repeats")),
    ("algebra/2159", "factor_difference", "maybe we can factor out (3x -2) from the first two terms.",
     "first two", ("last two", "last three")),
    ("intermediate_algebra/834", "log_product", "First, the sum of two logs with the same base is the log of the product.",
     "product", ("difference", "sum", "quotient")),
    ("number_theory/156", "euclidean_reduction", "we can subtract multiples of one from the other to reduce the problem.",
     "subtract multiples", ("subtract divisors", "subtract powers", "multiply multiples")),
    ("prealgebra/1686", "factor_intersection", "Then, find the common factors between them.",
     "common factors", ("uncommon factors", "distinct factors", "combined factors")),
    ("algebra/1457", "linear_elimination", "sometimes adding or subtracting the equations can help find individual values.",
     "adding or subtracting", ("multiplying or dividing", "squaring or cubing")),
    ("algebra/224", "monotone_transform", "t has to be between the squares of those numbers.",
     "squares", ("cubes", "roots", "reciprocals")),
    ("number_theory/109", "arithmetic_series", "maybe I can use the formula for the sum of an arithmetic series.",
     "arithmetic series", ("geometric series", "harmonic series")),
    ("number_theory/1201", "least_common_multiple", "maybe I should think about the least common multiple (LCM) of these numbers first.",
     "least common multiple", ("greatest common divisor",)),
    ("geometry/483", "polygon_angle_relation", "the exterior angles add up to 360 degrees.",
     "exterior angles", ("interior angles",)),
    ("number_theory/427", "divisor_function", "the sum of the divisors of a number can be found using its prime factorization.",
     "prime factorization", ("decimal representation", "binary representation")),
    ("prealgebra/1730", "centered_substitution", "I can represent them as n-1, n, and n+1.",
     "n+1", ("n+2", "n+3")),
    ("algebra/1339", "inverse_variation", "y is equal to some constant divided by that something.",
     "divided", ("multiplied", "increased")),
    ("algebra/2080", "distributive_expansion", "I should probably expand each of the products separately and then combine like terms.",
     "combine like terms", ("combine unlike terms", "cancel every term", "ignore like terms")),
)


def neutral_phrases():
    starts = ("I will", "I should", "I can", "I think I should", "To start, I will", "First, I will",
              "It may help to", "As a first step, I should", "To organize my thoughts, I can")
    actions = ("read the statement again", "carefully review the problem", "consider what the question is asking",
               "write down what is known and what is unknown", "look closely at the values that are given",
               "start by reviewing the problem and its instructions carefully",
               "read each part of the question carefully before deciding what to do")
    return [f"{start} {action}." for start in starts for action in actions]


def freeze():
    if LOCK.exists():
        plan = PILOT.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    upstream_path = OLD / "plan.json"
    score_path = OLD / "scores.json"
    upstream, truth = PILOT.READ(upstream_path), PILOT.READ(score_path)
    verify(upstream_path, truth["plan_sha256"])
    verify(RAW, truth["trajectory_sources"]["math31"]["sha256"])
    source = PILOT.READ(RAW)
    verify(upstream_path, source["plan_sha256"])
    spec = PILOT.READ(PILOT.graft.MODEL)
    vocab = Path(spec["path"]) / "tokenizer.json"
    verify(vocab, spec["files"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(vocab))
    cohort = {r["row"]["id"]: r for r in upstream["cohort"]}
    raw = {r["id"]: r for r in source["rows"]}
    registry = truth["per_question"]["1536"]
    cases, excluded = [], {}
    for number, (key, family, fragment, corrupted, variants) in enumerate(SPEC):
        task_id = f"test/{key}.json"
        row = cohort[task_id]
        tape = raw[task_id]
        stats = registry["math31"][task_id]
        answer = str(Fraction(row["row"]["answer"].replace(",", "")))
        # The exact fragment and budget are fixed independently of any recipient result.
        prefix = tok.decode(tape["generated"][:256], skip_special_tokens=False)
        if fragment not in prefix or not stats["eos_explicit_correct"] or tape["finish"] != "eos":
            excluded[task_id] = "no_literal_early_donor_or_strict_source"
            continue

        def encode(body):
            return tok.encode(body + "\n\n", add_special_tokens=False).ids

        native = encode(fragment)
        candidate_variants = [fragment.replace(corrupted, variant) for variant in variants]
        wrong = next((body for body in candidate_variants if len(encode(body)) == len(native)
                      and body != fragment), None)
        neutral = next((body for body in neutral_phrases() if len(encode(body)) == len(native)), None)
        if wrong is None or neutral is None or not 5 <= len(native) <= 25:
            excluded[task_id] = {"wrong": wrong, "neutral": neutral, "dose": len(native),
                                 "wrong_lengths": [len(encode(body)) for body in candidate_variants]}
            continue
        words = {"teacher": fragment, "incorrect": wrong, "neutral": neutral, "native": ""}
        arms = {k: encode(v) if v else [] for k,v in words.items()}
        bad = set(upstream["stops"]) | set(upstream["reserved_aliases"])
        if set(row["input"]).intersection(bad) or any(set(ids) & bad for ids in arms.values()):
            raise ValueError("Ambiguous prompt or forced tokens")
        if len(set(map(tuple, arms.values()))) != len(ARMS):
            raise ValueError("Same lexical intervention in two branches")
        roles = list(ARMS[number % len(ARMS):] + ARMS[:number % len(ARMS)])
        cases.append({"id": task_id, "gold": answer, "input_ids": row["input"], "family": family,
                      "subject": row["row"]["subject"], "level": row["row"]["level"], "dose": len(native),
                      "source_code31_strict": registry["code31"][task_id]["eos_explicit_correct"],
                      "source_window_char_offset": prefix.index(fragment), "words": words, "arms": arms,
                      "roles": roles})
        if len(cases) == 12:
            break
    if len(cases) < 8:
        raise ValueError(f"Insufficient frozen teacher plans {len(cases)}: {excluded}")
    plan = {"pins": {str(p): sha(p) for p in (Path(__file__), upstream_path, score_path, RAW, PILOT.graft.MODEL, vocab,
                                             Path(PILOT.TRIAL.__file__))},
            "cases": cases, "excluded": excluded, "roles": ARMS, "cap": upstream["long_tokens"],
            "stops": upstream["stops"], "parameters": spec["parameters"], "recipient": PILOT.graft.ROLE,
            "scope": "Previously exposed MATH500 development only. First twelve eligible literal early Math3.1 "
                     "algorithm fragments in fixed declared order, no recipient inference before registration. "
                     "Foil exchanges a meaningful mathematical relation at equal tokenizer length. Neutral "
                     "language matches length and paragraph formatting. Each four-row native batch has four "
                     "identical physical prompts and must have bit-identical initial full-vocabulary logits. "
                     "Require free recipient numerical answer plus real native EOS within the common cap. "
                     "Only the early plan is forced. Include total injected+generated cost and all paired controls.",
            "fixed_56_opened": False, "fixed_48_32_opened": False}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("locked", sha(LOCK), [(q["id"], q["family"], q["dose"]) for q in cases], excluded, flush=True)
    return plan


class PrefixPlans(LogitsProcessor):
    def __init__(self, case):
        self.case = case
        self.checked = False
        self.steps = {role: [] for role in case["roles"]}

    def __call__(self, input_ids, scores):
        offset = input_ids.shape[-1] - len(self.case["input_ids"])
        if offset == 0:
            self.checked = all(torch.equal(scores[0], row) for row in scores[1:])
            if not self.checked:
                logits = [float((scores[0] - row).abs().max()) for row in scores[1:]]
                raise ValueError(f"Unmatched identical prompt prefill logits for {self.case['id']}: {logits}")
        if offset >= self.case["dose"]:
            return scores
        output = scores.clone()
        for i, role in enumerate(self.case["roles"]):
            target = self.case["arms"][role]
            if not target:
                continue
            token = target[offset]
            reference = scores[i]
            self.steps[role].append({"token": token, "native": int(reference.argmax()),
                                     "gap": float(reference.max() - reference[token])})
            output[i].fill_(-torch.inf)
            output[i, token] = 0
        return output


@torch.inference_mode()
def run(plan, gpu):
    output = REPORT / f"gpu{gpu}.json"
    if output.exists():
        verify(LOCK, PILOT.READ(output)["protocol_sha256"])
        return
    spec = PILOT.READ(PILOT.graft.MODEL)
    positions = plan["cases"][gpu-2::2]
    start = monotonic()
    result = []
    with PILOT.graft.prior.gpu_lease(gpu) as device:
        model, tok = PILOT.graft.prior.model({"models": {plan["recipient"]: spec}}, plan["recipient"], device)
        if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
            raise ValueError("Unexpected recipient model")
        config = GenerationConfig(max_new_tokens=plan["cap"], do_sample=False, use_cache=True,
                                  eos_token_id=plan["stops"], pad_token_id=model.config.pad_token_id)
        with olmo_layer_rope(model):
            for case in positions:
                prompt = case["input_ids"]
                ids = torch.tensor([prompt] * len(ARMS), device=device)
                processor = PrefixPlans(case)
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                           generation_config=config, logits_processor=[processor]).tolist()
                if not processor.checked or any(seq[:len(prompt)] != prompt for seq in generated):
                    raise ValueError("Native prompts or prefill logits changed")
                arms = {}
                for role, seq in zip(case["roles"], generated, strict=True):
                    score = PILOT.TRIAL.score(tok, case, seq[len(prompt):])
                    force = case["arms"][role]
                    if score["tokens"][:len(force)] != force:
                        raise ValueError("Forced plan trace mismatch")
                    arms[role] = score
                result.append({"id": case["id"], "identical_prefill_logits": processor.checked,
                               "arms": arms, "forced": processor.steps})
                print(case["id"], {role: (PILOT.status(a), len(PILOT.all_tokens(a))) for role,a in arms.items()},
                      round(monotonic()-start, 1), flush=True)
                write_json(WORK / f"gpu{gpu}_partial.json", {"protocol_sha256": sha(LOCK), "rows": result})
    raw = WORK / f"gpu{gpu}_trajectories.json"
    write_json(raw, {"protocol_sha256": sha(LOCK), "rows": result})
    write_json(output, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "gpu": gpu,
                        "rows": [r | {"arms": {role: PILOT.brief(v) for role,v in r["arms"].items()}} for r in result]})


def summary(plan):
    out = REPORT / "paired.json"
    if out.exists():
        verify(LOCK, PILOT.READ(out)["protocol_sha256"])
        return
    rows, pins = {}, {}
    for gpu in (2,3):
        path = REPORT / f"gpu{gpu}.json"
        data = PILOT.READ(path)
        verify(LOCK, data["protocol_sha256"])
        verify(WORK / f"gpu{gpu}_trajectories.json", data["raw_sha256"])
        if [q["id"] for q in plan["cases"][gpu-2::2]] != [r["id"] for r in data["rows"]]:
            raise ValueError("Device did not cover precisely its frozen cases")
        rows.update({r["id"]: r for r in data["rows"]})
        pins[str(path)] = sha(path)
    ordered = [rows[q["id"]] for q in plan["cases"]]
    counts = {arm: dict(Counter(r["arms"][arm]["status"] for r in ordered)) for arm in ARMS}
    costs = {arm: sum(r["arms"][arm]["tokens"] for r in ordered) for arm in ARMS}
    gains = [r["id"] for r in ordered if r["arms"]["teacher"]["strict"]
             and not any(r["arms"][arm]["strict"] for arm in ("native","neutral","incorrect"))]
    write_json(out, {"protocol_sha256": sha(LOCK), "pins": pins, "cases": len(ordered), "counts": counts,
                     "generated_tokens_including_forced_and_eos": costs, "teacher_only_strict": gains,
                     "exact_equal_prefills": sum(r["identical_prefill_logits"] for r in ordered),
                     "independent_opened": False, "rows": ordered})
    print("paired",sha(out),counts,costs,gains,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "summary"))
    parser.add_argument("--gpu", type=int, choices=(2,3), default=2)
    args = parser.parse_args()
    cfg = freeze()
    if args.stage == "run":
        run(cfg,args.gpu)
    elif args.stage == "summary":
        summary(cfg)
