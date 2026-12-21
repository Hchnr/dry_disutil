"""Probe reciprocal teacher state across native Python syntax windows."""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_fallback_branch_coverage as coverage
from scripts import audit_olmo3_fallback_memory_forks as forks
from scripts.ifeval_run import sha, verify, write_json

study, prior, driver = forks.study, forks.prior, forks.driver
AUTHOR = Path(__file__).with_name("olmo3_fallback_semantic_author.py")
ROSTER = study.WORK / "semantic_windows_author.json"
SOURCE = study.receipt("semantic_windows_source_protocol")
DIRECTIONS = study.receipt("semantic_windows_directions")
LOCK = study.receipt("semantic_windows_blind_protocol")
OUT = study.receipt("semantic_windows_blind_paired")
KINDS = ("predicate", "suite")
LIMIT = 4
DOSE = .04
SALT = 12092026
HEADER = re.compile(r"(?m)^```(?:python|py)?[ \t]*\n[ \t]*def [^\n]+:\s*\n")
PREDICATE = re.compile(r"^[ \t]+(?:if|elif|while)[ \t]*$")
CONDITION_HEADER = re.compile(r"^([ \t]+)(?:(?:if|elif|while)\s+.+|else):[ \t]*$")


def window(text):
    match = HEADER.search(text)
    if not match or "```" in text[match.end():]:
        return None
    body = text[match.end():]
    lines = body.split("\n")
    tail = lines[-1]
    if PREDICATE.fullmatch(tail):
        return "predicate", len(lines)
    if len(lines) > 1 and tail and not tail.strip():
        condition = CONDITION_HEADER.fullmatch(lines[-2])
        if condition and len(tail.expandtabs()) > len(condition[1].expandtabs()):
            return "suite", len(lines)
    return None


def native_sites(tok, words):
    found, visited, count = [], set(), defaultdict(int)
    for offset in range(1, len(words)):
        gate = window(tok.decode(words[:offset], skip_special_tokens=False))
        if gate is not None and gate not in visited and count[gate[0]] < LIMIT:
            kind = gate[0]
            found.append((kind, offset))
            visited.add(gate)
            count[kind] += 1
    return found


def seal_source(gpu):
    if SOURCE.exists():
        return prior.pinned(SOURCE)
    base, student = study.freeze(), study.saved("student")
    tok = Tokenizer.from_file(str(Path(base["model"]["path"]) / "tokenizer.json"))
    _, fit = coverage.dependencies()
    rows = prior.READ(study.SOURCE)
    profiles = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i+2]
        if [q["mode"] for q in pair] != ["related", "inverse"] or pair[0]["pair"] != pair[1]["pair"]:
            raise ValueError("Training contrast ordering changed")
        # Prefer the compact student's own history for the positive specification.
        options = [(driver.words(student[str(shape)][i+j]), shape, j) for j in (0, 1) for shape in (4, 1)]
        selected = next(((w, native_sites(tok, w), s, j) for w, s, j in options if native_sites(tok, w)), None)
        if selected:
            words, sites, shape, mode = selected
            profiles.append({"family": pair[0]["family"], "pair": pair[0]["pair"], "cases": pair,
                             "prefix": words[:max(o for _, o in sites)], "sites": sites,
                             "history_shape": shape, "history_side": mode})
    if len({p["family"] for p in profiles}) < 3:
        raise ValueError("The design requires source histories from three independent program families")
    files = (Path(__file__), Path(coverage.__file__), study.LOCK, study.receipt("student"),
             coverage.dependencies()[0]["LOCK"], driver.source.LOCK)
    result = {"pins": {str(p): sha(p) for p in files}, "gpu": gpu, "profiles": profiles, "models": forks.TEACHERS,
              "orthogonal_rows": sorted(set(fit["editable"]) | {3644}), "dose": DOSE, "site_limit_per_kind": LIMIT,
              "control_seed": SALT,
              "scope": "Use only reciprocal source instructions. Get authentic Code31 and Think normalised residuals "
                       "for the same existing compact program prefix on both specifications. Average unit differences "
                       "within pair, family and teacher. Separately group predicate starts and first suite actions. "
                       "Project off all prior edited output rows and the observed incumbent of the collateral flip. "
                       "The same projection and magnitude apply to reverse and shuffled controls."}
    write_json(SOURCE, result)
    return result


def capture_teacher(model, tokenizer, native_tokenizer, profile):
    prefix = profile["prefix"]
    ids = [q["input_ids"] + prefix for q in profile["cases"]]
    if any(tokenizer.decode(row, skip_special_tokens=False) != native_tokenizer.decode(row, skip_special_tokens=False)
           for row in ids):
        raise ValueError("Exact native source token history does not transfer between vocabularies")
    width = max(map(len, ids))
    pad = model.config.pad_token_id
    padded = torch.tensor([[pad]*(width-len(row))+row for row in ids], device=model.device)
    mask = torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in ids], device=model.device)
    positions = (mask.cumsum(1)-1).masked_fill(mask==0, 0)
    with olmo_layer_rope(model):
        hidden = model.model(input_ids=padded, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
    start = width-len(prefix)-1
    delta = hidden[0].float()-hidden[1].float()
    return [(kind, delta[start+offset].cpu()) for kind, offset in profile["sites"]]


def unit(vector):
    return torch.nn.functional.normalize(vector, dim=-1)


def orthogonal(basis, value):
    return value - basis @ (basis.T @ value)


@torch.inference_mode()
def directions(gpu):
    if DIRECTIONS.exists():
        return study.saved("semantic_windows_directions")
    plan = seal_source(gpu)
    base = study.freeze()
    tokenizer = Tokenizer.from_file(str(Path(base["model"]["path"]) / "tokenizer.json"))
    official = prior.pinned(driver.source.LOCK)
    archive = defaultdict(list)
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        for role in plan["models"]:
            teacher, tok = driver.source.open_role(official, role, device)
            for item in plan["profiles"]:
                for kind, value in capture_teacher(teacher, tok, tokenizer, item):
                    if float(value.norm()) > 0.:
                        archive[kind, role, item["family"], item["pair"]].append(unit(value))
            print("source semantic profiles", role, len(plan["profiles"]), flush=True)
            del teacher
            torch.cuda.empty_cache()
    row_vectors = prior.head_rows(base["model"], plan["orthogonal_rows"]).double()
    basis, _ = torch.linalg.qr(row_vectors.T, mode="reduced")
    rng = torch.Generator().manual_seed(plan["control_seed"])
    compiled, diagnostic = {}, {}
    for kind in KINDS:
        by_family = defaultdict(list)
        for (k, role, family, _), samples in archive.items():
            if k == kind:
                by_family[role, family].append(unit(torch.stack(samples).double().mean(0)))
        by_teacher = defaultdict(list)
        for (teacher, _), means in by_family.items():
            by_teacher[teacher].append(unit(torch.stack(means).mean(0)))
        peers = [unit(torch.stack(series).mean(0)) for series in by_teacher.values()]
        common = unit(torch.stack(peers).mean(0))
        projected = orthogonal(basis, common)
        positive = unit(projected)
        permuted = unit(orthogonal(basis, positive[torch.randperm(positive.numel(), generator=rng)]))
        diagnostic[kind] = {"sources": len(by_family), "teachers": list(by_teacher),
                            "teacher_cosine": float(peers[0]@peers[1]) if len(peers)>1 else None,
                            "projection_retained_energy": float(projected.square().sum()),
                            "protected_row_max_dot": float((row_vectors@positive).abs().max()),
                            "control_cosine": float(positive@permuted)}
        compiled[kind] = {"direction": positive.tolist(), "reverse": (-positive).tolist(), "permuted": permuted.tolist()}
    result = {"directions": compiled, "source_diagnostic": diagnostic}
    study.store("semantic_windows_directions", result, (SOURCE,))
    return result


def seal_blind(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(ROSTER, plan["roster_sha256"])
        return plan
    from scripts import olmo3_fallback_semantic_author as author

    base, source = study.freeze(), seal_source(gpu)
    may_not_reuse = [study.SOURCE, study.HELD, coverage.ROSTER]
    history = [x for p in may_not_reuse if p.exists() for x in prior.READ(p)]
    names, texts = {q["function"] for q in history}, {driver.normalize(q["question"]) for q in history}
    tok = Tokenizer.from_file(str(Path(base["model"]["path"]) / "tokenizer.json"))
    fresh = []
    for row in author.prospective():
        q = {k: v for k,v in row.items() if k != "oracle"}
        prompt = prior.OLD.prior.code_prompt(q)
        text = driver.normalize(q["question"])
        if (q["function"] in names or text in texts or len(set(q["tests"])) < 8 or
                not driver.scoring.source.panel.program_score(q, f"```python\n{row['oracle']}\n```")[0]):
            raise ValueError(f"Prospective oracle or disjointness failed for {q['id']}")
        names.add(q["function"])
        texts.add(text)
        fresh.append(q | {"prompt": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids})
    if len(fresh) != 4 or len({q["id"] for q in fresh}) != 4:
        raise ValueError("Exactly four independent cases are required for the registered B4 batch")
    driver.scoring.source.fixed.reserved.write_private(ROSTER, fresh)
    result = {"pins": {str(p): sha(p) for p in (Path(__file__), AUTHOR, SOURCE, DIRECTIONS, study.LOCK)},
              "model": base["model"], "gpu": gpu, "cap": base["cap"], "stops": base["stops"],
              "roles": ["base", "direction", "reverse", "permuted"], "roster_sha256": sha(ROSTER),
              "dose": source["dose"], "orthogonal_rows": source["orthogonal_rows"],
              "site_limit_per_kind": source["site_limit_per_kind"],
              "scope": "Draw fresh independent natural program continuations. At registered syntax only, move the "
                       "already-normalised head input in the source direction at 4% local Euclidean norm. "
                       "Keep nine protected analytic output scores exact after BF16 rounding. Check reverse and "
                       "permuted equal-norm controls, true B1 and B4, executed tests and actual EOS. "
                       "No gold action, token forcing, dose selection, or writes to weights."}
    write_json(LOCK, result)
    return result


class HiddenState:
    def __init__(self):
        self.input = self.output = None

    def __call__(self, _module, args, output):
        self.input, self.output = args[0], output


class SemanticWindow(driver.Continue):
    def __init__(self, *args, state, model, tokenizer, vectors):
        super().__init__(*args)
        self.state, self.model, self.tokenizer, self.vectors = state, model, tokenizer, vectors
        self.visited = defaultdict(set)
        self.counts = defaultdict(int)
        self.events = defaultdict(list)
        self.exact = False

    def __call__(self, input_ids, scores):
        suffixes = input_ids[:, self.width:].tolist()
        tests = {}
        for lane, suffix in enumerate(suffixes):
            if any(t in self.plan["stops"] for t in suffix):
                continue
            gate = window(self.tokenizer.decode(suffix, skip_special_tokens=False))
            if gate is not None and gate not in self.visited[lane] and self.counts[lane, gate[0]] < self.plan["site_limit_per_kind"]:
                tests[lane] = gate
                self.visited[lane].add(gate)
                self.counts[lane, gate[0]] += 1
        if not tests:
            return scores
        hidden = self.state.input
        if not self.exact:
            if not torch.equal(linear(hidden, self.model.lm_head.weight), self.state.output):
                raise ValueError("Same-input full native head failed exact A/A")
            self.exact = True
        updated = torch.empty_strided(hidden.shape, hidden.stride(), dtype=hidden.dtype, device=hidden.device)
        updated.copy_(hidden)
        for lane, (kind, _) in tests.items():
            x = hidden[lane, -1].float()
            updated[lane, -1] = (x + self.plan["dose"]*x.norm()*self.vectors[kind]).to(updated.dtype)
        old = scores
        altered = linear(updated, self.model.lm_head.weight)[:, -1].float()
        protected = self.plan["orthogonal_rows"]
        result = scores.clone()
        for lane, (kind, _) in tests.items():
            drift = float((altered[lane, protected]-old[lane, protected]).abs().max())
            altered[lane, protected] = old[lane, protected]
            orig, changed = int(old[lane].argmax()), int(altered[lane].argmax())
            step = {"kind": kind, "offset": len(suffixes[lane]), "before": orig, "after": changed,
                    "protected_rounding_drift_before_restoring": drift,
                    "relative_dose": float((updated[lane,-1].float()-hidden[lane,-1].float()).norm()/hidden[lane,-1].float().norm())}
            self.events[lane].append(step)
            result[lane] = altered[lane]
        return result


def native_decode(model, tok, plan, group, vectors=None):
    if vectors is None:
        rows, _ = driver.generate(model, tok, plan, group)
        return list(rows.values()), [[] for _ in group]
    state = HiddenState()
    hook = model.lm_head.register_forward_hook(state)
    try:
        def handler(*args):
            return SemanticWindow(*args, state=state, model=model, tokenizer=tok, vectors=vectors)

        with patch.object(driver, "Continue", handler):
            rows, observed = driver.generate(model, tok, plan, group)
    finally:
        hook.remove()
    return list(rows.values()), [observed.events[i] for i in range(len(group))]


def summarise(cases, runs):
    stats = {}
    for role, shapes in runs.items():
        stats[role] = {"strict": [sum(q["strict"] for q in shapes[s]["rows"]) for s in "41"],
                       "duals": [q["id"] for q, a, b in zip(cases, shapes["4"]["rows"], shapes["1"]["rows"], strict=True)
                                 if a["strict"] and b["strict"]],
                       "eos": [sum(q["finish"]=="eos" for q in shapes[s]["rows"]) for s in "41"],
                       "sites": [sum(len(r) for r in shapes[s]["events"]) for s in "41"],
                       "local_flips": [sum(v["before"]!=v["after"] for r in shapes[s]["events"] for v in r) for s in "41"]}
    source, target = (set(stats[k]["duals"]) for k in ("base", "direction"))
    wins, losses = target-source, source-target
    controls = set(stats["reverse"]["duals"]) | set(stats["permuted"]["duals"])
    return {"arms": stats, "wins": sorted(wins), "losses": sorted(losses),
            "direction_only_wins": sorted(wins-controls), "retains_all_duals": not losses}


@torch.inference_mode()
def blind(gpu):
    if OUT.exists():
        return prior.pinned(OUT)
    compiled = directions(gpu)
    frozen = seal_blind(gpu)
    cases = prior.READ(ROSTER)
    runs = {}
    with prior.gpu_lease(frozen["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        model, tok = prior.model({"models": {"base": frozen["model"]}}, "base", device)
        for role in frozen["roles"]:
            vectors = None if role == "base" else {k: torch.tensor(v[role], device=device) for k, v in compiled["directions"].items()}
            shapes = {}
            for shape in (4, 1):
                rows, events = [], []
                for start in range(0, len(cases), shape):
                    got, seen = native_decode(model, tok, frozen, cases[start:start+shape], vectors)
                    rows.extend(got)
                    events.extend(seen)
                shapes[str(shape)] = {"rows": rows, "events": events}
            runs[role] = shapes
            print("semantic windows", role, [sum(q["strict"] for q in shapes[s]["rows"]) for s in "41"], flush=True)
    details = summarise(cases, runs)
    study.store("semantic_windows_blind_raw", runs, (LOCK,))
    result = {"pins": {str(p): sha(p) for p in (LOCK, study.receipt("semantic_windows_blind_raw"))}, **details}
    write_json(OUT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("source", "blind"))
    cli.add_argument("--gpu", type=int, default=3)
    args = cli.parse_args()
    print(directions(args.gpu)["source_diagnostic"] if args.stage=="source" else blind(args.gpu), flush=True)
