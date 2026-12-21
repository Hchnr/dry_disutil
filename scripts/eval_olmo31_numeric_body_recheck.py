"""Weight-only numeric-contrast FFN projection and native arithmetic recheck."""

import argparse
import fcntl
import hashlib
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_operation_fork as arithmetic
from scripts import audit_olmo31_arithmetic_operator_local_replication as recheck
from scripts import eval_olmo31_arithmetic_final_quantity_canonical as canon
from scripts import eval_olmo31_clause_math_row_transplant as row_study
from scripts import olmo31_numeric_body_recheck_cases as author
from scripts.export_olmo31_entry_readout_physical import CHUNK, INDEX, SIDECARS, header
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo31_causal_ffn_pair_writeback import dose, reverse_match

REPORT = arithmetic.REPORT.with_name("numeric_body_recheck")
WORK = arithmetic.WORK.with_name(REPORT.name)
LOCK, CASES, BUILD = REPORT / "protocol.json", WORK / "cases.json", REPORT / "construction.json"
READ, PRIVATE = arithmetic.READ, arithmetic.PRIVATE
native = arithmetic.handoff
GROUP = arithmetic.GROUP
ANCHOR, DONOR, FORWARD, REVERSE = "anchor", "code", "forward", "reverse"
ROLES = (ANCHOR, DONOR, FORWARD, REVERSE)
KEY = "model.layers.31.mlp.down_proj.weight"
FINAL_NORM = "model.norm.weight"
POST_NORM = "model.layers.31.post_feedforward_layernorm.weight"
HEAD = "lm_head.weight"
RANK = 256
REAL = ("op-fork/confirm/equal_bins/1/1", "op-fork/confirm/assemblies/0/0")
SYMBOLS = ("+", "-", "*", "/", "=", "×", "÷")
TOLERANCE = .0025


def tokenizer(spec):
    return Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))


def real_cases(tok):
    plan = recheck.freeze()
    original = {q["id"]: q for q in READ(arithmetic.CASES)["confirm"]}
    with recheck.isolated():
        runs = arithmetic.packet(plan, arithmetic.DONOR, "replayed_confirm")["operator"]
    result = []
    for i, name in enumerate(REAL):
        source = original[name]
        outcome = runs[name]
        text = tok.decode(outcome["tokens"], skip_special_tokens=False)
        math = arithmetic.semantic(text, source)["equations"]
        if not math or math[0]["sign"] == source["sign"] or not math[0]["true_equality"] or not outcome["strict"]:
            raise ValueError("An original recovered, arithmetically certified wrong draft changed")
        end = arithmetic.cut_for(tok, outcome["tokens"], math[0]["end"])
        if tok.decode(outcome["tokens"][:end], skip_special_tokens=False)[math[0]["end"]:].strip():
            raise ValueError("The real history cut crossed the end of a complete wrong equality")
        pool = (name, source["peer"])
        for j, old in enumerate(pool):
            q = original[old]
            ident = f"numeric-body/archive/{i}"
            result.append(q | {"id": f"{ident}/{j}", "peer": f"{ident}/{1-j}", "pair": ident,
                               "draft_sign": math[0]["sign"], "draft_tokens": outcome["tokens"][:end],
                               "author_equation": math[0]["text"], "source": old})
    return result


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for name, digest in p["pins"].items():
            verify(name, digest)
        verify(CASES, p["cases_sha256"])
        return p
    plan = arithmetic.freeze()
    build = READ(row_study.BUILD)
    verify(row_study.LOCK, build["protocol_sha256"])
    models = {ANCHOR: build["artifacts"]["math_forward"], DONOR: plan["models"]["code"]}
    toks = {r: tokenizer(s) for r, s in models.items()}
    tok = toks[ANCHOR]
    rows = {"archive": real_cases(tok), "fresh": list(author.rows())}
    for q in rows["fresh"]:
        q["prompt"] = canon.TEMPLATE.format(q["question"])
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
        q["draft_tokens"] = tok.encode(q.pop("draft"), add_special_tokens=False).ids
    for cases in rows.values():
        for q in cases:
            draft = tok.decode(q["draft_tokens"], skip_special_tokens=False)
            math = arithmetic.semantic(draft, q)["equations"]
            if not math or math[-1]["sign"] != q["draft_sign"] or not math[-1]["true_equality"]:
                raise ValueError(f"Unverified actual starting case: {q['id']}")
            q["author_equation"] = math[-1]["text"]
            if any(side.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for side in toks.values()):
                raise ValueError("Input coordinates do not agree")
            if any(toks[DONOR].id_to_token(i) != tok.id_to_token(i) for i in q["draft_tokens"]):
                raise ValueError("A copied assistant history crosses a differing tokenizer coordinate")
            if native.probe.safety.outside_scope(q["question"]):
                raise ValueError("Only ordinary arithmetic is used")
        lookup = {q["id"]: q for q in cases}
        for q in cases:
            m = lookup[q["peer"]]
            if q["draft_tokens"] != m["draft_tokens"] or int(q["answer"]) != int(m["alternate"]):
                raise ValueError("Matched prompt targets must share exactly the same draft")
    p = {k: plan[k] for k in ("parameters", "batch", "stops", "archive_limits")}
    cap = native.layout(GROUP, p)
    if any(len(q["input_ids"]) > cap[0] or len(q["draft_tokens"]) >= cap[2] for data in rows.values() for q in data):
        raise ValueError("Original native batch shape does not contain the registered prompt and history")
    numeric_ids = {}
    for s in [str(i) for i in range(1000)] + list(SYMBOLS) + [" " + x for x in SYMBOLS]:
        ids = tok.encode(s, add_special_tokens=False).ids
        if len(ids) == 1 and tok.decode(ids, skip_special_tokens=False) == s and (
                toks[DONOR].id_to_token(ids[0]) == tok.id_to_token(ids[0])):
            numeric_ids[s] = ids[0]
    guard = sorted(set(p["stops"]) | {74694})
    if len(numeric_ids) < RANK or set(guard) & set(numeric_ids.values()):
        raise ValueError("Unexpected common exact numeral or delimiter identity")
    guard_sources = (Path(row_study.official.boundary.ROWS), Path(row_study.official.boundary.LOCK))
    pins = (Path(__file__), Path(author.__file__), Path(arithmetic.__file__), Path(native.__file__),
            arithmetic.LOCK, arithmetic.CASES, recheck.LOCK, row_study.BUILD, row_study.LOCK,
            recheck.REPORT / "code_replayed_confirm.json", recheck.REPORT / "result_confirm.json",
            *guard_sources, Path("src/drydistill/olmo_fixed_shape_decode.py"))
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    PRIVATE(CASES, rows)
    p.update(pins={str(f): sha(f) for f in pins}, cases_sha256=sha(CASES), models=models, rank=RANK,
             count={k: len(v) for k, v in rows.items()}, tensor=KEY, numeric_ids=numeric_ids, guard_ids=guard,
             source_rule="Use only archived BF16 checkpoints and tokenizer coordinates. Center the common numeral "
                         "and operator rows, multiply by the original final and FFN post-norm gains, remove "
                         "the uncentered numerical centroid and exact guarded fence/EOS row span. Use the fixed "
                         "256 largest residualized output directions. Add at unit scale the Code-minus-Math final "
                         "down-projection difference projected onto this span and round once to BF16. "
                         "Write the negative at a weight-only matched physical BF16 squared dose.",
             decision="Two previously observed archived same-history repairs are diagnostic. New eight paired questions "
                      "use the same authored exact draft on both target wordings, wrong in one and aligned in the "
                      "other. Do not include the correct answer in the wrong draft. Continue all arms freely "
                      "after the registered draft; score later exact target equation and separate native strict "
                      "explicit answer/EOS. New math or code do not select which weights or dose to use.",
             protection_gate="For the eight fresh wrong drafts require at least two net exact recomputation-and-EOS "
                             "gains relative to both anchor and equally dosed reverse, an advantage on both primary "
                             "paired comparisons, and no lost strict pass on the aligned drafts. If met, run the "
                             "already frozen fresh questions without a draft and the archived independent code "
                             "panel as separate regression checks.")
    write_json(LOCK, p)
    print("Frozen numeric body test", sha(LOCK), p["count"], len(numeric_ids), flush=True)
    return p


def reader(spec):
    root = Path(spec["path"]).resolve()
    idx = READ(root / INDEX)["weight_map"]
    tensors = {}
    for key in (KEY, FINAL_NORM, POST_NORM, HEAD):
        with safe_open(root / idx[key], framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
            if t.dtype != torch.bfloat16:
                raise ValueError(f"Native BF16 source is required for {key}")
            tensors[key] = t
    return root, idx, tensors


def vector_space(a, p, dev):
    weights = a[HEAD]
    gain = a[FINAL_NORM].to(dev, torch.float64) * a[POST_NORM].to(dev, torch.float64)
    candidates = weights[list(p["numeric_ids"].values())].to(dev, torch.float64) * gain
    mean = candidates.mean(0)
    protected = torch.cat(((weights[p["guard_ids"]].to(dev, torch.float64) * gain), mean[None]))
    guard, _ = torch.linalg.qr(protected.T, mode="reduced")
    contrasts = candidates - mean
    contrasts -= (contrasts @ guard) @ guard.T
    _, eigvals, r = torch.linalg.svd(contrasts, full_matrices=False)
    basis = r[:p["rank"]].T.contiguous()
    if eigvals[p["rank"] - 1] <= 1e-8 or (basis.T @ guard).abs().max() > 1e-8:
        raise ValueError("The fixed-rank readout basis no longer preserves the guarded coordinates")
    return basis, {"centered_numeric_energy_covered": float(eigvals[:p["rank"]].square().sum() / eigvals.square().sum()),
                   "max_basis_guard_overlap": float((basis.T @ guard).abs().max())}


def exact_patches(root_shard, final_paths, offset, payload, sha_original):
    size = root_shard.stat().st_size
    width = len(next(iter(payload.values())))
    if any(f.stat().st_size != size for f in final_paths.values()):
        raise ValueError("One expected BF16 payload cannot change shard size")
    streams = {ANCHOR: root_shard, **final_paths}
    hashes = {arm: hashlib.sha256() for arm in streams}
    with ExitStack() as stack:
        parts = {arm: stack.enter_context(file.open("rb")) for arm, file in streams.items()}

        def read(n):
            block = {arm: part.read(n) for arm, part in parts.items()}
            if any(len(data) != n for data in block.values()):
                raise OSError("Unexpected read length while proving unchanged weight bytes")
            for arm, data in block.items():
                hashes[arm].update(data)
            return block

        while parts[ANCHOR].tell() < offset:
            chunk = read(min(CHUNK, offset - parts[ANCHOR].tell()))
            if any(chunk[arm] != chunk[ANCHOR] for arm in final_paths):
                raise ValueError("Unapproved write before the one down projection")
        changed = read(width)
        if any(changed[arm] != data for arm, data in payload.items()):
            raise ValueError("The exported physical matrix differs from the frozen calculation")
        while parts[ANCHOR].tell() < size:
            chunk = read(min(CHUNK, size - parts[ANCHOR].tell()))
            if any(chunk[arm] != chunk[ANCHOR] for arm in final_paths):
                raise ValueError("Unapproved write after the one down projection")
    if hashes[ANCHOR].hexdigest() != sha_original:
        raise ValueError("Anchor shard differs from the registered physical model")
    return {arm: hashes[arm].hexdigest() for arm in final_paths}, size - width


def bytes_of(weight):
    return weight.cpu().contiguous().view(torch.int16).numpy().tobytes()


@torch.no_grad()
def construct(p, gpu):
    if BUILD.exists():
        build = READ(BUILD)
        verify(LOCK, build["protocol_sha256"])
        return build
    dev = torch.device(f"cuda:{gpu}")
    specs = p["models"]
    for model in specs.values():
        for filename, digest in model["shards"].items():
            verify(Path(model["path"]) / filename, digest)
    root, index, anchor = reader(specs[ANCHOR])
    _, _, donor = reader(specs[DONOR])
    base, source = (t[KEY].to(dev) for t in (anchor, donor))
    basis, geometry = vector_space(anchor, p, dev)
    delta = source.float() - base.float()
    projected = (basis @ (basis.T @ delta.double())).float()
    positive = (base.float() + projected).bfloat16()
    physical = dose(base, positive)
    if not physical:
        raise ValueError("The entire fixed weight-only projection vanished after BF16 rounding")
    negative, alpha = reverse_match(base, projected, physical, 1.)
    relative = abs(dose(base, negative) / physical - 1.)
    if relative > TOLERANCE:
        raise ValueError("The globally reversed direction missed the registered BF16 dose tolerance")
    weights = {FORWARD: positive, REVERSE: negative}
    payload = {r: bytes_of(v) for r, v in weights.items()}
    target = index[KEY]
    start, found = header(root / target)
    low, high = found[KEY]["data_offsets"]
    if found[KEY]["dtype"] != "BF16" or high-low != len(payload[FORWARD]):
        raise ValueError("Unexpected native BF16 matrix payload")
    # Reuse verified original shards exactly and copy only the selected shard.
    siblings = {name: tag for name, tag in specs[ANCHOR]["shards"].items() if name != target}
    with TemporaryDirectory(dir=WORK) as dirname:
        stages = {role: Path(dirname) / role for role in weights}
        finals = {role: WORK / role for role in weights}
        for role, stage in stages.items():
            if finals[role].exists():
                stages[role] = finals[role]
                continue
            stage.mkdir()
            for name in SIDECARS:
                if (root / name).exists():
                    shutil.copyfile(root / name, stage / name)
            for name in siblings:
                (stage / name).symlink_to(root / name)
            shutil.copyfile(root / target, stage / target)
            with (stage / target).open("r+b") as out:
                out.seek(start + low)
                if out.write(payload[role]) != len(payload[role]):
                    raise OSError("Incomplete BF16 payload write")
        hashes, unchanged = exact_patches(root / target, {r: s / target for r,s in stages.items()},
                                        start + low, payload, specs[ANCHOR]["shards"][target])
        for role, stage in stages.items():
            loaded_root, loaded_index, check = reader({"path": str(stage)})
            if bytes_of(check[KEY]) != payload[role] or loaded_index != index:
                raise ValueError(f"Standard safetensors did not read back the correct matrix for {role}")
            for name in SIDECARS:
                if (root / name).exists():
                    verify(loaded_root / name, sha(root / name))
            for name in siblings:
                if (loaded_root / name).resolve() != (root / name).resolve():
                    raise ValueError("An unchanged shard does not point to its verified original")
            if stage != finals[role]:
                stage.rename(finals[role])
    geometry.update(
        donor_squared_energy=dose(base, source),
        ideal_projected_squared_energy=float(projected.double().square().sum()),
        per_arm={r: {"squared_energy": dose(base, w), "changed_values": int((base != w).sum()),
                     "cosine_with_projected": float(torch.nn.functional.cosine_similarity(
                         (w.float()-base.float()).flatten(), projected.flatten(), dim=0))}
                 for r, w in weights.items()},
    )
    output = {"protocol_sha256": sha(LOCK), "math_anchor_weights": specs[ANCHOR]["shards"],
              "unchanged_bytes_in_target_shard": unchanged, "tensor": KEY, "shard": target,
              "reverse_scale": alpha, "reverse_relative_energy_error": relative, "geometry": geometry,
              "models": {r: {"path": str(finals[r]), "shards": siblings | {target: hashes[r]},
                              "parameters": p["parameters"], "changed_keys": [KEY]} for r in weights}}
    write_json(BUILD, output)
    print("Actual BF16 construction", geometry, flush=True)
    return output


class CertifiedDraft(Splice):
    first_free = None

    def choice(self, winner, logits):
        at = len(self.emitted)
        if at < len(self.forced_tokens):
            token = self.forced_tokens[at]
            self.applied.append(token)
            self.emitted.append(token)
            return token
        if at == len(self.forced_tokens):
            self.first_free = winner
        return super().choice(winner, logits)


def sources(p):
    if BUILD.exists():
        w = READ(BUILD)
        verify(LOCK, w["protocol_sha256"])
        return p["models"] | w["models"]
    return p["models"]


def save(p, role, mode, panel, label, data):
    evidence = REPORT / f"{role}_{mode}_{panel}_{label}.json"
    raw = WORK / evidence.name
    PRIVATE(raw, data)
    write_json(evidence, {"protocol": sha(LOCK), "model": sources(p)[role], "raw": str(raw), "sha256": sha(raw)})
    return data


def load(p, role, mode, panel, label):
    evidence = READ(REPORT / f"{role}_{mode}_{panel}_{label}.json")
    verify(LOCK, evidence["protocol"])
    verify(evidence["raw"], evidence["sha256"])
    if evidence["model"] != sources(p)[role]:
        raise ValueError("Generation read-back changed the physical model")
    return READ(evidence["raw"])


def generate(p, role, mode, gpu):
    models = sources(p)
    if role not in models:
        raise ValueError("The static candidate must pass whole-file verification before evaluation")
    model, tok = native.open_model(role, torch.device(f"cuda:{gpu}"), p | {"models": models})
    book = READ(CASES)
    splits = ("archive", "fresh") if mode == "history" else ("fresh",)
    for split in splits:
        rows = book[split]
        native.check_tokenizer(tok, rows)
        full = {}
        for offset in range(0, len(rows), p["batch"]):
            pack = rows[offset:offset+p["batch"]]
            label = f"{offset:02d}"
            if (REPORT / f"{role}_{mode}_{split}_{label}.json").exists():
                merged = load(p, role, mode, split, label)
            else:
                profiles = ({q["id"]: CertifiedDraft(forced_tokens=tuple(q["draft_tokens"])) for q in pack}
                            if mode == "history" else None)
                generated = native.generation(model, tok, GROUP, pack, p, profiles)
                merged = {}
                for q in pack:
                    item = generated[q["id"]]
                    prior = q["draft_tokens"] if profiles else []
                    k = len(prior)
                    if item["applied"] != prior or item["tokens"][:k] != prior:
                        raise ValueError("Actual outgoing arithmetic chose a different registered history")
                    if profiles and profiles[q["id"]].first_free is None:
                        raise ValueError("The native decoder never released at the certified cut")
                    merged[q["id"]] = item
                save(p, role, mode, split, label, merged)
            full.update(merged)
        if set(full) != {q["id"] for q in rows}:
            raise ValueError("Wrong case IDs or duplicate native results")
        save(p, role, mode, split, "all", full)
        print(role, mode, split, len(full), sum(r["strict"] for r in full.values()), flush=True)


def result(q, raw, tok, mode):
    cut = len(tok.decode(q["draft_tokens"], skip_special_tokens=False)) if mode == "history" else 0
    evidence = arithmetic.scored(q, raw, tok)
    pool = [eq for eq in evidence["equations"] if eq["op_start"] >= cut]
    exact = next((x for x in pool if x["true_equality"] and x["sign"] == q["sign"]), None)
    wrong = next((x for x in pool if x["true_equality"] and x["sign"] != q["sign"]), None)
    return {"strict": evidence["strict"], "exact_single_final_eos": evidence["strict_unambiguous"],
            "answer": evidence["explicit_answer"], "eos": evidence["eos"],
            "first_free_equation": pool[0]["text"] if pool else None,
            "exact_target_recalculation": exact["text"] if exact else None,
            "opposite_recalculation": wrong["text"] if wrong else None,
            "proof_and_exact_final_eos": exact is not None and evidence["strict_unambiguous"],
            "released_tokens": len(raw["tokens"]) - (len(q["draft_tokens"]) if mode == "history" else 0)}


def report(p, mode):
    book = READ(CASES)
    models = sources(p)
    toks = {r: tokenizer(s) for r,s in models.items()}
    split_rows, totals = {}, {}
    splits = ("archive", "fresh") if mode == "history" else ("fresh",)
    counts = {}
    for split in splits:
        all_native = {role: load(p, role, mode, split, "all") for role in ROLES}
        rows = {}
        for q in book[split]:
            rows[q["id"]] = {"draft_matches_target": q["draft_sign"] == q["sign"], "family": q["family"],
                             "arms": {r: result(q, data[q["id"]], toks[r], mode) for r,data in all_native.items()}}
        split_rows[split] = rows
        totals[split], counts[split] = {}, {}
        for side, target in (("recheck", False), ("aligned", True)):
            cohort = {key: row for key,row in rows.items() if row["draft_matches_target"] is target}
            counts[split][side] = len(cohort)
            totals[split][side] = {r: {m: sum(bool(row["arms"][r][m]) for row in cohort.values())
                                  for m in ("strict", "exact_single_final_eos", "exact_target_recalculation",
                                            "proof_and_exact_final_eos", "eos")} for r in ROLES}
    gate, pairs = False, {}
    if mode == "history":
        rows = split_rows["fresh"]
        fresh = totals["fresh"]["recheck"]
        metric = "proof_and_exact_final_eos"
        for control in (ANCHOR, REVERSE):
            decisions = [(row["arms"][FORWARD][metric], row["arms"][control][metric]) for row in rows.values()
                         if not row["draft_matches_target"]]
            pairs[control] = {"gained": sum(a and not b for a,b in decisions),
                              "lost": sum(b and not a for a,b in decisions)}
        aligned_losses = sum(row["arms"][ANCHOR]["exact_single_final_eos"]
                             and not row["arms"][FORWARD]["exact_single_final_eos"]
                             for row in rows.values() if row["draft_matches_target"])
        gate = all(fresh[FORWARD][metric] >= fresh[control][metric]+2 for control in (ANCHOR, REVERSE)) and not aligned_losses
        pairs["lost_anchor_aligned"] = aligned_losses
    output = {"protocol_sha256": sha(LOCK), "construction_sha256": sha(BUILD), "mode": mode, "counts": counts,
              "sums": totals, "pairs": pairs, "rows": split_rows, "protection_gate": gate}
    write_json(REPORT / f"{mode}_result.json", output)
    print(mode, totals, "gate", gate, pairs, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "construct", "run", "report"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--mode", choices=("history", "free"), default="history")
    cli.add_argument("--gpu", type=int, choices=(0, 1))
    args = cli.parse_args()
    plan = freeze()
    if args.action in {"construct", "run"}:
        if args.gpu is None:
            cli.error("Use one of the two registered GPUs")
        lease = row_study.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            torch.cuda.set_device(args.gpu)
            torch.backends.cuda.matmul.allow_tf32 = False
            if args.action == "construct":
                construct(plan, args.gpu)
            else:
                generate(plan, args.role, args.mode, args.gpu)
    elif args.action == "report":
        report(plan, args.mode)
