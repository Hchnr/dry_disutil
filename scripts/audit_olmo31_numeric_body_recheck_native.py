"""Measure physical static-body logits at a certified cache position."""

import fcntl
from pathlib import Path

import torch

from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import eval_olmo31_numeric_body_recheck as study
from scripts.ifeval_run import sha, verify, write_json

LOCK = study.REPORT / "native_probe_protocol.json"
OUT = study.REPORT / "native_probe_result.json"
CASES = study.WORK / "logit_cases.json"
ROWS = study.WORK / "logits.pt"


def freeze(tok):
    if LOCK.exists():
        v = study.READ(LOCK)
        verify(CASES, v["rows_sha256"])
        for key, digest in v["pins"].items():
            verify(key, digest)
        return study.READ(CASES)
    cases = study.READ(study.CASES)
    source_plan = study.recheck.freeze()
    role = study.arithmetic.DONOR
    with study.recheck.isolated():
        raw = study.arithmetic.packet(source_plan, role, "replayed_confirm")["operator"]
    prior = {q["id"]: q for q in study.READ(study.arithmetic.CASES)["confirm"]}
    observed = []
    for i, nid in enumerate(study.REAL):
        q = prior[nid]
        tokens = raw[nid]["tokens"]
        text = tok.decode(tokens, skip_special_tokens=False)
        eqs = study.arithmetic.semantic(text, q)["equations"]
        if not eqs or eqs[0]["sign"] == q["sign"]:
            raise ValueError("The original trajectory no longer begins with the wrong operation")
        correct = next(e for e in eqs[1:] if e["true_equality"] and e["sign"] == q["sign"])
        for kind, field in (("operator", "op_end"), ("rhs", "end")):
            pos = study.arithmetic.cut_for(tok, tokens, correct[field])-1
            true = tok.decode(tokens[pos:pos+1], skip_special_tokens=False)
            if kind == "operator":
                symbol = true.strip()
                expected = "+" if q["sign"] > 0 else "-"
                if study.arithmetic.OPS.get(symbol) != expected:
                    raise ValueError("The later correction does not expose a single-token operator")
                foil = true.replace(symbol, "-" if expected == "+" else "+")
            else:
                if true.strip() != q["answer"]:
                    raise ValueError("The later exact integer is not one token")
                foil = true.replace(q["answer"], q["alternate"])
            ids = tok.encode(foil, add_special_tokens=False).ids
            if len(ids) != 1 or tok.decode(ids, skip_special_tokens=False) != foil:
                raise ValueError("The numerical alternative at this exact step must be one token")
            observed.append(q | {"id": f"numeric-body/correction/{i}/{kind}", "probe": kind,
                                 "draft_tokens": tokens[:pos], "target": tokens[pos], "foil": ids[0]})
    cases["observed_correction"] = observed
    refs = (Path(__file__), study.LOCK, study.BUILD, study.CASES, study.recheck.LOCK,
            study.recheck.REPORT / "code_replayed_confirm.json",
            study.REPORT / "forward_history_fresh_all.json", study.REPORT / "reverse_history_fresh_all.json")
    study.PRIVATE(CASES, cases)
    write_json(LOCK, {"pins": {str(f): sha(f) for f in refs}, "rows_sha256": sha(CASES),
                     "scope": "Post-score same-history first free logits and four later Code repair positions. "
                              "No candidate selection or weight changes follow this diagnostic."})
    return cases


class TraceDraft(study.CertifiedDraft):
    complete_logits = None

    def choice(self, winner, logits):
        if len(self.emitted) == len(self.forced_tokens):
            self.complete_logits = logits.detach().float().cpu().clone()
        return super().choice(winner, logits)


@torch.inference_mode()
def logits(model, tok, plan, cases):
    native = study.native
    width, context, _ = native.layout(study.GROUP, plan)
    recorded = {}
    with native.decoder_layer_rope():
        decoder = SpliceDecoder(model, batch=plan["batch"], physical_batch=plan["batch"],
                                max_prompt=width, context=context)
        for group, specs in cases.items():
            for start in range(0, len(specs), plan["batch"]):
                part = specs[start:start+plan["batch"]]
                splices = {q["id"]: TraceDraft(forced_tokens=tuple(q["draft_tokens"])) for q in part}
                decoder.register_splices(list(splices.values()))
                witness = native.BASE.common.WitnessTokenizer(tok)
                tasks = [(q, q["input_ids"], len(q["draft_tokens"])+1) for q in part]
                for q, text, n_tokens, _ in decoder.generate(tasks, plan["stops"], witness, lambda *_: False):
                    emitted = list(witness.ids)
                    z = splices[q["id"]]
                    if (len(emitted) != n_tokens or text != tok.decode(emitted, skip_special_tokens=False)
                            or emitted[:len(q["draft_tokens"])] != q["draft_tokens"]
                            or z.complete_logits is None or z.first_free != int(z.complete_logits.argmax())):
                        raise ValueError("Exact recorded prefix and first native action did not replay")
                    recorded[q["id"]] = z.complete_logits
            print("matched first free logits", group, len(specs), flush=True)
    return recorded


def load_target(spec):
    root = Path(spec["path"])
    shard = study.READ(root / study.INDEX)["weight_map"][study.KEY]
    verify(root / shard, spec["shards"][shard])
    with study.safe_open(root / shard, framework="pt", device="cpu") as f:
        return f.get_tensor(study.KEY)


@torch.inference_mode()
def run():
    p = study.freeze()
    device = torch.device("cuda:1")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    specs = study.sources(p)
    net, tok = study.native.open_model(study.ANCHOR, device, p)
    cases = freeze(tok)
    weight = net.get_parameter(study.KEY)
    actual = {study.ANCHOR: logits(net, tok, p, cases)}
    for arm in (study.FORWARD, study.REVERSE):
        weight.copy_(load_target(specs[arm]))
        actual[arm] = logits(net, tok, p, cases)
    torch.save(actual, ROWS)
    rows = {}
    for group, sequence in cases.items():
        rows[group] = {}
        cache = {arm: study.load(p, arm, "history", group, "all") for arm in actual} if group != "observed_correction" else {}
        for q in sequence:
            key = q["id"]
            original = actual[study.ANCHOR][key]
            old_lp = original.double().log_softmax(0)
            line = {"probe": q.get("probe", "first_free_after_draft")}
            for arm, by_case in actual.items():
                z = by_case[key]
                top = int(z.argmax())
                lp = z.double().log_softmax(0)
                first_parity = None
                if arm in cache:
                    k = len(q["draft_tokens"])
                    tail = cache[arm][key]["tokens"][k:k+1]
                    first_parity = tail == [top] or (tail == [] and top in p["stops"])
                line[arm] = {"token": top, "surface": tok.decode([top], skip_special_tokens=False),
                             "margin": float(z[q["target"]] - z[q["foil"]]) if "target" in q else None,
                             "argmax_flip": top != int(original.argmax()),
                             "max_absolute_logit_shift": float((z-original).abs().max()),
                             "symmetric_kl": float(.5 * ((old_lp.exp()-lp.exp())*(old_lp-lp)).sum()),
                             "matches_complete_native_receipt": first_parity}
            rows[group][key] = line
    write_json(OUT, {"protocol_sha256": sha(LOCK), "full_logits": str(ROWS), "full_logits_sha256": sha(ROWS), "rows": rows})
    print({group: {arm: sum(q[arm]["argmax_flip"] for q in entries.values())
                   for arm in (study.FORWARD, study.REVERSE)}
           for group, entries in rows.items()}, flush=True)


if __name__ == "__main__":
    lease = study.row_study.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent / "cuda1.lease"
    with lease.open("a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        run()
