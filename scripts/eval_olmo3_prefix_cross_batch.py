"""Cold B1/B4/B8 stability audit of two fixed OLMo3 BF16 checkpoints."""

import argparse
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_masked_probability_qk as panel
from scripts.ifeval_run import sha, verify, write_json

BASE = panel.BASE
REPORT, WORK = panel.REPORT / "prefix_cross_batch", panel.WORK / "prefix_cross_batch"
LOCK = REPORT / "protocol.json"
ROLES = ("mixed", "prefix_posterior")
SHAPES = (1, 4, 8)
DOMAINS = ("code", "math")
OFFSETS = (0, 1, 16, 64, 256)


def freeze():
    if LOCK.is_file():
        p = panel.fit.read(LOCK)
        for name, digest in p["pins"].items():
            verify(name, digest)
        return p
    p = panel.get_panel()
    paths = [Path(__file__), panel.LOCK, panel.REVIEW, Path(panel.__file__), Path(BASE.__file__),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
             Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
             Path(BASE.scoring.__file__)]
    archives, models = {}, {}
    for role in ROLES:
        archives[role] = {}
        for domain in DOMAINS:
            receipt = panel.REPORT / f"{role}_{domain}_completion.json"
            archived = panel.fit.read(receipt)
            verify(panel.LOCK, archived["protocol_sha256"])
            verify(archived["raw_path"], archived["raw_sha256"])
            if role in models and models[role] != archived["model"]:
                raise ValueError("Historical B8 model varied by domain")
            models[role] = archived["model"]
            archives[role][domain] = archived
            paths.append(receipt)
    if models["mixed"] != p["models"]["mixed"]:
        raise ValueError("Mixed B8 is not the exact registered interpolation")
    record = {"pins": {str(p): sha(p) for p in paths}, "panel_case_sha256": p["case_sha256"],
              "models": models, "archived_b8": archives, "caps": p["caps"], "stops": p["stops"],
              "batches": list(SHAPES), "fixed_logit_offsets_zero_based": list(OFFSETS),
              "seed": 202612207919, "draws": 20000,
              "scope": "Reopened prior 64-case panel for evaluation only. The exact mixed parent and the fixed "
                       "posterior writeback retain all their physical weights, prompt IDs, native layered RoPE, "
                       "greedy decoding, EOS and score rules. Only decoder batch and native queue occupancy vary.",
              "diagnostic": "At fixed offsets and each first natural disagreement with B8, retain real BF16 "
                            "logit vectors. Instrumented B8 reconstructs the same queue, then must reproduce "
                            "the full archived trajectories before any fork is attributed to batch shape."}
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    write_json(LOCK, record)
    return record


def first_action(reference, offset, eos):
    tokens = reference["tokens"]
    if offset < len(tokens):
        return (tokens[offset],)
    if offset == len(tokens) and reference["finish"] == "eos":
        active_stop = reference.get("eos_id")
        return (active_stop,) if active_stop is not None else tuple(eos)
    return ()


class WitnessDecoder(Decoder):
    """Keep the actual logits of the stock-shaped greedy step and prefill."""

    def __init__(self, model, batch, context, cases, stops, cap, references, requests):
        self.ids = {tuple(q["input_ids"]): q["id"] for q in cases}
        self.active = [None for _ in range(batch)]
        self.offset = [0 for _ in range(batch)]
        self.previous = [None for _ in range(batch)]
        self.stops = stops
        self.cap = cap
        self.references = references
        self.requests = requests
        self.forks = {name: {} for name in references}
        self.snapshots = {}
        self.eos = {}
        super().__init__(model, batch=batch, context=context, graph=True)

    def _step(self):
        self.actual_logits = self.forward(self.token, self.slots, self.position)
        return self.actual_logits.argmax(-1)

    def witness(self, slot, winner, scores):
        case = self.active[slot]
        offset = self.offset[slot]
        capture = offset in OFFSETS or offset in self.requests.get(case, ())
        for name, tracks in self.references.items():
            if case in self.forks[name]:
                continue
            expected = first_action(tracks[case], offset, self.stops)
            if not expected:
                raise ValueError(f"Reached beyond a reference cap before disagreement: {case}/{offset}")
            if winner not in expected:
                self.forks[name][case] = {"offset": offset, "winner": winner, "reference_allowed": list(expected)}
                capture = True
        if capture:
            self.snapshots[f"{case}@{offset}"] = scores.detach().cpu().contiguous()
        self.previous[slot] = winner
        if winner in self.stops or offset + 1 == self.cap:
            self.active[slot] = None
            if winner in self.stops:
                self.eos[case] = winner

    def prefill(self, seq, slots):
        logits = super().prefill(seq, slots)
        winners = logits.argmax(dim=-1).tolist()
        for prompt, lane, winner, scores in zip(seq, slots, winners, logits, strict=True):
            if self.active[lane] is not None:
                raise ValueError("Prefill reused a live diagnostic slot")
            self.active[lane] = self.ids[tuple(prompt)]
            self.offset[lane] = 0
            self.witness(lane, winner, scores)
        return logits

    def step(self, tokens, lengths):
        winners = super().step(tokens, lengths)
        for lane, case in enumerate(self.active):
            if case is None:
                continue
            if tokens[lane] != self.previous[lane]:
                raise ValueError("The observed decode prefix differs from the real queue state")
            self.offset[lane] += 1
            self.witness(lane, winners[lane], self.actual_logits[lane])
        return winners


def archived(p, role, domain):
    receipt = p["archived_b8"][role][domain]
    verify(receipt["raw_path"], receipt["raw_sha256"])
    return {row["id"]: row for row in panel.fit.read(Path(receipt["raw_path"]))["rows"]}


def locations(role, domain, batch):
    label = f"{role}_{domain}_b{batch}"
    return WORK / f"{label}.json", WORK / f"{label}_logits.safetensors", REPORT / f"{label}_completion.json"


def read_arm(role, domain, batch):
    raw, logits, witness = locations(role, domain, batch)
    receipt = panel.fit.read(witness)
    verify(LOCK, receipt["protocol_sha256"])
    verify(raw, receipt["raw_sha256"])
    verify(logits, receipt["logits_sha256"])
    return panel.fit.read(raw)


def requests_for_replay(role, domain):
    probes = {}
    for batch in (1, 4):
        arm = read_arm(role, domain, batch)
        for key, f in arm["forks"]["b8"].items():
            probes.setdefault(key, set()).add(f["offset"])
    return probes


@torch.inference_mode()
def run(role, batch, device, domain_only):
    p = freeze()
    panel.get_panel()
    verify(panel.CASES, p["panel_case_sha256"])
    paths = p["models"][role]
    model_path = Path(paths["path"])
    for shard, digest in paths["shards"].items():
        verify(model_path / shard, digest)
    canonical = Path(p["models"]["mixed"]["path"])
    for name in ("config.json", "tokenizer.json"):
        verify(model_path / name, sha(canonical / name))
    net = BASE.common.load_model(model_path, device)
    if sum(x.numel() for x in net.parameters()) != BASE.PARAMETERS:
        raise ValueError("Cold task variant has unexpected capacity")
    tok = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    cases = panel.fit.read(panel.CASES)
    for domain in (domain_only,) if domain_only else DOMAINS:
        raw, logits, witness = locations(role, domain, batch)
        if witness.is_file():
            read_arm(role, domain, batch)
            continue
        start = monotonic()
        archive = archived(p, role, domain)
        refs = {"b8": archive} if batch != 8 else {}
        if batch == 1:
            arm = read_arm(role, domain, 4)
            refs["b4"] = {q["id"]: q for q in arm["rows"]}
        requests = requests_for_replay(role, domain) if batch == 8 else {}
        cap = p["caps"][domain]
        cohort = cases[domain]
        context = ((cap + max(len(row["input_ids"]) for row in cohort) + 127) // 128) * 128
        sequence = [(row, row["input_ids"], cap) for row in cohort]
        text_witness = BASE.common.WitnessTokenizer(tok)
        output = []
        print("start", role, domain, batch, len(cohort), flush=True)
        with decoder_layer_rope():
            graph = WitnessDecoder(net, batch, context, cohort, p["stops"], cap, refs, requests)
            for row, text, count, finish in graph.generate(sequence, p["stops"], text_witness, lambda *_: False):
                tokens = list(text_witness.ids)
                if len(tokens) != count or text != tok.decode(tokens, skip_special_tokens=False):
                    raise ValueError("Physical decode witness differs from scored response")
                if (finish == "eos") != (row["id"] in graph.eos):
                    raise ValueError("Instrumented EOS disagrees with native generation")
                correct, label = BASE.score(domain, row, text)
                output.append({"id": row["id"], "tokens": tokens, "finish": finish, "score": label,
                               "correct": correct, "strict": correct and finish == "eos", "eos_id": graph.eos.get(row["id"])})
        if sorted(q["id"] for q in output) != sorted(archive):
            raise ValueError("Comparison did not cover all sealed prompt IDs")
        equal = sum(all(row[k] == archive[row["id"]][k] for k in ("tokens", "finish", "strict", "correct"))
                    for row in output)
        if batch == 8 and equal != len(output):
            print(f"B8 exact audit replay reproduced {equal}/{len(output)} archived rows", flush=True)
        save_file(graph.snapshots, logits, metadata={"format": "pt"})
        panel.prior.reserved.write_private(raw, {"rows": output, "forks": graph.forks,
                                                "b8_archive_exact_rows": equal, "n": len(output)})
        write_json(witness, {"protocol_sha256": sha(LOCK), "model": paths, "batch": batch, "domain": domain,
                             "role": role, "n": len(output), "raw_sha256": sha(raw), "logits_sha256": sha(logits),
                             "raw_path": str(raw), "logit_path": str(logits), "archived_b8_exact_rows": equal,
                             "wall_seconds": monotonic() - start})
        print("complete", role, domain, batch, sum(q["strict"] for q in output), "same as B8", equal,
              "wall s", round(monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--batch", choices=SHAPES, type=int)
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(LOCK, sha(LOCK))
    elif args.role is None or args.batch is None:
        parser.error("run requires --role and --batch")
    else:
        run(args.role, args.batch, args.device, args.domain)
