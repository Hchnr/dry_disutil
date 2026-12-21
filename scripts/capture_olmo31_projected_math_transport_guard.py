"""Capture only archived development arithmetic on two unchanged compact parents."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.width_search import load_variable
from scripts import capture_olmo31_program_guard_arithmetic as earlier
from scripts import fit_olmo31_projected_math_axes as projection
from scripts import olmo31_long_math_guard as capture
from scripts import olmo31_natural_arithmetic_closure_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = projection.REPORT / "margin_transport"
WORK = projection.WORK / "margin_transport"
LOCK, CASES = REPORT / "source_protocol.json", WORK / "development_cases.json"
REPO = Path("reports/delta_geometry")
ARCHIVED = REPO / "olmo31_ffn_tie_rounding/teacher_branch/natural_arithmetic_closure/protocol.json"
PARENTS = {
    "compact": REPO / "olmo31_native_math_holdout/role_readout_fit_compact/model.json",
    "larger": REPO / "olmo31_arithmetic_joint_holdout/larger_compact/model.json",
}
SHAPE, GROUPS = earlier.SHAPE, earlier.GROUPS
READ, SAVE = capture.READ, capture.SAVE


def freeze():
    archived = READ(ARCHIVED)
    receipt = READ(projection.RESULT)
    verify(projection.LOCK, receipt["protocol_sha256"])
    if not receipt["admitted"]:
        raise ValueError("A previously admitted projected source is required")
    author_path = Path(author.__file__)
    archived_author = [value for name, value in archived["pins"].items() if Path(name).name == author_path.name]
    if len(archived_author) != 1:
        raise ValueError("The original arithmetic-closure author source is not pinned")
    verify(author_path, archived_author[0])
    shapes = {role: READ(path)["model"] for role, path in PARENTS.items()}
    if len({s["metadata"]["tokenizer.json"] for s in shapes.values()}) != 1:
        raise ValueError("The compact parents must use identical tokenizer bytes")
    tok_file = Path(shapes["compact"]["path"]) / "tokenizer.json"
    verify(tok_file, shapes["compact"]["metadata"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(tok_file))
    candidates = author.rows("dev")
    if len(candidates) != archived["inventory"]["dev"] or not all("/dev/" in q["id"] for q in candidates):
        raise ValueError("The archived development pool changed or includes confirmation rows")

    def order(case):
        return hashlib.sha256(("margin-transport-archive-v1/" + case["id"]).encode()).digest()

    chosen = []
    for family in author.FAMILIES:
        chosen.extend(sorted((q for q in candidates if q["family"] == family), key=order)[:4])
    chosen.sort(key=order)
    if len(chosen) != 24 or len({q["id"] for q in chosen}) != 24:
        raise ValueError("Expected four archived development questions in each of six families")
    rows = {g: [] for g in GROUPS}
    scorer = capture.public.public_math.evaluation.native.official
    for group in GROUPS:
        for case in chosen:
            prompt = earlier.TEMPLATES[group].format(question=case["question"])
            ids = tok.encode(prompt, add_special_tokens=False).ids
            answer = scorer.judge(group, case, "Answer: " + case["answer"])
            if not ids or len(ids) > SHAPE["prompt_width"] or not answer["correct"]:
                raise ValueError("The frozen math scorer or tokenizer rejected an archived development item")
            rows[group].append(case | {"input_ids": ids, "prompt": prompt})
    pins = (Path(__file__), ARCHIVED, author_path, projection.LOCK, projection.RESULT,
            Path(earlier.__file__), Path(capture.__file__), Path("src/drydistill/width_search.py"),
            Path("src/drydistill/olmo_fixed_shape_decode.py"), *PARENTS.values())
    plan = {"pins": {str(path): sha(path) for path in pins}, "sources": shapes, "batch": 8,
            "shape": SHAPE, "stops": archived["stops"], "support": receipt["support"],
            "groups": list(GROUPS), "questions": len(chosen),
            "scope": "Old published arithmetic-closure development only, in two predeclared neutral wordings. "
                     "Capture natural trajectories on both physically pinned unmodified compact parents. "
                     "Only exact-answer naturally completed paths become hard fitting guards. "
                     "No originally frozen evaluation IDs, model predictions or labels enter this bank."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            saved = READ(LOCK)
            verify(CASES, saved["cases_sha256"])
            if saved != plan | {"cases_sha256": sha(CASES)} or READ(CASES) != rows:
                raise ValueError("The compact arithmetic transport guard contract changed")
            return saved, rows
        SAVE(CASES, rows)
        plan["cases_sha256"] = sha(CASES)
        write_json(LOCK, plan)
    return plan, rows


def record(plan, role, group, rows):
    target = REPORT / f"{role}_{group}_capture.json"
    if target.exists():
        existing = READ(target)
        verify(LOCK, existing["protocol_sha256"])
        verify(existing["bundle"], existing["bundle_sha256"])
        verify(existing["raw"], existing["raw_sha256"])
        return
    spec = plan["sources"][role]
    root = Path(spec["path"])
    for name, digest in (spec["shards"] | spec["metadata"]).items():
        verify(root / name, digest)
    width = plan["batch"]
    shape = plan["shape"]
    gpu = {"compact": 4, "larger": 5}[role]
    native = capture.public.public_math.evaluation.native
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    lease_path = native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    expected_support = torch.tensor(plan["support"], device=device)
    states, competitors, raw, spans = [], [], [], []
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        net = load_variable(root, device)
        if sum(q.numel() for q in net.parameters()) != spec["parameters"] or net.lm_head.weight.dtype != torch.bfloat16:
            raise ValueError("Unmodified native compact source changed its physical parameter inventory")
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        cache = []
        with decoder_layer_rope(), net.lm_head.register_forward_pre_hook(lambda _, args: cache.append(args[0])):
            decoder = capture.NativeTrajectoryCapture(net, width, shape, expected_support, cache)
            for offset in range(0, len(rows), width):
                block = rows[offset:offset + width]
                decoder.begin()
                wrap = native.official.BASE.common.WitnessTokenizer(tok)
                slot = {q["id"]: i for i, q in enumerate(block)}
                queues = [(q, q["input_ids"], shape["cap"]) for q in block]
                for row, text, count, finish in decoder.generate(queues, plan["stops"], wrap, lambda *_: False):
                    tokens = list(wrap.ids)
                    if len(tokens) != count or tok.decode(tokens, skip_special_tokens=False) != text:
                        raise ValueError("Natural BF16 IDs disagree with emitted text")
                    grade = native.official.judge(group, row, text)
                    strict = grade["correct"] and finish == "eos"
                    raw.append({"id": row["id"], "tokens": tokens, "finish": finish, "strict": strict, **grade})
                    if strict:
                        index = slot[row["id"]]
                        hidden = torch.stack(decoder.states[index]).cpu()
                        related = torch.stack(decoder.decisions[index]).cpu()
                        choices = related[:, -4].long().tolist()
                        if choices[:-1] != tokens or choices[-1] not in plan["stops"]:
                            raise ValueError("Expected the exact delivered token and native EOS tape")
                        if len(hidden) != len(related) or hidden.dtype != torch.bfloat16:
                            raise ValueError("Unexpected captured compact head features")
                        spans.append({"id": row["id"], "states": len(hidden), "strict": True, "finish": finish,
                                      "offset": sum(len(v) for v in states), "family": row["family"]})
                        states.append(hidden)
                        competitors.append(related)
                print(role, group, offset + len(block), "strict", len(spans), flush=True)
    if len(raw) != len(rows) or not states:
        raise ValueError("Incomplete compact arithmetic development capture")
    bundle, out = WORK / f"{role}_{group}.safetensors", WORK / f"{role}_{group}.json"
    save_file({"hidden": torch.cat(states), "related": torch.cat(competitors)}, str(bundle),
              metadata={"protocol_sha256": sha(LOCK), "role": role, "group": group})
    bundle.chmod(0o600)
    SAVE(out, raw)
    write_json(target, {"protocol_sha256": sha(LOCK), "bundle": str(bundle), "bundle_sha256": sha(bundle),
                        "raw": str(out), "raw_sha256": sha(out), "spans": spans, "role": role, "group": group,
                        "model": spec, "strict_trajectories": len(spans), "total_trajectories": len(raw),
                        "strict_states": sum(x["states"] for x in spans)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *PARENTS))
    cli.add_argument("--group", choices=GROUPS)
    args = cli.parse_args()
    p, r = freeze()
    if args.role == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    else:
        for group in ((args.group,) if args.group else GROUPS):
            with torch.inference_mode():
                record(p, args.role, group, r[group])
