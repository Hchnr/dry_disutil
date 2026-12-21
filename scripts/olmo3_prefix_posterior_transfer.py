"""Capture same-prefix teacher distributions and compile a fixed native readout."""

import argparse
import fcntl
import hashlib
import math
import statistics
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_think_complementarity as prior
from scripts import eval_olmo3_think_reserved_panel as reserved
from scripts import olmo3_rope_rms_preserving_fusion as physical
from scripts import olmo3_swiglu_moment_interpolation as base
from scripts.ifeval_run import sha, verify, write_json

REPORT = prior.REPORT / "prefix_posterior_transfer"
WORK = prior.WORK / "prefix_posterior_transfer"
LOCK = REPORT / "protocol.json"
CASES = WORK / "development_paths.json"
CLOSED = prior.REPORT / "closed_code_protocol.json"
DOMAIN_NAMES = ("math", "code")
ROLE_NAMES = ("anchor", "think", "mixed")
FITTED = ("posterior", "static")
PRIORS = {"math": .75, "code": .25}
ACTION_LIMITS = {"fit": 192, "monitor": 128}
MAX_CONTEXT = 512
TOP = 48
RIDGE = .12
CLIP = .65
MAX_RELATIVE_DOSE = .002
READOUT = "lm_head.weight"


def archive(domain, role):
    if role == "mixed":
        return base.reference.WORK / "anchor_alias_rows" / f"interpolate_75_{domain}.json"
    if role == "anchor":
        return prior.WORK / "dense_student_comparison" / f"anchor_{domain}.json"
    return prior.WORK / ("think_shared_math.json" if domain == "math" else "think_closed_code.json")


def key(case, domain):
    value = f"prefix-posterior-v1|{domain}|{case['id']}".encode()
    return hashlib.sha256(value).hexdigest()


def freeze():
    if LOCK.exists():
        plan = prior.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        verify(CASES, plan["sealed_development_paths_sha256"])
        return plan
    source = base.freeze()
    math_cases = prior.read(prior.LOCK)["rows"]["math"]
    code_cases = prior.read(CLOSED)["rows"]
    official = {"math": math_cases, "code": code_cases}
    docs = [Path(__file__), prior.LOCK, CLOSED, base.LOCK, Path(prior.__file__),
            Path("src/drydistill/olmo_decode.py")]
    paths = []
    chosen = {}
    for d in DOMAIN_NAMES:
        names = {r: archive(d, r) for r in ROLE_NAMES}
        docs.extend(names.values())
        starts = {r: {x["id"]: x for x in prior.read(path)["rows"]} for r, path in names.items()}
        eligible = [row for row in official[d] if not reserved.OUT_OF_SCOPE.search(row["question"])]
        ordered = sorted(eligible, key=lambda q: key(q, d))[:10]
        if len(ordered) != 10:
            raise ValueError("Insufficient approved development cases")
        chosen[d] = {}
        for i, row in enumerate(ordered):
            if len(row["input_ids"]) + ACTION_LIMITS["fit"] >= MAX_CONTEXT:
                raise ValueError("Development prefix exceeds the frozen native context")
            group = "fit" if i < 6 else "monitor"
            chosen[d][row["id"]] = group
            seen = {}
            for r in ROLE_NAMES:
                trace = starts[r][row["id"]]
                limit = ACTION_LIMITS[group]
                tokens = tuple(trace["tokens"][:limit])
                if len(tokens) < 2:
                    raise ValueError("Expected a nonempty native continuation prefix")
                item = seen.setdefault(tokens, [])
                item.append(r)
            for tokens, origins in seen.items():
                path_id = f"path_{len(paths):04d}"
                paths.append({"path_id": path_id, "case_id": row["id"], "cohort": group, "domain": d,
                              "input_ids": row["input_ids"], "actions": list(tokens), "origins": origins})
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    reserved.write_private(CASES, paths)
    p = {"pins": {str(p): sha(p) for p in docs}, "sources": source["sources"], "parameters": source["parameters"],
         "split": chosen, "sealed_development_paths_sha256": sha(CASES), "prior_anchor_by_domain": PRIORS,
         "full_prefix_replays_per_checkpoint": len(paths),
         "input_token_positions_per_checkpoint": sum(len(x["input_ids"]) + len(x["actions"]) for x in paths),
         "fit_token_positions_per_checkpoint": sum(len(x["input_ids"]) + len(x["actions"]) for x in paths
                                                   if x["cohort"] == "fit"),
         "action_limits": ACTION_LIMITS, "top_tokens": TOP, "ridge_relative_to_gram_trace": RIDGE,
         "maximum_target_log_odds_adjustment": CLIP, "maximum_relative_readout_dose": MAX_RELATIVE_DOSE,
         "scope": "Fit to prefixes from three previously archived exposed trajectories per case, after "
                  "assigning fit and monitor by question hash. Posterior weights use likelihood only "
                  "from already emitted actions and an ex ante math/code prior. Both students use the "
                  "same states, vocabulary support, variance scale and physical readout dose; the "
                  "control holds the same prior fixed along the trajectory. No parameter updates "
                  "outside the native readout or newly generated teacher samples during fitting."}
    write_json(LOCK, p)
    print("frozen development", p["full_prefix_replays_per_checkpoint"], p["fit_token_positions_per_checkpoint"],
          p["input_token_positions_per_checkpoint"], flush=True)
    return p


def tape_paths(role):
    return WORK / f"{role}_tape.safetensors", REPORT / f"{role}_tape.json"


@torch.inference_mode()
def capture(p, role, gpu):
    tape, receipt = tape_paths(role)
    if receipt.exists():
        existing = prior.read(receipt)
        verify(LOCK, existing["protocol_sha256"])
        verify(tape, existing["tape_sha256"])
        return
    model_spec = p["sources"][role]
    checkpoint = Path(model_spec["path"])
    for file, digest in model_spec["shards"].items():
        verify(checkpoint / file, digest)
    tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    canonical = Tokenizer.from_file(str(Path(p["sources"]["mixed"]["path"]) / "tokenizer.json"))
    stops = prior.read(prior.LOCK)["stops"]
    if any(tok.id_to_token(i) != canonical.id_to_token(i) for i in stops):
        raise ValueError("The endpoints changed special-token identity")
    q = prior.read(CASES)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")

    found = {}
    observed_own, n_own, n_positions = 0, 0, 0
    lease_path = WORK.parent.parent / f"cuda{gpu}.lease"
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        model = prior.common.load_model(checkpoint, device)
        if sum(x.numel() for x in model.parameters()) != p["parameters"]:
            raise ValueError("Wrong physical checkpoint dimension")
        stash = []

        def save_hidden(_module, arguments):
            stash.append(arguments[0].cpu().contiguous())

        with ExitStack() as hooks, decoder_layer_rope():
            if role == "mixed":
                hooks.callback(model.lm_head.register_forward_pre_hook(save_hidden).remove)
            decoder = Decoder(model, batch=1, context=MAX_CONTEXT, graph=False)
            slot = torch.zeros(1, dtype=torch.int32, device=device)
            for item in q:
                actions = item["actions"]
                ids = torch.tensor([item["input_ids"] + actions], device=device)
                positions = torch.arange(len(item["input_ids"]) - 1, ids.shape[-1], device=device)
                stash.clear()
                logits = decoder.forward(ids, slot, slot, positions)
                if logits.shape != (len(actions) + 1, model.config.vocab_size):
                    raise ValueError("The native prefix replay returned the wrong positions")
                name = item["path_id"]
                found[f"{name}.logits"] = logits.cpu().contiguous()
                if role in item["origins"]:
                    labels = torch.tensor(actions, device=device)
                    observed_own += int(logits[:-1].argmax(1).eq(labels).sum())
                    n_own += len(actions)
                if role == "mixed":
                    if len(stash) != 1 or stash[0].shape[0] != len(logits):
                        raise ValueError("Unexpected native head input geometry")
                    found[f"{name}.hidden"] = stash[0]
                n_positions += ids.shape[-1]
        print(role, "native prefix replay", len(q), n_positions, observed_own, n_own, flush=True)

    temp = tape.with_suffix(".staged.safetensors")
    save_file(found, temp)
    temp.rename(tape)
    write_json(receipt, {"protocol_sha256": sha(LOCK), "role": role, "tape_sha256": sha(tape),
                         "prefixes": len(q), "body_forward_positions": n_positions,
                         "own_archived_matching_greedy_actions": observed_own, "own_archived_actions": n_own,
                         "logit_rows": sum(len(x["actions"]) + 1 for x in q)})


def prefix_posterior(log_anchor, log_think, actions, probability):
    a = log_anchor.gather(1, actions[:, None]).squeeze(1)
    t = log_think.gather(1, actions[:, None]).squeeze(1)
    zero = torch.zeros(1, dtype=a.dtype, device=a.device)
    odds = math.log(probability / (1 - probability)) + torch.cat((zero, (a - t).cumsum(0)))
    return -torch.nn.functional.softplus(-odds), -torch.nn.functional.softplus(odds)


def mix(a, b, lp, lq):
    return torch.logaddexp(a + lp, b + lq)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze")
    cap = sub.add_parser("capture")
    cap.add_argument("role", choices=ROLE_NAMES)
    cap.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "capture":
        capture(plan, args.role, args.gpu)
