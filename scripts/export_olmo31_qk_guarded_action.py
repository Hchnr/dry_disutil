"""Protect measured local attention KL when following the readout adjoint."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from scripts import calibrate_olmo31_qk_plane_exchange as c
from scripts import export_olmo31_qk_plane_exchange as exchange
from scripts.ifeval_run import sha, verify, write_json

ROLE = "tail_qk_guarded_exchange"
REPORT, WORK = c.REPORT / "guarded", c.WORK / "guarded"
LOCK, MASKS, RECEIPT = (REPORT / n for n in ("protocol.json", "exchanges.json", "checkpoints.json"))


def freeze():
    selected = c.READ(c.MASKS)
    verify(exchange.SELECTION_LOCK, selected["selection_protocol_sha256"])
    diagnostic = c.REPORT / "local_tradeoff.json"
    verify(c.MASKS, c.READ(diagnostic)["choices_sha256"])
    spec = {"pins": {str(p): sha(p) for p in (Path(__file__), c.LOCK, c.MASKS, exchange.SELECTION_LOCK, diagnostic)},
            "scope": "Post-fit diagnosis of local development KL, before held score inspection. Preserve the "
                     "same 256 layer/head quotas, exact support count, RMS rank and eight archived fit histories. "
                     "Use the top six candidates on each side of each existing scoring rule. Where the original "
                     "local-KL exchange improves a domain's exact replay KL, require at least half that gain. "
                     "Where it worsens KL, require no further deterioration. Maximize worst-domain/proportionate "
                     "action gain subject to both restrictions. The original local-KL option is always included.",
            "retain_fraction_of_positive_kl_gain": .5, "shortlist_each_side": 6}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and c.READ(LOCK) != spec:
        raise ValueError("The separate guard rule changed after freezing")
    if not LOCK.exists():
        write_json(LOCK, spec)
    return spec


@torch.inference_mode()
def guarded_selection(original, cfg, spec, device):
    settings = c.READ(exchange.SELECTION_LOCK)
    modified = original | {"shortlist_each_side": spec["shortlist_each_side"]}
    shortlist, norm = exchange.find_shortlist(modified, settings, cfg)
    controls = {(x["layer"], x["head"]): (x["restore"], x["evict"])
                for x in c.READ(c.MASKS)["exchanges"][c.SOURCE_ROLES[1]]}
    options = {(i, h): sorted(set(pairs) | {controls[i, h]})
               for i, heads in shortlist.items() for h, pairs in heads.items()}
    if set(options) != set(controls):
        raise ValueError("A guarded selection changed the exact 256-head matched quota")
    totals = [{k: torch.zeros((len(v), 2), dtype=torch.float64) for k, v in options.items()} for _ in c.DOMAINS]
    for domain_i, domain in enumerate(c.DOMAINS):
        for item in settings["records"][domain]:
            verify(item["path"], item["sha256"])
            with safe_open(item["path"], framework="pt", device="cpu") as tape:
                queries = tape.get_tensor("queries")
                for layer, heads in shortlist.items():
                    names = ("q", "k", "restoreq", "restorek", "denseq", "densek", "v", "reverse", "geometry")
                    source = {k: tape.get_tensor(f"{layer}/{k}") for k in names}
                    z, current, target, value, _, scale = c.distribution(source, queries, device)
                    for head in heads:
                        slot = (layer, head)
                        effect = exchange.exact_softmax_swaps(z, current, target, value, scale, head, options[slot])
                        effect[:, 0] /= norm[domain, item["slot"]][0]
                        totals[domain_i][slot] += effect / original["fit_per_domain"]
            print("guard shortlist", domain, item["slot"], flush=True)
    accepted = []
    for (layer, head), pairs in sorted(options.items()):
        slot = (layer, head)
        scores = torch.stack([x[slot] for x in totals])
        start = pairs.index(controls[slot])
        reference = scores[:, start, 1]
        floor = torch.minimum(reference, torch.zeros_like(reference)) + (
            reference.clamp_min(0) * spec["retain_fraction_of_positive_kl_gain"]
        )
        eligible = (scores[:, :, 1] >= floor[:, None] - 1e-12).all(0)
        if not eligible[start]:
            raise ValueError("The original control must be a feasible zero-change option")
        targeted = exchange.balance(scores[:, :, 0]).masked_fill(~eligible, -torch.inf)
        chosen = int(targeted.argmax())
        a, b = pairs[chosen]
        accepted.append({"layer": layer, "head": head, "restore": a, "evict": b,
                         "matches_kl_control": chosen == start, "viable_pairs": int(eligible.sum()),
                         "kl_gain_floor": floor.tolist(), "realized_local_kl_gain": scores[:, chosen, 1].tolist(),
                         "control_local_kl_gain": reference.tolist(),
                         "action_gain": scores[:, chosen, 0].tolist(), "control_action_gain": scores[:, start, 0].tolist()})
    write_json(MASKS, {"protocol_sha256": sha(LOCK), "original_calibration_sha256": sha(c.LOCK),
                       "options": sum(len(x) for x in options.values()), "exchanges": {ROLE: accepted}})
    print("guarded changes vs KL", sum(not x["matches_kl_control"] for x in accepted), len(accepted), flush=True)
    return {ROLE: accepted}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    original = c.freeze()
    spec = freeze()
    gpu = args.gpu
    torch.cuda.set_device(gpu)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(f"cuda:{gpu}")
    lease_path = c.native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (WORK / "export.lease").open("a") as guard, lease_path.open("a") as lease:
        fcntl.flock(guard, fcntl.LOCK_EX)
        fcntl.flock(lease, fcntl.LOCK_EX)
        cfg = c.READ(Path(original["source"]["path"]) / "config.json")
        if MASKS.exists():
            proof = c.READ(MASKS)
            verify(LOCK, proof["protocol_sha256"])
            chosen = proof["exchanges"]
        else:
            chosen = guarded_selection(original, cfg, spec, device)
        if not RECEIPT.exists():
            with patch.multiple(c, SOURCE_ROLES=(ROLE,), MASKS=MASKS), patch.multiple(
                exchange, REPORT=REPORT, WORK=WORK, RECEIPT=RECEIPT, SELECTION_LOCK=LOCK
            ):
                exchange.export(original, cfg, chosen, gpu)
        else:
            verify(MASKS, c.READ(RECEIPT)["exchanges_sha256"])
