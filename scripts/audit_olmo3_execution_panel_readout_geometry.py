"""Test whether weight magnitude preserves two fitted execution corrections."""

import fcntl
from pathlib import Path

from safetensors import safe_open
from tokenizers import Tokenizer
import torch

from scripts import olmo3_execution_panel as panel
from scripts.eval_olmo3_execution_panel_release import check_candidate
from scripts.ifeval_run import sha, verify, write_json


@torch.inference_mode()
def audit(plan, device):
    candidate = check_candidate()
    head_ids = candidate["changed_readout_rows"]
    base_path = Path(plan["baseline"]["path"])
    candidate_path = Path(candidate["path"])
    native_path = panel.WORK / "native_unforced_witnesses.json"
    verify(native_path, panel.READ(panel.REPORT / native_path.name)["raw_sha256"])
    native = panel.READ(native_path)["rows"]
    receipt = panel.READ(panel.REPORT / "native_oracles.json")
    verify(Path(receipt["raw"]), receipt["raw_sha256"])
    witnesses = panel.READ(Path(receipt["raw"]))["outcomes"]
    cases = [q for q in plan["cases"]["adapt"] if q["id"] in native[panel.BASE]]

    net = panel.oracle.parent.open_model(plan["baseline"], device)
    tokenizer = Tokenizer.from_file(str(base_path / "tokenizer.json"))
    indices = torch.tensor(head_ids, device=device)
    before = net.lm_head.weight.index_select(0, indices)
    with safe_open(candidate_path / "model.safetensors", framework="pt") as handle:
        output = handle.get_slice(panel.READOUT)
        after = torch.cat([output[i:i+1, :] for i in head_ids]).to(device)
    delta = after.float() - before.float()
    k = (delta.shape[1] + 9) // 10
    keep_by_magnitude = torch.argsort(before.abs(), descending=True, stable=True)[:, :k]
    keep_by_delta = torch.argsort(delta.abs(), descending=True, stable=True)[:, :k]
    magnitude_mask = torch.zeros_like(before, dtype=torch.bool).scatter_(1, keep_by_magnitude, True)
    delta_mask = torch.zeros_like(before, dtype=torch.bool).scatter_(1, keep_by_delta, True)
    arms = {
        "baseline": before,
        "largest_original_weight_decile": torch.where(magnitude_mask, after, before),
        "largest_update_decile": torch.where(delta_mask, after, before),
        "outside_largest_original_weight_decile": torch.where(magnitude_mask, before, after),
        "full": after,
    }
    results = {}
    for label, rows in arms.items():
        net.lm_head.weight.index_copy_(0, indices, rows)
        raw = {}
        for case in cases:
            identifier = case["id"]
            witness = witnesses[identifier]["winning"]
            fork = witness["first_different"]
            wanted = witness["branch_words"][fork]
            step, fork_action = 0, {}

            def tap(_module, _args, logits):
                nonlocal step
                if step == fork:
                    scores = logits.reshape(-1, logits.shape[-1])[-1].float().clone()
                    top = int(scores.argmax())
                    desired = float(scores[wanted])
                    scores[wanted] = -torch.inf
                    rival = int(scores.argmax())
                    fork_action.update(target=wanted, top=top, best_rival=rival,
                                       target_margin=desired - float(scores[rival]))
                step += 1

            hook = net.lm_head.register_forward_hook(tap)
            try:
                result = panel.oracle.generate(net, tokenizer, case, plan)[0]
            finally:
                hook.remove()
            same_prefix = result["tokens"][:fork] == witness["branch_words"][:fork]
            expected_role = {"baseline": panel.BASE, "full": panel.RELEASE}.get(label)
            if expected_role:
                expected = native[expected_role][identifier]
                assert (result["tokens"], result["finish"]) == (expected["tokens"], expected["finish"]), identifier
            raw[identifier] = result | {"fork": fork, "same_prefix": same_prefix, "fork_action": fork_action}
        results[label] = raw
        print(label, [(r["strict"], r["same_prefix"], r["fork_action"]) for r in raw.values()], flush=True)

    raw_path = panel.WORK / "readout_coordinate_ablation.json"
    write_json(raw_path, results)
    summary = {label: {case: {key: value for key, value in item.items() if key in
                              ("strict", "finish", "score", "fork", "same_prefix", "fork_action")}
                       for case, item in rows.items()}
               for label, rows in results.items()}
    write_json(panel.REPORT / raw_path.name, {"gpu": device.index, "coordinates_per_decile": k,
               "protocol_sha256": sha(panel.LOCK), "candidate_sha256": sha(panel.REPORT / f"{panel.RELEASE}.json"),
               "witnesses_sha256": receipt["raw_sha256"], "script_sha256": sha(Path(__file__)),
               "raw_sha256": sha(raw_path), "results": summary})


if __name__ == "__main__":
    plan = panel.freeze()
    gpu = plan["primary_gpu"]
    with (panel.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        audit(plan, device)
