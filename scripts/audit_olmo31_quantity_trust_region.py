"""Replace post-hoc ridge scaling by the optimum under the same verified weight budget."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import audit_olmo31_quantity_value_transport as causal
from scripts import fit_olmo31_quantity_bounded_residual as bounded
from scripts import fit_olmo31_quantity_retrieval_query as qfit
from scripts import olmo31_quantity_retrieval_cases as design
from scripts import olmo31_quantity_retrieval_probe as probe
from scripts.ifeval_run import sha, verify, write_json

REPORT = bounded.REPORT / "trust_region"
WORK = bounded.WORK / "trust_region"
LOCK, OUT = REPORT / "protocol.json", REPORT / "source.json"
BUNDLE = WORK / "compiled.safetensors"
ARMS = ("uniform","unresolved_weighted")


def freeze():
    if LOCK.exists():
        r = design.previous.data.read(LOCK)
        for path,digest in r["pins"].items():
            verify(Path(path), digest)
        return r
    base = design.freeze()
    fit = design.previous.data.read(bounded.RESULTS)
    verify(bounded.LOCK, fit["protocol_sha256"])
    refs = (Path(__file__), design.LOCK, bounded.RESULTS, bounded.LOCK,
            causal.OUT, Path(base["cases"]["source"]["file"]), Path(base["cases"]["guard"]["file"]),
            bounded.REPORT / "teacher_right_candidate.json")
    original_attempt = REPORT / "protocol_attempt1.json"
    if original_attempt.exists():
        refs += (original_attempt,)
    r = {"pins": {str(p):sha(p) for p in refs},
         "implementation_recovery": ("The first execution stopped before producing a receipt: guard rows were "
                                     "unpacked as feature tensors. This revision reads the intended row table "
                                     "without changing the data, method, budgets or gate.") if original_attempt.exists() else None,
         "held_locked": True, "source_budget": fit["physical"]["teacher_right"]["dose"],
         "unresolved_multiplier": 4., "same_rms_targets": True,
         "scope": "Use the existing teacher-correct bounded-FFN targets at the layer and virtual dose previously "
                  "frozen on source. Keep the same adjusted-role and neutral guard nullspace. Solve the exact "
                  "linear trust-region optimum at the clipped ridge's realized BF16 weight dose. Compare an "
                  "unweighted solve and a variant weighting originally unresolved source slots by four, chosen "
                  "before measuring them. Check actual source/guard, no new held reads or any layer search. "
                  "An export is admitted only if it exceeds the clipped solution on source first digits, "
                  "loses zero prior-correct initial and adjusted slots, and preserves all neutral winners."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK,r)
    return r


def constrained_fit(x, y, budget):
    """Minimize ||ZX-Y|| subject to a Frobenius norm bound on X."""
    z, target = x.double(), y.double()
    spectrum, u = torch.linalg.eigh(z @ z.T)
    threshold = spectrum[-1] * 1e-12
    active = spectrum > threshold
    spectrum, u = spectrum[active], u[:, active]
    if not len(spectrum):
        raise ValueError("The guard-orthogonal source has zero rank")
    rhs = u.T @ target
    modal_power = spectrum * rhs.square().sum(dim=-1)
    lo, hi = 0.0, float(modal_power.sum().sqrt() / budget + spectrum[-1])

    def square(radius):
        return float((modal_power / (spectrum + radius).square()).sum())

    if square(0.) <= budget**2:
        multiplier = 0.
    else:
        for _ in range(45):
            mid = (lo + hi) / 2
            if square(mid) > budget**2:
                lo = mid
            else:
                hi = mid
        multiplier = hi
    update = ((rhs / (spectrum + multiplier)[:,None]).T @ u.T @ z).float()
    return update, {"dual_multiplier": multiplier, "modes": len(spectrum),
                    "unconstrained_norm": square(0.) ** .5, "solve_norm": float(update.norm())}


def errors(x, response, delta, weight):
    residual = (x @ delta.T - response).square().sum(dim=1)
    return {"unweighted": float(residual.mean().sqrt()),
            "weighted": float((residual @ weight / weight.sum()).sqrt())}


@torch.inference_mode()
def run(gpu):
    setup, plan = freeze(), design.freeze()
    if OUT.exists():
        raw = design.previous.data.read(OUT)
        verify(BUNDLE, raw["bundle_sha256"])
        return raw
    original = design.previous.data.read(bounded.RESULTS)
    layer = original["selected_shell"]["layer"]
    factor = original["selected_shell"]["alpha"]
    cases, guard = (design.load_cases(plan,k) for k in ("source","guard"))
    natural = causal.load("fixed_masked","source")
    donors = {r: causal.load(r,"anchor") for r in design.MODELS}
    guard_rows,_,_ = probe.load_result("fixed_masked","guard")
    alternate_cases = [q for q in cases if q["role"] in design.BASE_ROLE]
    proposal = causal.direction((layer,"layer_residual"),natural,donors,alternate_cases)["teacher_right"]
    answers = {q["id"]: q["first_correct"] for q in natural[0]}
    native = design.previous.BASE.models
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net,_ = native.open_role(plan,"fixed_masked",device)
        layer_module = net.model.layers[layer]
        norm, ff = layer_module.post_feedforward_layernorm, layer_module.mlp.down_proj
        old = ff.weight.detach().clone()
        received = bounded.capture(net,plan,cases)[layer]
        protection = bounded.capture(net,plan,guard)[layer]
        original_role = torch.tensor([c["role"] in design.BASE_ROLE for c in cases],device=device)
        raw = received["raw"].to(device)[original_role]
        wanted,_ = bounded.shell_preimage(raw,norm.weight.float(),factor * proposal.to(device),norm.variance_epsilon)
        shift = wanted.float() - raw.float()
        feature = received["inner"].to(device)
        span = qfit.null_basis(torch.cat((feature[~original_role],protection["inner"].to(device)),dim=0))
        x = feature[original_role]
        z = x - (x @ span.T) @ span
        higher = torch.tensor([1. if answers[q["id"]] else setup["unresolved_multiplier"] for q in alternate_cases],
                              dtype=x.dtype,device=device)
        with safe_open(bounded.BUNDLE, framework="pt", device="cpu") as archive:
            incumbent = archive.get_tensor("teacher_right").to(device).float() - old.float()
        candidates, results = {}, {}
        for arm in ARMS:
            weight = torch.ones_like(higher) if arm == "uniform" else higher
            w = weight.sqrt()[:,None]
            delta, geometry = constrained_fit(z*w, shift*w, setup["source_budget"])
            rounded, dose, scale = qfit.match_dose(old,delta,setup["source_budget"])
            realized = rounded.float() - old.float()
            ff.weight.copy_(rounded)
            source_out = qfit.dense_probe(net,plan,cases)
            keep = qfit.dense_probe(net,plan,guard,guard=True)
            protection_count = sum(a["winner"]==b["winner"] for a,b in zip(keep,guard_rows,strict=True))
            details = qfit.changed(natural[0],source_out)
            results[arm] = geometry | details | {
                "dose":dose,"scale":scale,"neutral":protection_count,
                "residual_error": errors(x, shift, realized, weight),
                "clipped_error": errors(x, shift, incumbent, weight),
                "admitted": (details["base_wins"] > original["physical"]["teacher_right"]["base_wins"] and
                             not details["base_losses"] and not details["net_losses"] and
                             protection_count == len(guard))}
            candidates[arm] = rounded.cpu()
            print(arm, results[arm], flush=True)
    save_file(candidates,str(BUNDLE))
    receipt = {"protocol_sha256":sha(LOCK), "gpu":gpu, "results":results, "bundle_sha256":sha(BUNDLE)}
    write_json(OUT,receipt)
    return receipt


def export(arm):
    proof = design.previous.data.read(OUT)
    verify(LOCK,proof["protocol_sha256"])
    verify(BUNDLE,proof["bundle_sha256"])
    if not proof["results"][arm]["admitted"]:
        raise ValueError("The additional norm-constrained candidate did not exceed its specified source control")
    source = design.previous.data.read(bounded.RESULTS)
    with safe_open(BUNDLE,framework="pt",device="cpu") as archive:
        values = archive.get_tensor(arm)
    parent = design.freeze()["models"]["fixed_masked"]
    physical = qfit.template.gate.prior.export(parent,source["weight_key"],values,(WORK/arm).resolve())
    write_json(REPORT / f"{arm}_candidate.json",{"model":physical,"source_sha256":sha(OUT),"arm":arm})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","export"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    parser.add_argument("--arm",choices=ARMS)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        if args.gpu is None:
            parser.error("run requires GPU")
        run(args.gpu)
    else:
        if args.arm is None:
            parser.error("export requires arm")
        export(args.arm)
