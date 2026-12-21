"""Compare the three physical bounded-FFN edits in their serialized BF16 coordinates."""

from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import fit_olmo31_quantity_bounded_residual as fit
from scripts import olmo31_quantity_retrieval_cases as design
from scripts.ifeval_run import sha, verify, write_json

OUT = fit.REPORT / "physical_geometry.json"


@torch.inference_mode()
def run():
    base = design.freeze()["models"]["fixed_masked"]
    fit_receipt = design.previous.data.read(fit.RESULTS)
    receipts = [fit.REPORT / f"{key}_candidate.json" for key in fit.KEYS]
    candidates = {key: design.previous.data.read(path) for key,path in zip(fit.KEYS,receipts,strict=True)}
    for value in candidates.values():
        verify(fit.RESULTS, value["physical_sha256"])
    model_paths = {key: Path(v["model"]["path"]) / "model.safetensors" for key,v in candidates.items()}
    baseline = Path(base["path"]) / "model.safetensors"
    key = fit_receipt["weight_key"]
    arms = list(fit.KEYS)
    changed = torch.zeros(len(arms),dtype=torch.long)
    cross = torch.zeros((len(arms),len(arms)),dtype=torch.double)
    codes_shared = torch.zeros_like(cross,dtype=torch.long)
    with ExitStack() as contexts:
        reference = contexts.enter_context(safe_open(baseline,framework="pt",device="cpu")).get_slice(key)
        slices = [contexts.enter_context(safe_open(model_paths[k],framework="pt",device="cpu")).get_slice(key)
                  for k in arms]
        height, width = reference.get_shape()
        for at in range(0,height,64):
            old = reference[at:at+64].float()
            actual = torch.stack([v[at:at+64].float() for v in slices])
            move = (actual - old).flatten(1)
            changed += (move != 0).sum(dim=1)
            double = move.double()
            cross += double @ double.T
            for left in range(len(arms)):
                for right in range(left+1,len(arms)):
                    codes_shared[left,right] += (move[left] == move[right]).sum()
    rms = cross.diag().sqrt()
    expected = torch.tensor([fit_receipt["physical"][k]["dose"] for k in arms],dtype=torch.double)
    if not torch.allclose(rms, expected, atol=1e-4, rtol=1e-5):
        raise ValueError("The real BF16 update magnitudes do not match their measured physical register")
    cosine = cross / (rms * rms[:,None])
    both = {}
    for i,k in enumerate(arms):
        for j,other in enumerate(arms[i+1:], start=i+1):
            both[f"{k}/{other}"] = {"update_cosine":float(cosine[i,j]),
                                     "equal_coordinate_values": int(codes_shared[i,j])}
    refs = (Path(__file__), design.LOCK, fit.RESULTS, *receipts)
    report = {"pins":{str(p):sha(p) for p in refs},"edited_tensor":key,"shape":[height,width],
              "dense_parameters":height*width,"arms":{k:{"changed":int(changed[i]),"delta_frobenius":float(rms[i])}
              for i,k in enumerate(arms)},"pairs":both}
    write_json(OUT, report)
    print(report,flush=True)


if __name__ == "__main__":
    run()
