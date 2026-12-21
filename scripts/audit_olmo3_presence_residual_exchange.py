"""Exchange the same-dose local residual between independently certified code prompts."""

from pathlib import Path

import torch

from scripts import audit_olmo3_presence_shared_residual as shared
from scripts.ifeval_run import sha, verify, write_json


source,prior,graft = shared.source,shared.prior,shared.graft
LOCK,OUT = (shared.REPORT/f"{name}.json" for name in ("residual_exchange_protocol","residual_exchange_outcome"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    evidence = shared.freeze()
    paths = (Path(__file__),Path(shared.__file__),shared.LOCK,source.LOCK,graft.MODEL)
    plan = {"pins":{str(x):sha(x) for x in paths},"gpu":3,"source_geometry":evidence["examples"],
            "scope":"With the same calibrated two-example states and no prospective scores, independently reproduce "
                    "the bounded latent vectors, then swap them between the two prompts, rescaling to the receiver "
                    "example's local vector L2. Compare B1/B4 actual full-head outcomes; if a swapped intervention "
                    "selects the other example's intended initialization in both shapes, independently verify full "
                    "unforced executable output and natural EOS. This checks whether a common residual is "
                    "sufficient before proposing any checkpoint."}
    write_json(LOCK,plan)
    return plan


@torch.inference_mode()
def run():
    plan = freeze()
    if OUT.exists():
        proof = prior.pinned(OUT)
        verify(Path(proof["raw"]),proof["raw_sha256"])
        return
    generation = source.freeze()
    records, directions, stats = [],{},{}
    profiles = {key:{r["shape"]:r for r in rows} for key,rows in plan["source_geometry"].items()}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = prior.model({"models":{graft.ROLE:generation["model"]}},graft.ROLE,device)
        for key,registered in profiles.items():
            baseline = {shape:shared.native_state(net,tok,generation,profile)[0]
                        for shape,profile in registered.items()}
            target = registered[1]["target"]
            vector,solver = shared.shared_fit(net,tok,generation,registered,baseline,target)
            if vector is not None:
                directions[key] = vector
            stats[key] = {"norm":None if vector is None else float(vector.norm()),"solver":solver}
        for recipient,group in profiles.items():
            if len(directions)!=2:
                break
            donor, = (name for name in profiles if name!=recipient)
            d = directions[donor]
            own = directions[recipient]
            scaled = d*(own.norm()/d.norm())
            comparison = {"recipient":recipient,"donor":donor,
                          "cosine":float(torch.nn.functional.cosine_similarity(d,own,dim=0)),
                          "applied_l2":float(scaled.norm()),"by_shape":{},"free":[]}
            for shape,profile in group.items():
                result,_ = shared.native_state(net,tok,generation,profile,scaled)
                metrics = shared.upstream.top(result.head,profile["target"])
                metrics.update(foil=shared.upstream.top(result.head,profile["foil"]),realized=result.realized[31])
                comparison["by_shape"][shape] = metrics
            if all(stat["rank"]==1 for stat in comparison["by_shape"].values()):
                for shape,profile in group.items():
                    _,generated = shared.native_state(net,tok,generation,profile,scaled,full=True)
                    words = source.words(generated)
                    match = words[:profile["step"]]==profile["prefixes"][profile["lane"]]
                    comparison["free"].append({"shape":shape,"native_prefix":match,"strict":match and generated["strict"],
                                               "tokens":words,"natural_eos":generated["terminal"]})
            records.append(comparison)
            print(comparison,flush=True)
    raw = shared.WORK/"residual_exchange.raw.json"
    source.scoring.source.fixed.reserved.write_private(raw,{"local_solver":stats,"exchanges":records})
    write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"raw":str(raw),"raw_sha256":sha(raw),
                    "local_both_devices":len(directions),"cross_dose_evaluated":len(records),
                    "cross_dual_strict":sum(len(r["free"])==2 and all(q["strict"] for q in r["free"]) for r in records)})


if __name__=="__main__":
    run()
