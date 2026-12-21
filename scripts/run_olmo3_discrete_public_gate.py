"""Open the registered MBPP candidate only after both independent archive receipts."""

from pathlib import Path

from scripts import eval_olmo3_cross_shape_public_mbpp as public
from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_batch_transport_fit as joint
from scripts import olmo3_batch_ulp_fit as discrete
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


def accepted_receipt():
    fit = prior.pinned(discrete.FIT)
    reload = prior.pinned(discrete.VERIFIED)
    free = prior.pinned(discrete.FREE)
    model_receipt = archive.REPORT / f"{discrete.ROLE}.json"
    verify(model_receipt, fit["pins"][str(model_receipt)])
    verify(discrete.FIT, reload["pins"][str(discrete.FIT)])
    verify(discrete.VERIFIED, free["pins"][str(discrete.VERIFIED)])
    requirements = prior.pinned(joint.REQUIREMENTS)["positions"]
    if (not fit["published"] or not reload["reload_pass"] or not free["ready_for_public"] or
            reload["positions"] != len(requirements) or reload["failures"] or reload["immutable_conflicts"] or
            free["B1"]["missed_required"] or free["B4"]["missed_required"] or free["gpu"] != reload["gpu"]):
        raise ValueError("The sealed archive did not qualify this candidate for public scoring")
    return model_receipt


def main():
    receipt = accepted_receipt()
    plan = public.freeze()
    registration = public.register_joint(plan, receipt)
    additions = {str(path): sha(path) for path in (Path(__file__), discrete.FIT, discrete.VERIFIED,
                                                   discrete.FREE, joint.REQUIREMENTS)}
    if not additions.items() <= registration["pins"].items():
        if any(public.raw_paths(public.JOINT_ROLE, batch)[1].exists() for batch in public.SHAPES):
            raise ValueError("Cannot change the archive proof after a joint public score exists")
        registration["pins"].update(additions)
        write_json(public.JOINT, registration)
    public.score(plan, {public.JOINT_ROLE: registration["model"]})
    print(public.summarize(plan, no_joint=False))


if __name__ == "__main__":
    main()
