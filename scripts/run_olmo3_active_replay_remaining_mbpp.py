"""Admit only the rebuilt active-discrete release to the residual MBPP panel."""

from unittest.mock import patch

from scripts import eval_olmo3_remaining_public_mbpp as public


def main():
    archive = public.existing.CROSS / "active_discrete_replay"
    receipt = public.existing.CROSS / "joint_b1_b4_active_replay.json"
    plan = public.freeze()
    with patch.object(public, "MODEL_RECEIPT", receipt), patch.multiple(
        public.active, FIT=archive / "fit.json", VERIFIED=archive / "reloaded.json", FREE=archive / "free.json",
    ):
        accepted = public.admit_joint(plan)
    public.score(plan, {public.existing.JOINT_ROLE: accepted})
    print(public.summarize(plan, no_joint=False))


if __name__ == "__main__":
    main()
