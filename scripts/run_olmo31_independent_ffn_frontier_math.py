"""Pass the identity fields of immutable export receipts to the native arithmetic loader."""

import argparse

import torch

from scripts import eval_olmo31_independent_ffn_frontier as frontier


def model_identity(protocol, role):
    registered = protocol["models"][role]
    identity = frontier.NATIVE.model_record(registered)
    if set(registered) - set(identity) != {"changed_ffn_tensors", "folds", "largest_physical_donor_step"}:
        raise ValueError("Only the three export-audit annotations may be omitted from native identity")
    if any(registered[name] != value for name, value in identity.items()):
        raise ValueError("A native identity field is not identical to the immutable export receipt")
    return protocol | {"models": protocol["models"] | {role: identity}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=frontier.artifact.ARMS, required=True)
    cli.add_argument("--group", choices=frontier.NATIVE.GROUPS, required=True)
    cli.add_argument("--gpu", type=int, choices=(6, 7), required=True)
    args = cli.parse_args()
    torch.set_num_threads(4)
    plan = model_identity(frontier.freeze("math"), args.role)
    frontier.run("math", plan, args.role, args.group, args.gpu)
