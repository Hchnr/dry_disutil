"""Replay actual sibling EOS in the frozen conditional body experiment."""

from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo3_conditional_body_transport as experiment
from scripts.ifeval_run import sha, write_json


prior = experiment.prior
LOCK = experiment.REPORT/"native_sibling_replay_protocol.json"
TRAIN = experiment.REPORT/"training_replay.json"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    original = prior.pinned(experiment.REPORT/"protocol.json")
    archive = prior.pinned(experiment.target.LOCK)
    revised = []
    changes = []
    for item in original["independent_operations"]:
        state = dict(item)
        old = {row["id"]:row for row in archive["native_source_rows"][str(state["shape"])]}
        prefixes = []
        for lane,(case,prefix) in enumerate(zip(state["group"],state["prefixes"],strict=True)):
            row = old[case["id"]]
            if row["tokens"][:state["step"]]!=prefix:
                raise ValueError("The registered natural operation prefix changed")
            if len(prefix)<state["step"]:
                if lane==state["lane"] or row["terminal"] not in original["stops"]:
                    raise ValueError("A real active operation is missing its cached prefix or native sibling EOS")
                prefix = [*prefix,row["terminal"]]
                changes.append({"id":state["id"],"shape":state["shape"],"sibling":case["id"],
                                "native_eos":row["terminal"],"eos_offset":len(prefix)-1})
            prefixes.append(prefix)
        state["prefixes"]=prefixes
        revised.append(state)
    paths = (Path(__file__),Path(experiment.__file__),experiment.REPORT/"protocol.json",
             experiment.target.LOCK,experiment.REPORT/"training.json")
    config = original | {"pins":{str(path):sha(path) for path in paths},"independent_operations":revised,
                         "sibling_geometry_repairs":changes,
                         "repair":"Carry archived native EOS for siblings that ended before the focal step. "
                                  "Only the focal lane requires a prefix reaching the decision. The original first "
                                  "process stopped before any test heads or logits were captured."}
    write_json(LOCK,config)
    return config


def shared_profiles(tokenizers,profile):
    if len(profile["prefixes"][profile["lane"]])!=profile["step"]:
        raise ValueError("The focal native code prefix did not reach its decision")
    for case,stem in zip(profile["group"],profile["prefixes"],strict=True):
        ids = case["input_ids"]+stem
        if len(stem)>profile["step"] or any(t.decode(ids,skip_special_tokens=False)!=
                                          tokenizers[0].decode(ids,skip_special_tokens=False) for t in tokenizers[1:]):
            raise ValueError("The underlying native code history changed across tokenizer coordinates")


if __name__=="__main__":
    experiment.graft = experiment.source.graft
    with patch.multiple(experiment,LOCK=LOCK,TRAIN=TRAIN,freeze=freeze,profile_tokens_shared=shared_profiles):
        experiment.run()
