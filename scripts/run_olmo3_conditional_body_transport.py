"""Supply the frozen receiver-role namespace and run the conditional experiment."""

from pathlib import Path

from scripts import audit_olmo3_conditional_body_transport as experiment
from scripts.ifeval_run import sha, write_json


if __name__=="__main__":
    plan = experiment.freeze()
    receipt = experiment.REPORT/"execution_entry.json"
    if not receipt.exists():
        write_json(receipt,{"pins":{str(f):sha(f) for f in (Path(__file__),experiment.LOCK)},
                            "receiver_namespace":experiment.source.graft.ROLE,
                            "parameters":plan["parameters"]})
    experiment.graft = experiment.source.graft
    experiment.run()
