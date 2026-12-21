"""Count strict teacher-exclusive source cases after joining archived row IDs."""

from pathlib import Path

from scripts import olmo31_semantic_family_forks as current


def paired_scores(receiver, teacher):
    common = set(receiver) & set(teacher)
    a = {k for k in common if current.strict("archive", receiver[k])}
    b = {k for k in common if current.strict("archive", teacher[k])}
    return {
        "paired_ids": len(common), "receiver_strict": len(a), "teacher_strict": len(b),
        "joint_successes": len(a & b), "receiver_only": sorted(a - b),
        "teacher_only": sorted(b - a),
        "receiver_mode_on_teacher_only": {
            k: {"finish": receiver[k]["finish"], "archive_outcome": receiver[k].get("verdict", receiver[k].get("answer")),
                "teacher_outcome": teacher[k].get("verdict", teacher[k].get("answer"))}
            for k in sorted(b - a)
        },
    }


def main():
    p = current.freeze()
    work = current.WORK.parent
    m = work / "olmo31_rational_branch_scout"
    c = work / "olmo31_fusion_branch_transport_extension"
    m_paths = [m / f"{r}.json" for r in ("fixed_masked", "math31")]
    c_paths = [c / "fusion.json", c / "code.json", c / "math_teacher_rescue/math.json"]
    math_receiver, math31 = [current.archived_index(f, current.MATH) for f in m_paths]
    extension = current.CODE.parent / "math_teacher_rescue/protocol.json"
    code_receiver, code31, code_math31 = [
        current.archived_index(raw, lock) for raw, lock in zip(c_paths, (current.CODE, current.CODE, extension), strict=True)
    ]
    files = [Path(__file__), current.LOCK, current.MATH, current.CODE, extension, *m_paths, *c_paths]
    current.io.write_json(current.REPORT / "source_inventory.json", {
        "pins": {str(f): current.io.sha(f) for f in files},
        "math_rational_train": paired_scores(math_receiver, math31),
        "code_fit_native_code31": paired_scores(code_receiver, code31),
        "code_fit_native_math31_on_previous_failures": paired_scores(code_receiver, code_math31),
        "frozen_source_ids": {d: [q["id"] for q in row] for d, row in p["source_rows"].items()},
        "scope": "Original evaluation cohorts only. The Math3.1 code archive covers a preselected 141-case failure subset from the same 192 APPS fit tasks, so neither the role marginals nor the cohort can be interpreted as random samples."})


if __name__ == "__main__":
    main()
