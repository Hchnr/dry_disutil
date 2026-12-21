"""Compare the exact parent token IDs learned on the shared 7B/32B tokenizer."""

from collections import Counter
from pathlib import Path

import numpy as np
from audit_olmo_vocab_paired_parent_distribution import normalize, relationship
from olmo32b_vocab_joint_anchors import MANIFEST, OUT, REPORT, base, shared, work
from safetensors.torch import load_file
from tokenizers import Tokenizer


def run():
    large = base.read(OUT / MANIFEST)
    inputs = OUT / "embedding_indices.safetensors"
    if shared.sha256(inputs) != large["files"][inputs.name]:
        raise ValueError("The 32B exact ancestors changed after construction")
    maps = load_file(inputs)
    physical_to_logical = np.argsort(maps["layout"].numpy())
    tail = physical_to_logical[-len(large["tail_ids"]):]
    ancestry = np.stack([physical_to_logical[maps[key].numpy()] for key in ("parents", "second")], axis=1)
    small = Path("/tmp/dry_disutil_20261218/olmo3_vocab_paired_parent/rank384_paired")
    publication = base.read(Path("reports/query_compact/olmo3_vocab_paired_parent/construction.json"))
    names = ("embedding_parent.safetensors", "embedding_second_parent.safetensors", "mapping.json")
    fingerprints = {str(small / name): shared.sha256(small / name) for name in names}
    if any(mark != publication["sha256"][Path(path).name] for path, mark in fingerprints.items()):
        raise ValueError("The frozen 7B comparison changed")
    small_inverse = np.argsort(base.read(small / "mapping.json")["logical_rows"])
    small_tail = small_inverse[-len(tail):]
    if not np.array_equal(tail, small_tail):
        raise ValueError("The model-size comparison depends on a common logical tail")
    tokenizer = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    if tokenizer.get_vocab() != Tokenizer.from_file(str(small / "tokenizer.json")).get_vocab():
        raise ValueError("The vocabularies differ by logical ID")
    small_ref = np.stack([small_inverse[load_file(small / name)["parents"].numpy()] for name in names[:2]], axis=1)

    def matches(right):
        return np.any(ancestry[:, :, None] == right[:, None, :], axis=(1, 2))

    names_by_id = [normalize(tokenizer.decode([i], skip_special_tokens=False)) for i in range(len(physical_to_logical))]
    labels, lexical = {}, {}
    for model, ids in (("7B", small_ref), ("32B", ancestry)):
        classes = np.asarray([[relationship(names_by_id[i], names_by_id[j]) for i, j in zip(tail, col, strict=True)]
                              for col in ids.T]).T
        labels[model] = [dict(Counter(col)) for col in classes.T]
        lexical[model] = np.isin(classes, ("same_normalized", "prefix_or_suffix"))
    same = matches(small_ref)
    equal_refs = (ancestry[:, :, None] == small_ref[:, None, :]).any(axis=2)
    no_lexical_large = ~lexical["32B"].any(axis=1)
    no_lexical_either = no_lexical_large & ~lexical["7B"].any(axis=1)
    rng = np.random.default_rng(20261220)
    control = [float(matches(small_ref[rng.permutation(len(tail))]).mean()) for _ in range(128)]
    gain_file = OUT / "embedding_coefficients.safetensors"
    if shared.sha256(gain_file) != large["files"][gain_file.name]:
        raise ValueError("The candidate's second gain changed")
    gain = load_file(gain_file)[work.PREFIX + "coefficients"][:, -1].float().numpy()
    report = {"rows": len(tail), "posthoc": True, "both_models_have_common_token_ids": True,
              "shared_first_exact_reference": int(np.sum(ancestry[:, 0] == small_ref[:, 0])),
              "shared_any_exact_reference": int(same.sum()), "shared_any_fraction": float(same.mean()),
              "shared_non_lexical_reference": int(np.any(equal_refs & ~lexical["32B"], axis=1).sum()),
              "32B_neither_reference_lexical_rows": int(no_lexical_large.sum()),
              "32B_neither_reference_lexical_shared_ids": int((no_lexical_large & same).sum()),
              "both_models_neither_reference_lexical_rows": int(no_lexical_either.sum()),
              "both_models_neither_reference_lexical_shared_ids": int((no_lexical_either & same).sum()),
              "shuffled_same_frequency_any_fraction_mean": float(np.mean(control)),
              "shuffled_any_fraction_95": np.quantile(control, [0.025, 0.975]).tolist(),
              "lexical_relationship_counts": labels, "second_gain_p05_p50_p95": np.quantile(gain, [0.05, 0.5, 0.95]).tolist(),
              "input_sha256": fingerprints | {str(inputs): large["files"][inputs.name], str(gain_file): large["files"][gain_file.name]}}
    shared.save(REPORT / "cross_size_anchor_identity.json", report)
    print(report)


if __name__ == "__main__":
    run()
