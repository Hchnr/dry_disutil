"""Describe the exact shared-row geometry without reading held examples."""

import json

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

import export_olmo32b_quartet_standalone as dense
import olmo32b_exact_shared_output_rows as trial


def byte_table():
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extras = {b: 256 + i for i, b in enumerate(sorted(set(range(256)) - direct))}
    return {chr(extras.get(b, b)): b for b in range(256)}


def appears_in_valid_utf8(blob):
    usual = (0x80, 0xBF)
    # Reachable continuation states at any boundary in a UTF-8 byte stream.
    starts = {(n, *usual) for n in range(4)} | {
        (2, 0xA0, 0xBF), (2, 0x80, 0x9F), (3, 0x90, 0xBF), (3, 0x80, 0x8F)
    }
    states = starts
    for b in blob:
        more = set()
        for left, lo, hi in states:
            if left:
                if lo <= b <= hi:
                    more.add((left - 1, *usual))
            elif b < 0x80:
                more.add((0, *usual))
            elif 0xC2 <= b <= 0xDF:
                more.add((1, *usual))
            elif 0xE0 <= b <= 0xEF:
                more.add((2, 0xA0 if b == 0xE0 else 0x80, 0x9F if b == 0xED else 0xBF))
            elif 0xF0 <= b <= 0xF4:
                more.add((3, 0x90 if b == 0xF0 else 0x80, 0x8F if b == 0xF4 else 0xBF))
        states = more
        if not states:
            return False
    return True


def run():
    fit = trial.PARENT
    manifest = trial.base.read(fit / trial.MANIFEST)
    shard = trial.base.read(fit / trial.first.INDEX)["weight_map"][trial.KEY]
    with safe_open(fit / shard, framework="pt", device="cpu") as pack:
        rows = pack.get_tensor(trial.KEY)
        raw = rows.view(torch.int16).numpy()
        pairs = set()
        offsets = list(range(0, trial.WIDTH, 257))
        for start in offsets:
            prefixes = np.ascontiguousarray(raw[:, start:start+16]).view("V32").ravel()
            _, inv, counts = np.unique(prefixes, return_inverse=True, return_counts=True)
            for group in np.flatnonzero(counts > 1):
                members = np.flatnonzero(inv == group).tolist()
                pairs.update((a, b) for j, a in enumerate(members) for b in members[j+1:])
        distances = {(a, b): int(np.count_nonzero(raw[a] != raw[b])) for a, b in pairs}
        family = rows[list(trial.FROZEN)]
        best = rows[trial.REPRESENTATIVE].float()
        residual = (family.float() - best).norm(dim=1) / best.norm()
    logical = load_file(fit / trial.first.LAYOUT)["output_logical_rows"][:manifest["vocab_size"]].argsort()
    tokenizer = json.loads((fit/"tokenizer.json").read_text())
    tokens = {v:k for k,v in tokenizer["model"]["vocab"].items()}
    added = {r["id"]: r for r in tokenizer["added_tokens"]}
    byte_map = byte_table()
    found = []
    for row, ratio in zip(trial.FROZEN, residual.tolist(), strict=True):
        ident = int(logical[row])
        token = tokens[ident]
        payload = {"physical_row": row, "id": ident, "token": token,
                   "relative_row_residual_l2": ratio}
        if ident in added:
            payload["kind"] = "added_special" if added[ident]["special"] else "added_token"
        else:
            raw_bytes = bytes(byte_map[c] for c in token)
            payload["kind"] = "ordinary_valid_utf8_fragment" if appears_in_valid_utf8(raw_bytes) else "ordinary_impossible_utf8_fragment"
            payload["bytes_hex"] = raw_bytes.hex()
        found.append(payload)
    teacher_map = dense.SOURCE / trial.first.INDEX
    teacher_shard = dense.SOURCE / trial.base.read(teacher_map)["weight_map"][trial.KEY]
    with safe_open(teacher_shard, framework="pt", device="cpu") as archive:
        raw = archive.get_slice(trial.KEY)
        teacher_rows = torch.cat([raw[row["id"]:row["id"]+1] for row in found], dim=0)
    source_match = (teacher_rows.view(torch.int16) == family.view(torch.int16)).all(dim=1)
    for row, match in zip(found, source_match.tolist(), strict=True):
        row["dense_teacher_row_bit_identical"] = match
    trial.shared.save(trial.REPORT/"row_geometry.json", {"manifest_sha256": trial.shared.sha256(fit / trial.MANIFEST),
                      "prefix_offsets": offsets, "window_width": 16, "exact_prefix_pairs": len(pairs),
                      "pair_distance_range": [min(distances.values()), max(distances.values())],
                      "all_observed_pairs_in_frozen_group": {i for p in pairs for i in p} == set(trial.FROZEN),
                      "teacher_tensor_index_sha256": trial.shared.sha256(teacher_map),
                      "teacher_output_shard_sha256": trial.shared.sha256(teacher_shard),
                      "dense_teacher_matched_rows": int(source_match.sum()),
                      "rows": found})
    print([(r["id"], r["kind"]) for r in found], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
