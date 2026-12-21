"""Pack exact 32B gain bits and input embedding files, then open the native view."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save, save_file

import olmo32b_exact_packed_qk_gain as packed
from audit_olmo32b_rank_role_exchange import exact

PARENT = packed.OUT / packed.ROLE
REPORT = packed.REPORT / "lossless_storage"
OUT = packed.OUT.with_name("lossless_storage") / packed.ROLE
LOCK = REPORT / "protocol.json"
INDEX, MANIFEST = packed.first.INDEX, packed.MANIFEST
GAIN_FILE = "compact_qk_gains.safetensors"
EMBEDDINGS = ("embedding_common.safetensors", "embedding_coefficients.safetensors")
FORMAT = "drydistill.olmo32b.exact-storage.v1"
LEVEL = 3
torch_words = torch.int16
SIZE = ct.c_size_t
POINTER = ct.c_void_p
ZSTD = ct.CDLL("libzstd.so.1")
for name, inputs, output in (("ZSTD_compressBound", [SIZE], SIZE),
                             ("ZSTD_compress", [POINTER, SIZE, POINTER, SIZE, ct.c_int], SIZE),
                             ("ZSTD_decompress", [POINTER, SIZE, POINTER, SIZE], SIZE),
                             ("ZSTD_isError", [SIZE], ct.c_uint)):
    api = getattr(ZSTD, name)
    api.argtypes, api.restype = inputs, output


def zstd_encode(data):
    x = np.ascontiguousarray(data, dtype=np.uint8)
    y = np.empty(ZSTD.ZSTD_compressBound(x.nbytes), np.uint8)
    used = ZSTD.ZSTD_compress(y.ctypes.data, y.nbytes, x.ctypes.data, x.nbytes, LEVEL)
    if ZSTD.ZSTD_isError(used):
        raise ValueError("Zstandard failed to encode exact checkpoint bytes")
    return y[:used]


def zstd_decode(data, expected_size):
    x = np.frombuffer(data, dtype=np.uint8)
    y = np.empty(expected_size, np.uint8)
    got = ZSTD.ZSTD_decompress(y.ctypes.data, y.nbytes, x.ctypes.data, x.nbytes)
    if ZSTD.ZSTD_isError(got) or got != expected_size:
        raise ValueError("Invalid Zstandard checkpoint payload or restored size")
    return y


def sha(path):
    return packed.shared.sha256(path)


def write_json(path, data):
    packed.shared.save(path, data)


def read(path):
    return packed.base.read(path)


def size(path):
    return sum(f.stat().st_size for f in path.iterdir() if f.is_file())


def logical_gaintensors(gains):
    sizes = [v.numel() for v in gains.values()]
    words = np.concatenate([v.view(torch_words).numpy().view(np.uint16) for v in gains.values()])
    return words, dict(zip(gains, sizes, strict=True))


def shuffle_words(array):
    octets = array.view(np.uint8)
    return np.concatenate((octets[::2], octets[1::2]))


def unshuffle_words(array):
    if array.size % 2:
        raise ValueError("Invalid byte-shuffled 16-bit word span")
    count = array.size // 2
    restored = np.empty_like(array)
    restored[::2], restored[1::2] = array[:count], array[count:]
    return restored.view("<u2")


def dictionary_encode(words, signed):
    distinct, inverse = np.unique(words & 0x7fff if signed else words, return_inverse=True)
    indices = shuffle_words(inverse.astype("<u2"))
    signs = np.packbits((words >> 15).astype(np.uint8), bitorder="little") if signed else np.empty(0, np.uint8)
    content = zstd_encode(np.concatenate((indices, signs)))
    return distinct.astype("<u2"), content


def dictionary_decode(book, compressed, count, signed):
    decoded = zstd_decode(compressed, 2 * count + ((count + 7) // 8 if signed else 0))
    codes = unshuffle_words(decoded[:2 * count])
    if len(codes) != count or codes.size and int(codes.max()) >= len(book):
        raise ValueError("Out-of-range BF16 dictionary rank")
    words = book[codes]
    if signed:
        flags = np.unpackbits(decoded[2 * count:], bitorder="little")[:count].astype(np.uint16)
        words = words | (flags << 15)
    return words


def pack_gain_file(folder, gains):
    words, sizes = logical_gaintensors(gains)
    plain = zstd_encode(shuffle_words(words))
    global_book, global_codes = dictionary_encode(words, False)
    sign_book, sign_codes = dictionary_encode(words, True)
    for book, codes, mode in ((global_book, global_codes, False), (sign_book, sign_codes, True)):
        if not np.array_equal(dictionary_decode(book, codes, len(words), mode), words):
            raise ValueError("A dictionary alternative changed original gain bits")
    if not np.array_equal(unshuffle_words(zstd_decode(plain, words.nbytes)), words):
        raise ValueError("The direct bitstream alternative changed original gain bits")
    if sign_book.nbytes + sign_codes.nbytes >= min(plain.nbytes, global_book.nbytes + global_codes.nbytes):
        raise ValueError("The frozen sign-aware dictionary no longer wins on this exact checkpoint")
    name = f"{GAIN_FILE}.bin"
    with (folder / name).open("wb") as out:
        out.write(sign_book.tobytes())
        out.write(sign_codes)
    logical = folder / GAIN_FILE
    logical.write_bytes(save(gains, metadata={"format": "pt"}))
    output = {"packet": name, "codec": "sign-aware-bf16-dictionary-zstd", "bits": sizes,
              "dictionary_values": len(sign_book), "word_count": len(words),
              "logical_sha256": sha(logical), "logical_bytes": logical.stat().st_size,
              "physical_sha256": sha(folder / name), "physical_bytes": (folder / name).stat().st_size}
    logical.unlink()
    return output, {"gain_array_bytes": words.nbytes, "global_distinct": len(global_book),
                    "absolute_distinct": len(sign_book), "global_dictionary_bytes": global_book.nbytes + global_codes.nbytes,
                    "sign_dictionary_bytes": sign_book.nbytes + sign_codes.nbytes,
                    "direct_shuffled_entropy_bytes": plain.nbytes,
                    "stored_positive_zero_bits": int(np.count_nonzero(words == 0)),
                    "stored_negative_zero_bits": int(np.count_nonzero(words == 32768))}


def pack_embedding(folder, key):
    original = PARENT / key
    with original.open("rb") as file:
        first = file.read(8)
        header = first + file.read(int.from_bytes(first, "little"))
        words = np.fromfile(file, dtype="<u2")
    if words.nbytes + len(header) != original.stat().st_size:
        raise ValueError("An embedding shard is not an exact array of BF16 storage words")
    stream = np.empty(len(header) + words.nbytes, dtype=np.uint8)
    stream[:len(header)] = np.frombuffer(header, dtype=np.uint8)
    stream[len(header):] = shuffle_words(words)
    name = f"{key}.zst"
    with (folder / name).open("wb") as out:
        out.write(zstd_encode(stream))
    return {"packet": name, "codec": "safetensors-bf16-byte-shuffled-zstd", "original_header_bytes": len(header),
            "logical_sha256": sha(original), "logical_bytes": original.stat().st_size,
            "physical_sha256": sha(folder / name), "physical_bytes": (folder / name).stat().st_size}


def materialize_frame(folder, scratch, name, record):
    packet = folder / record["packet"]
    if packet.name != record["packet"] or name != Path(name).name or sha(packet) != record["physical_sha256"]:
        raise ValueError(f"Encoded checksum mismatch for {name}")
    compressed = packet.read_bytes()
    output = scratch / name
    if record["codec"] == "sign-aware-bf16-dictionary-zstd":
        offset = 2 * record["dictionary_values"]
        book = np.frombuffer(compressed, dtype="<u2", count=record["dictionary_values"])
        words = dictionary_decode(book, compressed[offset:], record["word_count"], True)
        slices, cursor = {}, 0
        for key, length in record["bits"].items():
            slices[key] = torch.from_numpy(words[cursor:cursor+length].copy().view(np.int16)).view(torch.bfloat16)
            cursor += length
        if cursor != len(words):
            raise ValueError("The gain layout did not consume exactly the stored bitstream")
        save_file(slices, output, metadata={"format": "pt"})
    elif record["codec"] == "safetensors-bf16-byte-shuffled-zstd":
        value = zstd_decode(compressed, record["logical_bytes"])
        offset = record["original_header_bytes"]
        words = unshuffle_words(value[offset:])
        with output.open("wb") as file:
            file.write(value[:offset])
            file.write(words)
    else:
        raise ValueError(f"Unknown exact storage codec for {name}")
    if output.stat().st_size != record["logical_bytes"] or sha(output) != record["logical_sha256"]:
        raise ValueError(f"The decoder did not reconstruct exact safetensors bytes: {name}")


@contextmanager
def native_view(folder, scratch_parent=None):
    """Materialize and verify the three encoded native files without duplicating other shards."""
    folder = Path(folder)
    storage = read(folder / "storage.json")
    manifest = read(folder / MANIFEST)
    if (storage["format"] != FORMAT or sha(folder / MANIFEST) != storage["logical_manifest_sha256"] or
            manifest["physical_parameters"] != storage["parameters"] or set(storage["encoded"]) != {GAIN_FILE, *EMBEDDINGS}):
        raise ValueError("Invalid exact storage manifest or native output inventory")
    with TemporaryDirectory(prefix="olmo32b_exact_view_", dir=scratch_parent) as directory:
        scratch = Path(directory)
        for name, expected in manifest["files"].items():
            if Path(name).name != name:
                raise ValueError("Invalid native manifest filename")
            if name in storage["encoded"]:
                info = storage["encoded"][name]
                if expected != info["logical_sha256"]:
                    raise ValueError("The encoded file is not bound into the native manifest")
                materialize_frame(folder, scratch, name, info)
            else:
                os.link(folder / name, scratch / name)
        os.link(folder / MANIFEST, scratch / MANIFEST)
        yield scratch


def open_model(folder, devices, scratch_parent=None):
    """Strictly load the original native architecture from the restored bitstreams."""
    t = perf_counter()
    with native_view(folder, scratch_parent) as scratch:
        elapsed = perf_counter() - t
        model = packed.load_packed(scratch, devices)
        return model, {"materialize_verify_seconds": elapsed, "combined_load_seconds": perf_counter() - t}


def build():
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    parent_receipt = packed.REPORT / "outcome.json"
    if read(parent_receipt) != {"selected": packed.ROLE, "independent_pass": True,
                               "original_utility": "pass", "finished": True}:
        raise ValueError("The exact codec parent must be fully qualified")
    frozen = {str(p): sha(p) for p in (Path(__file__), Path(packed.__file__), parent_receipt,
                                      packed.REPORT / "physical_audit.json", PARENT / MANIFEST,
                                      PARENT / INDEX, PARENT / "overlay.json")}
    plan = {"pins": frozen, "model": str(PARENT), "stored": str(OUT), "codec": FORMAT, "encoder_level": LEVEL,
            "scope": "Exact storage only. Rebuild all 128 packed gain vectors from BF16 magnitude dictionary and "
                     "stored sign bits. Shuffle and compress the two existing embedding factor files as 16-bit words. "
                     "No model parameter count, dtype, shape, or value changes. All other tensors and tokenizer unchanged."}
    if LOCK.exists():
        if read(LOCK) != plan:
            raise ValueError("Storage protocol changed")
    else:
        write_json(LOCK, plan)
    if OUT.exists():
        if not (REPORT / "physical_storage.json").exists():
            raise ValueError("Published storage package is missing its independent build receipt")
        return
    stage = OUT.with_suffix(".partial")
    stage.mkdir(exist_ok=True)
    started = perf_counter()
    index, overlay, manifest = (read(PARENT / name) for name in (INDEX, "overlay.json", MANIFEST))
    by_shard = defaultdict(set)
    for key, file in sorted(index["weight_map"].items()):
        if key.endswith(("q_norm.weight", "k_norm.weight")):
            by_shard[file].add(key)
    gain, rewritten = {}, {}
    untouched_count = 0
    for name, digest in manifest["files"].items():
        if name in (INDEX, "overlay.json", *EMBEDDINGS):
            continue
        origin, output = PARENT / name, stage / name
        if name not in by_shard:
            if not output.exists():
                os.link(origin, output)
            elif not output.samefile(origin):
                raise ValueError("A reused native file differs from the accepted source")
            continue
        with safe_open(origin, framework="pt", device="cpu") as source:
            for key in sorted(by_shard[name]):
                gain[key] = source.get_tensor(key)
                index["weight_map"][key] = GAIN_FILE
            remaining = {key: source.get_tensor(key) for key in source.keys() if key not in by_shard[name]}
            if not output.exists():
                save_file(remaining, output, metadata=source.metadata())
            with safe_open(output, framework="pt", device="cpu") as target:
                if set(target.keys()) != set(remaining) or any(not exact(t, target.get_tensor(k)) for k, t in remaining.items()):
                    raise ValueError(f"Regrouping gains changed a non-gain tensor in {name}")
            untouched_count += len(remaining)
        digest = sha(output)
        rewritten[name] = {"sha256": digest, "old_bytes": origin.stat().st_size, "new_bytes": output.stat().st_size}
        overlay["sha256"][name] = manifest["files"][name] = digest
        print("Exact storage stripped gains from", name, len(by_shard[name]), flush=True)
    if len(gain) != 128 or sum(v.numel() for v in gain.values()) != 264980:
        raise ValueError("Unexpected exact packed gain tensor count")
    encoded = {name: pack_embedding(stage, name) for name in EMBEDDINGS}
    ordered_gain = dict(sorted(gain.items()))
    encoded[GAIN_FILE], gain_evidence = pack_gain_file(stage, ordered_gain)
    for name, row in encoded.items():
        overlay["sha256"][name] = manifest["files"][name] = row["logical_sha256"]
    write_json(stage / "overlay.json", overlay)
    write_json(stage / INDEX, index)
    for name in ("overlay.json", INDEX):
        manifest["files"][name] = sha(stage / name)
    write_json(stage / MANIFEST, manifest)
    storage = {"format": FORMAT, "parameters": manifest["physical_parameters"],
               "parent_manifest_sha256": sha(PARENT / MANIFEST), "logical_manifest_sha256": sha(stage / MANIFEST),
               "encoded": encoded}
    write_json(stage / "storage.json", storage)
    with native_view(stage, OUT.parent) as scratch:
        with safe_open(scratch / GAIN_FILE, framework="pt", device="cpu") as f:
            if any(not exact(gain[key], f.get_tensor(key)) for key in gain):
                raise ValueError("The native loader view changed a packed BF16 bit pattern")
    then, now = size(PARENT), size(stage)
    stage.rename(OUT)
    write_json(REPORT / "physical_storage.json", {
        "protocol_sha256": sha(LOCK), "storage_sha256": sha(OUT / "storage.json"), "parent_file_bytes": then,
        "encoded_file_bytes": now, "measured_saved_bytes": then - now, "same_native_parameter_count": manifest["physical_parameters"],
        "gain_encoding_comparison": gain_evidence, "gain_tensor_count": len(gain), "encoded": encoded,
        "exact_other_tensors_in_rewritten_shards": untouched_count, "rewritten_shards": rewritten,
        "build_and_audit_seconds": perf_counter() - started,
    })
    print("Exact storage file bytes", then, now, "saved", then - now, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build",))
    cli.parse_args()
    torch.set_num_threads(4)
    build()
