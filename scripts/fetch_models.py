"""Download only pinned inference files. Verify the LFS SHA256 or Git blob ID."""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

HUB = "https://huggingface.co"
CHUNK = 4 * 1024 * 1024
LOCAL = threading.local()


def fetch(url, start=None, end=None):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
    for attempt in range(8):
        try:
            headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
            r = LOCAL.client.get(url, headers=headers, timeout=(20, 130))
            r.raise_for_status()
            if start is not None and (
                r.status_code != 206
                or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/")
                or len(r.content) != end - start + 1
            ):
                raise ValueError((r.status_code, r.headers.get("Content-Range"), len(r.content)))
            return r.content
        except (requests.RequestException, ValueError) as error:
            print(
                "retry",
                url.split("/")[-1],
                start,
                attempt,
                type(error).__name__,
                getattr(getattr(error, "response", None), "status_code", None),
                flush=True,
            )
            if attempt == 7:
                raise
            time.sleep(min(2**attempt, 20))


def digest(path, meta):
    lfs = meta.get("lfs")
    if not path.exists() or path.stat().st_size != meta["size"]:
        return False
    h = hashlib.sha256() if lfs else hashlib.sha1(f"blob {meta['size']}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest() == (lfs or meta)["oid"]


def get_file(folder, url, m, pool):
    path = folder / m["path"]
    n = m["size"]
    if digest(path, m):
        return
    part = path.with_suffix(path.suffix + ".part")
    flags = part.with_suffix(f".{CHUNK}.progress")
    if n < CHUNK:
        part.write_bytes(fetch(url))
    else:
        done = set(map(int, flags.read_text().split())) if flags.exists() and part.exists() else set()
        with part.open("r+b" if part.exists() else "w+b", buffering=0) as f:
            f.truncate(n)

            def piece(i):
                block = fetch(url, i, min(n - 1, i + CHUNK - 1))
                if os.pwrite(f.fileno(), block, i) != len(block):
                    raise IOError("Short write")
                return i

            with flags.open("a") as log:
                tasks = [pool.submit(piece, i) for i in range(0, n, CHUNK) if i not in done]
                errors = []
                for task in cf.as_completed(tasks):
                    if task.exception() is not None:
                        errors.append(task.exception())
                        continue
                    i = task.result()
                    print(i, file=log, flush=True)
                    done.add(i)
                    if len(done) % 16 == 0:
                        print(
                            time.strftime("%H:%M:%S"),
                            folder.name,
                            path.name,
                            len(done) * CHUNK // (1024**2),
                            "MiB",
                            flush=True,
                        )
                if errors:
                    raise errors[0]
    if not digest(part, m):
        flags.unlink(missing_ok=True)
        raise ValueError(f"Verification failed for {path}")
    part.replace(path)
    flags.unlink(missing_ok=True)
    print(path, n, "verified", flush=True)


def model(name, info, chunks, files):
    repo, sha = info
    folder = Path("data/models") / name
    folder.mkdir(parents=True, exist_ok=True)
    entries = json.loads(fetch(f"{HUB}/api/models/{repo}/tree/{sha}"))
    entries = [
        r
        for r in entries
        if "/" not in r["path"]
        and (
            r["path"].endswith((".json", ".txt", ".jinja", ".safetensors"))
            or (name.startswith("pythia-") and r["path"] == "pytorch_model.bin")
        )
    ]
    if not any(e["path"].endswith((".safetensors", "pytorch_model.bin")) for e in entries):
        raise ValueError(f"No supported weights found for {name}")
    tasks = [
        files.submit(get_file, folder, f"{HUB}/{repo}/resolve/{sha}/{r['path']}", r, chunks)
        for r in sorted(entries, key=lambda e: e["size"])
    ]
    for t in cf.as_completed(tasks):
        t.result()
    tmp = folder / "source.json.tmp"
    tmp.write_text(json.dumps(dict(repo=repo, revision=sha, entries=entries), indent=2))
    tmp.replace(folder / "source.json")
    print("READY", name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="*")
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    configs = json.loads(Path("configs/models.json").read_text())
    with (
        cf.ThreadPoolExecutor(a.workers) as chunks,
        cf.ThreadPoolExecutor(16) as files,
        cf.ThreadPoolExecutor(3) as models,
    ):
        jobs = [models.submit(model, name, configs[name], chunks, files) for name in a.models or configs]
        for job in cf.as_completed(jobs):
            job.result()


if __name__ == "__main__":
    main()
