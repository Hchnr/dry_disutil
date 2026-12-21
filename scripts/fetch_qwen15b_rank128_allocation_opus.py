"""Fetch pinned OPUS source rows for disjoint training-only and evaluation slices."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

OUT = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_target_allocation/opus_raw")
REPO = "Helsinki-NLP/opus-100"
REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
TRAIN = ("ar-en", "en-zh", "en-ru")
TRAIN_OFFSETS = (12288, 33792, 49152, 61440)
TEST = ("ar-en", "en-zh", "en-ru", "en-hi", "en-ja")
TEST_OFFSETS = (380928,393216,405504,417792,430080,442368,454656,466944,479232,491520,503808,516096,528384)
HEADERS = {"User-Agent": "dry-disutil-registered-opus-slices/1"}


def fetch(item):
    purpose,pair,offset=item
    params={"dataset":REPO,"config":pair,"split":"train","offset":offset,"length":100}
    url="https://datasets-server.huggingface.co/rows?"+urlencode(params)
    path=OUT/f"{purpose}-{pair}-{offset}.json"
    if path.is_file():
        response=path.read_bytes()
    else:
        for attempt in range(3):
            try:
                response=urlopen(Request(url, headers=HEADERS),timeout=25).read()
            except OSError:
                if attempt==2:
                    raise
            else:
                break
    data=json.loads(response)
    if [row["row_idx"]for row in data["rows"]]!=list(range(offset,offset+100)):
        raise ValueError(f"Changed fixed official row ranges for {pair}/{offset}")
    path.write_bytes(response)
    return {"use":purpose,"pair":pair,"offset":offset,"length":100,"uri":url,"file":str(path),
            "sha256":hashlib.sha256(response).hexdigest()}


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    meta=json.loads(urlopen(Request("https://huggingface.co/api/datasets/"+REPO,headers=HEADERS),timeout=20).read())
    if meta["sha"]!=REVISION:
        raise ValueError("Official OPUS-100 revision changed")
    jobs=[("fit_only",p,i)for p in TRAIN for i in TRAIN_OFFSETS]+[
          ("independent_evaluation",p,i)for p in TEST for i in TEST_OFFSETS]
    with ThreadPoolExecutor(max_workers=8)as pool:
        files=list(pool.map(fetch,jobs))
    (OUT/"manifest.json").write_text(json.dumps({"repo":REPO,"revision":REVISION,"split":"train","files":files},indent=2)+"\n")
    print("Independent source manifest",len(files),"of 100 numbered rows each",flush=True)
