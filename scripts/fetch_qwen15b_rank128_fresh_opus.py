import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen

root=Path("/tmp/dry_disutil_20261218/qwen15b_rank128_script_repair/opus_raw")
root.mkdir(parents=True,exist_ok=True)
revision="805090dc28bf78897da9641cdf08b61287580df9"
api="https://huggingface.co/api/datasets/Helsinki-NLP/opus-100"
headers={"User-Agent":"dry-disutil-heldout/1"}
head=json.loads(urlopen(Request(api,headers=headers),timeout=20).read())
if head["sha"]!=revision:
    raise ValueError(f"Official OPUS revision changed: {head['sha']}")
pairs=("ar-en","en-ru","en-hi","en-ja","en-zh")
offsets=tuple(65536+100*k for k in range(6))+(81920,122880,163840,204800,245760,286720,327680,368640)

def fetch(which):
    pair,offset=which
    params={"dataset":"Helsinki-NLP/opus-100","config":pair,"split":"train","offset":offset,"length":100}
    url="https://datasets-server.huggingface.co/rows?"+urlencode(params)
    dest=root/f"{pair}-{offset}.json"
    if dest.exists():
        raw=dest.read_bytes()
    else:
        for attempt in range(3):
            try:
                raw=urlopen(Request(url,headers=headers),timeout=25).read()
            except OSError:
                if attempt==2: raise
            else:
                break
    data=json.loads(raw)["rows"]
    if [row["row_idx"]for row in data]!=list(range(offset,offset+100)):
        raise ValueError(f"Non-contiguous OPUS source {pair}/{offset}")
    dest.write_bytes(raw)
    return {"pair":pair,"offset":offset,"length":100,"url":url,"path":str(dest),"sha256":hashlib.sha256(raw).hexdigest()}

with ThreadPoolExecutor(max_workers=5)as executor:
    out=list(executor.map(fetch,((p,o)for p in pairs for o in offsets)))
(root/"manifest.json").write_text(json.dumps({"repo":"Helsinki-NLP/opus-100","revision":revision,"official_split":"train",
                                            "raw_future_evaluation_only":out},indent=2)+"\n")
print("Locked raw disjoint-source candidates",len(out),sum(r["length"]for r in out))
