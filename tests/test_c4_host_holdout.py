import gzip
import json
import runpy
from pathlib import Path


def test_fresh_shard_excludes_hosts_and_duplicate_excerpts(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    module = runpy.run_path(str(scripts / "prepare_c4_host_holdout.py"))
    pick = module["pick"]
    monkeypatch.setitem(pick.__globals__, "PER_SHARD", 2)
    monkeypatch.setitem(pick.__globals__, "C4_CHARACTERS", 10)
    source = tmp_path / "sample.json.gz"
    pages = (
        ("https://www.old.example/p", "excludedxx"),
        ("https://a.example/p1", "firstfirst"),
        ("https://www.a.example/p2", "secondpage"),
        ("https://b.example/p", "duplicatex"),
        ("https://c.example/p", "duplicatex"),
        ("https://skip.example/p", "oldexcerpt"),
    )
    with gzip.open(source, "wt", encoding="utf-8") as output:
        for url, text in pages:
            output.write(json.dumps({"url": url, "text": text}) + "\n")
    original = {"old.example"}
    seen = {module["text_id"]("oldexcerpt")}
    first, records = pick(source, 2, original.copy(), seen.copy())
    assert len(first) == 2
    assert len({item["canonical_hostname"] for item in records}) == 2
    assert len({item["sha256"] for item in records}) == 2
    assert not ({item["canonical_hostname"] for item in records} & original)
    assert not ({item["sha256"] for item in records} & seen)
    assert pick(source, 2, original.copy(), seen.copy()) == (first, records)
