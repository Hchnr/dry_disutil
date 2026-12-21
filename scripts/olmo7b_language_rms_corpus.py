"""Freeze new official training documents for language-sensitive RMS calibration."""

import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from tokenizers import Tokenizer

import olmo32b_last_ffn_author_windows as pg
import olmo7b_alias_reallocate as inherited

REPORT=inherited.REPORT.with_name("shared_qk_rms_language")
OUTPUT=REPORT/"corpus.json"
SALT="olmo7b-language-jacobian-rms-v1"
GUIDE_LENGTHS=(65,97,129,129)
FIT_LENGTHS=(65,129,129,193,257,257)
CHECK_LENGTHS=(65,65,97,129,129,129,193,257,257,257,257,257,257,257,257,257)


def select():
    if OUTPUT.exists():
        return inherited.read(OUTPUT)
    REPORT.mkdir(parents=True,exist_ok=True)
    domains=("pg19_train","c4_train")
    chronology=GUIDE_LENGTHS+FIT_LENGTHS+CHECK_LENGTHS
    used={k:set() for k in ("id","source_sha256","host")}
    old_paths=set(REPORT.parent.glob("*/protocol.json"))|{inherited.alg.LOCK}
    for path in sorted(old_paths):
        for row in inherited.documents(inherited.read(path)):
            for field,values in used.items():
                if isinstance(row.get(field),str):
                    values.add(row[field])
    host_file=Path("data/query_c4_host_holdout/provenance.json")
    used["host"].update(r["canonical_hostname"] for r in inherited.read(host_file))
    tok=Tokenizer.from_file(str(inherited.old.PARENT/"tokenizer.json"))
    with patch.multiple(pg,SALT=SALT,PG_FIT=0,PG_CHECK=34,PG_PREFIX=256):
        raw,list_hash,list_count=pg.pg_documents(tok)
    books=[r for r in raw["check"] if not any(r.get(k) in v for k,v in used.items())]
    if len(books)<len(chronology):
        raise ValueError(f"Only {len(books)} fresh PG19 author-blocked sources available")
    books=[r|{"ids":r["ids"][:length]} for r,length in zip(books[:len(chronology)],chronology,strict=True)]
    used["source_sha256"].update(r["source_sha256"] for r in books)
    prior=inherited.prior
    if inherited.digest(prior.TRAIN_C4)!=prior.TRAIN_C4_SHA256:
        raise ValueError("Official C4 TRAIN shard changed")
    c4=[]
    with gzip.open(prior.TRAIN_C4,"rt",encoding="utf-8") as stream:
        for i,line in enumerate(stream):
            if i>=65536 or len(c4)==len(chronology):
                break
            ident=f"official-c4-en-train-00000/{i}"
            order=hashlib.sha256(f"{SALT}/c4/{ident}".encode()).digest()
            if order[0]>5 or ident in used["id"]:
                continue
            raw=json.loads(line)
            hostname=(urlsplit(raw["url"]).hostname or "").lower().rstrip(".")
            digest=hashlib.sha256(prior.canonical(raw["text"]).encode()).hexdigest()
            if not hostname or hostname in used["host"] or digest in used["source_sha256"]:
                continue
            length=chronology[len(c4)]
            ids=tok.encode(raw["text"][:32768],add_special_tokens=False).ids
            if len(ids)<length:
                continue
            offset=int.from_bytes(order[1:5],"big")%max(1,len(ids)-length+1)
            c4.append({"id":ident,"domain":domains[1],"source_sha256":digest,"host":hostname,
                       "token_offset":offset,"ids":ids[offset:offset+length]})
            used["host"].add(hostname)
            used["source_sha256"].add(digest)
    if len(c4)!=len(chronology):
        raise ValueError("Not enough fresh official C4 hosts")
    start,stop=len(GUIDE_LENGTHS),len(GUIDE_LENGTHS)+len(FIT_LENGTHS)
    parts={"calibration":books[:start]+c4[:start],"fit":books[start:stop]+c4[start:stop],
           "check":books[stop:]+c4[stop:]}
    for k in used:
        a,b,c=({r[k] for r in part if k in r} for part in parts.values())
        if a&b or a&c or b&c:
            raise ValueError(f"New splits overlap by {k}")
    files=(Path(__file__),Path(pg.__file__),Path("scripts/prepare_pg19.py"),host_file,*sorted(old_paths))
    payload=parts|{"pins":{str(p):inherited.digest(p) for p in files},
                   "official_pg19_train_list_sha256":list_hash,"official_pg19_train_list_count":list_count,
                   "official_c4_train_sha256":prior.TRAIN_C4_SHA256,
                   "guide_length_policy":list(GUIDE_LENGTHS),"fit_length_policy":list(FIT_LENGTHS),
                   "check_length_policy":list(CHECK_LENGTHS)}
    inherited.save(OUTPUT,payload)
    print("Frozen fresh corpus", {k:len(v) for k,v in parts.items()},flush=True)
    return payload


if __name__=="__main__":
    select()
