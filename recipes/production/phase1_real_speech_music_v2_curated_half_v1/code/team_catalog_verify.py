"""Validate all catalog IDs and materialize an aligned full-metadata training sidecar."""
from collections import Counter, defaultdict
from itertools import zip_longest
import json, hashlib, multiprocessing as mp, os
from pathlib import Path
from team_catalog import H, V2, REL, digest, spans

D=H/"team"
META=D/"metadata.jsonl"

def check_chunk(bounds):
    lo,hi=bounds
    keys=set()
    groups=defaultdict(set)
    caption_rows=[]
    counts=Counter()
    with META.open("rb") as f:
        f.seek(lo)
        while f.tell()<hi:
            offset=f.tell()
            r=json.loads(f.readline())
            pid=r["pair_id"]
            assert pid not in keys
            keys.add(pid)
            v=r["v2_pair"]
            assert v["pair_id"]==pid and v["reference_id"]==r["reference_id"]
            kind,split,a=r["pair_kind"],r["caption_split"],r["artifact"]
            counts[kind]+=1
            assert r["human_mushra_score"] is None
            if r["teacher_record"] is not None: counts["teacher_accepted"]+=1
            if r["teacher_rejection"] is not None: counts["teacher_rejected"]+=1
            if kind=="identity":
                assert a=="none" and r["estimated_quality_mean"]==100 and r["estimated_quality_loss_proxy"]==0
                assert v["audios"][0]==v["audios"][1] and v["residual"]["kind"]=="virtual_zero"
            if kind=="diagnostic": assert split is None
            if r["estimated_quality_mean"] is not None:
                assert abs(r["estimated_quality_loss_proxy"]+r["estimated_quality_mean"]-100)<1e-7
            if split:
                assert r["source_eligibility"]["eligible"] and r["source_split"]==split
                groups[split].add(r["source_group"])
                # The loader has no ID field; match the two ordered paths and the exact caption.
                audios=v["audios"] if kind=="identity" else [v["audio_paths"][k] for k in ("reference","degraded")]
                signature=sign(audios,r["description"])
                caption_rows.append((split,r["caption_row"],offset,pid,signature,a))
    return keys,groups,caption_rows,counts

def sign(audios,caption):
    return hashlib.sha256(json.dumps([*audios,caption],ensure_ascii=False).encode()).digest()

def signature(row):
    assert set(row)=={"audios","messages"} and len(row["audios"])==2 and row["messages"][-1]["role"]=="assistant"
    return sign(row["audios"],row["messages"][-1]["content"])

def main():
    if (D/"alignment.json").exists(): raise FileExistsError(D/"alignment.json")
    ids=set()
    groups=defaultdict(set)
    orders=defaultdict(dict)
    counts=Counter()
    with mp.Pool(6) as pool:
        for keys,g,records,summary in pool.imap_unordered(check_chunk,list(spans(META,36))):
            assert ids.isdisjoint(keys)
            ids.update(keys); counts.update(summary)
            for s,values in g.items(): groups[s].update(values)
            for s,n,offset,pid,sig,a in records:
                assert n not in orders[s]
                orders[s][n]=(offset,pid,sig,a)
    assert counts=={"production":1000000,"identity":25892,"diagnostic":124,"teacher_accepted":999773,"teacher_rejected":227}
    assert len(ids)==1026016 and groups["train"].isdisjoint(groups["valid"])
    print("Unique IDs, scores, source groups and teacher counts verified.",flush=True)
    trainfile=D/".train.metadata.partial"
    train_ids={}
    with META.open("rb") as master, trainfile.open("wb") as trainout, (D/"valid.metadata.jsonl").open("rb") as valid:
        for s,expected in [("train",449016),("valid",729)]:
            assert sorted(orders[s])==list(range(expected))
            with (D/(s+".caption.jsonl")).open("rb") as listing:
                for i in range(expected):
                    off,pid,sig,a=orders[s][i]
                    assert signature(json.loads(listing.readline()))==sig
                    master.seek(off); raw=master.readline()
                    if s=="valid":
                        assert valid.readline()==raw
                    else:
                        trainout.write(raw)
                        train_ids[pid]=(sig,a)
                assert not listing.readline()
        assert not valid.readline()
    balanced=Counter()
    exposure=Counter()
    with (D/"train.balanced.jsonl").open("rb") as caps, (D/"train.balanced.ids.jsonl").open("rb") as idsfile:
        for cap,identity in zip_longest(caps,idsfile):
            pid=json.loads(identity)["pair_id"]
            expected,a=train_ids[pid]
            assert signature(json.loads(cap))==expected
            balanced[a]+=1
            exposure[pid]+=1
    assert balanced=={"none":47016,"LP":105786,"SH":105786,"UN":105786,"QN":105786}
    assert set(exposure)==set(train_ids)
    assert all(count==1 for pid,count in exposure.items() if train_ids[pid][1]!="none")
    trainfile.replace(D/"train.metadata.jsonl")
    results={"distinct_catalog_pair_ids":len(ids),"train_validation_source_group_overlap":0,
        "unique_source_groups":{s:len(v) for s,v in groups.items()},"verified_counts":dict(counts),
        "aligned_unique_train_rows":len(orders["train"]),"aligned_valid_rows":len(orders["valid"]),
        "verified_balanced_caption_id_rows":sum(balanced.values()),"balanced_artifacts":dict(balanced)}
    (D/"alignment.json").write_text(json.dumps(results,indent=2)+"\n")
    old=(D/"SHA256SUMS").read_text()
    for n in ["alignment.json","train.metadata.jsonl"]:
        old+=f"{digest(D/n)}  {n}\n"
    temp=D/".SHA256SUMS.partial"
    temp.write_text(old)
    temp.replace(D/"SHA256SUMS")
    print(results,flush=True)

if __name__=="__main__": main()

