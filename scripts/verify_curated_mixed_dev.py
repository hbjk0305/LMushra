"""Verify the published mixed-development split against its paired audio and unique caption rows."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import json
import numpy as np
import soundfile as sf


def check(folder):
    groups, parents, refs, digests = {}, {}, {}, {}
    pairs = {}
    labels = Counter()
    # Check actual decoded audio in development; reuse archived digests for full train.
    cache = {}
    for split in ("valid","train"):
        groups[split], parents[split], refs[split], digests[split] = set(),set(),set(),set()
        with (folder/(split+".caption.jsonl")).open("rb") as captions, (folder/(split+".metadata.jsonl")).open("rb") as side:
            for i,(raw,metadata) in enumerate(zip_longest(captions,side)):
                row,m=json.loads(raw),json.loads(metadata)
                a,pid=m["artifact"],m["pair_id"]
                assert pid not in pairs and (m["caption_split"],m["caption_row"])==(split,i)
                assert set(row)=={"messages","audios"} and [v["role"] for v in row["messages"]]==["user","assistant"]
                v=m["v2_pair"]
                audio=v["audios"] if a=="none" else [v["audio_paths"][k] for k in ("reference","degraded")]
                assert row["audios"]==audio and row["messages"][-1]["content"]==m["description"]
                assert (audio[0]==audio[1]) == (a=="none")
                ref=m["reference_id"]
                expected=[ref,ref if a=="none" else v["sha256"]["degraded"]]
                if split=="valid":
                    for name,h in zip(audio,expected):
                        if name not in cache:
                            path=Path(name)
                            cache[name]=sha256(path.read_bytes()).hexdigest()
                            pcm,sr=sf.read(path,dtype="float32")
                            assert sr==44100 and pcm.shape==(441000,) and np.isfinite(pcm).all()
                        assert cache[name]==h
                groups[split].add(m["source_group"])
                parents[split].add(m["source_eligibility"]["parent_sha256"])
                refs[split].add(ref)
                digests[split].update(expected)
                pairs[pid]=(split,a,sha256(raw).digest())
                labels[split,a]+=1
    assert all(d["train"].isdisjoint(d["valid"]) for d in (groups,parents,refs,digests))
    counts=Counter()
    seen=set()
    with (folder/"train.balanced.jsonl").open("rb") as captions,(folder/"train.balanced.ids.jsonl").open("rb") as ids:
        for cap,record in zip_longest(captions,ids):
            pid=json.loads(record)["pair_id"]
            split,a,digest=pairs[pid]
            assert split=="train" and sha256(cap).digest()==digest
            counts[a]+=1
            seen.add(pid)
    assert seen=={p for p,(s,_,_) in pairs.items() if s=="train"}
    assert len(pairs)==414369 and counts=={"LP":97695,"SH":97695,"UN":97695,"QN":97695,"none":43420}
    assert labels["valid","none"]==96 and all(labels["valid",a]==216 for a in ["LP","SH","UN","QN"])
    print(json.dumps({"unique_pair_rows":len(pairs),"balanced_rows":sum(counts.values()),
        "dev_audio_files_hashed_and_decoded_by_path":len(cache),
        "cross_split_reference_or_processed_digest_overlap":0,"source_group_overlap":0},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    check(parser.parse_args().folder)
