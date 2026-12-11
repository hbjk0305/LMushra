"""Publish a team-facing, stable-ID catalog from immutable DeepMUSHRA manifests."""
import collections
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

H = Path(__file__).resolve().parents[1]
ROOT = H.parents[1]
V2 = H.with_name("phase1_real_speech_music_v2")
V1 = H.with_name("phase1_real_speech_music_v1") / "manifests/checkpoint_1000000"
TEACHER = ROOT / "annotations/caption-poc-fast-v3/run/snapshots/population_1000000/calibrated_llm"
M = V2 / "manifests"
REL = H / "release"
OUT = H / ".team-catalog-building"
PARTS = OUT / "parts"
SPLITS = ("train", "valid")
BASE = M / "base_audio_index.jsonl"
INDEX = {}
PATHS = {}
FILES = {}
COUNTS = collections.Counter()

def rows(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)

def encode(obj):
    return (json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()

def fetch(path, offset):
    if path not in FILES:
        FILES[path] = path.open("rb")
    f = FILES[path]
    if f.tell() != offset:
        f.seek(offset)
    return json.loads(f.readline())

def unique_add(mapping, key, value):
    if key in mapping:
        raise ValueError("Duplicate key: " + str(key))
    mapping[key] = value

def offsets(label, path):
    idx = {}
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            unique_add(idx, json.loads(line)["pair_id"], pos)
    PATHS[label] = path
    INDEX[label] = idx

def lookup(label, pid):
    off = INDEX[label].get(pid)
    if off is None:
        return None
    obj = fetch(PATHS[label], off)
    assert obj["pair_id"] == pid
    return obj

def index_inputs():
    global REFS, IDENTITY_BY_REF, CAP, V1_TEACH, REJECT, GROUP, VAR, ENERGY, REF_ORIGIN
    REFS = {r["reference_id"]: r for r in rows(M / "source_eligibility.jsonl")}
    IDENTITY_BY_REF = {r["reference_id"]: r["pair_id"] for r in rows(M / "virtual_identities.jsonl")}
    CAP = {}
    for split, path in (("train", REL / "train.unique.jsonl"), ("valid", V2 / "views/caption_sft/valid.jsonl")):
        for i, r in enumerate(rows(path)):
            a,b = r["audios"]
            pid = IDENTITY_BY_REF[Path(a).stem] if a == b else Path(b).parent.name
            assert set(r) == {"messages", "audios"} and r["messages"][-1]["role"] == "assistant"
            unique_add(CAP, pid, (split, i, a, b, r["messages"][-1]["content"]))
    offsets("compact", REL / "train.metadata.jsonl")
    offsets("curation", REL / "decisions.jsonl")
    for s in SPLITS:
        for name in ("caption_audit","caption_grounding_delta"):
            offsets(name+s, M / (name+"_"+s+".jsonl"))
        offsets("v2side"+s, V2 / "views/caption_sidecars" / (s+".jsonl"))
    with sqlite3.connect((V2/"audit/index.sqlite").as_uri()+"?mode=ro",uri=True) as db:
        V1_TEACH = dict(db.execute("select id,md from captions"))
        # Select a genuine production row per reference to recover its recording metadata.
        REF_ORIGIN = {ref:(split, md) for ref,split,md in db.execute("select ref,split,min(md) from p group by ref,split")}
    REJECT = json.loads((V2/"audit/caption_rejections.json").read_bytes())
    assert not (REJECT.keys() & V1_TEACH.keys())
    GROUP, VAR, ENERGY = {}, {}, collections.defaultdict(list)
    for g in rows(M/"counterfactual_groups.jsonl"):
        unique_add(GROUP,g["reference_id"],g["group_id"])
        for v in g["variants"]:
            # The remaining variant fields duplicate the base index or its calibration.
            unique_add(VAR,v["pair_id"],v)
    for e in rows(M/"energy_matches.jsonl"):
        for pid in e["pair_ids"]:
            ENERGY[pid].append(e)
    print("indexed",len(CAP),len(V1_TEACH),len(REFS),flush=True)

def make(pair, kind):
    pid, ref, split = (pair[k] for k in ("pair_id","reference_id","split"))
    artifact = pair["artifact"]
    member = CAP.get(pid)
    eligible = REFS[ref]
    assert eligible["split"] == split and eligible["source_group"] == pair["source_group"]
    compact, review = lookup("compact",pid), lookup("curation",pid)
    side = lookup("v2side"+split,pid)
    audit = lookup("caption_audit"+split,pid)
    delta = lookup("caption_grounding_delta"+split,pid)
    record = {"pair_id":pid,"reference_id":ref,"source_group":pair["source_group"],"source_split":split,
              "caption_split":member[0] if member else None,"caption_row":member[1] if member else None,
              "pair_kind":kind,"artifact":artifact,"corpus":eligible["corpus"],"domain":pair["domain"]}
    teacher = original = metadata = None
    if kind == "production":
        original = fetch(V1/(split+".metadata.jsonl"), pair["v1_metadata_byte_offset"]).copy()
        assert original["sample_id"] == pid
        metadata = original.pop("metadata")
        assert metadata["sample_id"] == pid
        source = metadata["source"]
        if pid in V1_TEACH:
            teacher = fetch(TEACHER/(split+".metadata.jsonl"), V1_TEACH[pid]).copy()
            assert teacher["sample_id"] == pid
            if teacher["metadata"] == metadata:
                del teacher["metadata"]   # the identical object is already stored in metadata
        else:
            assert pid in REJECT
        cal = pair["calibration"]
        q, loss, category = (cal.get(k) for k in ("estimated_quality_mean","estimated_quality_loss_proxy","estimated_quality_category"))
        q_source = "transferred_calibration" if q is not None else None
        paths = pair["audio_paths"]
        audios = [paths["reference"],paths["degraded"]]
    else:
        ref_split, md = REF_ORIGIN[ref]
        assert ref_split == split
        v1_src = fetch(V1/(split+".metadata.jsonl"),md)
        source = v1_src["metadata"]["source"]
        assert ref == Path(v1_src["audio_paths"][0] if isinstance(v1_src["audio_paths"],list) else v1_src["audio_paths"]["reference"]).stem
        audios = pair["audios"]
        identity = kind == "identity"
        q,loss,category = (100,0,None) if identity else (pair.get("quality_proxy"),None,None)
        q_source = "exact_identity_convention" if identity else None
        assert (audios[0] == audios[1]) == identity
    if member:
        assert member[0] == split and eligible["eligible"] and [member[2],member[3]] == audios
        assert side and kind != "diagnostic"
        if split == "train":
            assert compact and compact["description"] == member[4] and compact["estimated_quality_mean"] == q
        elif kind == "production":
            assert (delta or audit)["selected_text"] == member[4], (pid, "valid caption history")
        else:
            assert pair["description"] == member[4]
    else:
        assert compact is None
    record.update(processing_level=pair.get("level"), parameters=pair.get("parameters"), estimated_quality_mean=q,
        estimated_quality_loss_proxy=loss, estimated_quality_category=category, quality_target_source=q_source,
        estimated_severity=(side or pair).get("estimated_severity"), perceived_severity=pair.get("perceived_severity"),
        human_mushra_score=(metadata or {}).get("perceptual_annotation",{}).get("human_mushra_score"),
        description=member[4] if member else None,source_eligibility=eligible,
        counterfactual_group_id=GROUP.get(ref),counterfactual_variant=VAR.get(pid),energy_matches=ENERGY.get(pid,[]),
        v2_pair=pair,metadata=metadata,production_record=original,
        teacher_record=teacher,teacher_rejection=REJECT.get(pid),v2_caption_sidecar=side,
        v2_caption_audit=audit,v2_grounding_delta=delta,curation_decision=review,curated_sidecar=compact)
    if metadata is None:
        record["reference_source"] = source
    return record

def render(job):
    part,start,end,path,kind=job
    counts = collections.Counter()
    with path.open("rb") as f, (PARTS/f"{part}.jsonl").open("wb") as out, (PARTS/f"{part}.valid").open("wb") as val:
        f.seek(start)
        while f.tell()<end:
            pair=json.loads(f.readline())
            r=make(pair,kind)
            line=encode(r)
            out.write(line)
            if r["caption_split"]=="valid":
                val.write(line)
            counts[(kind,r["caption_split"] or "no_caption",r["artifact"])]+=1
    print("wrote partition",part,sum(counts.values()),flush=True)
    return counts

def spans(path, n):
    size=path.stat().st_size
    cuts=[0]
    with path.open("rb") as f:
        for k in range(1,n):
            f.seek(size*k//n)
            f.readline()
            cuts.append(f.tell())
    return zip(cuts,cuts[1:]+[size])

def digest(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):
            d.update(block)
    return d.hexdigest()

def publish(jobs, allcounts):
    counts=sum(allcounts,collections.Counter())
    membership=collections.Counter()
    for (kind,split,artifact),n in counts.items():
        membership[split]+=n
    assert membership["train"]==449016 and membership["valid"]==729 and sum(counts.values())==1026016
    assert len(CAP)==membership["train"]+membership["valid"]
    valrows=[]
    with (OUT/"metadata.jsonl").open("wb") as dst:
        for part,*_ in jobs:
            fragment=PARTS/f"{part}.jsonl"
            with fragment.open("rb") as f:
                shutil.copyfileobj(f,dst,8<<20)
            fragment.unlink()
            valrows.extend(rows(PARTS/f"{part}.valid"))
    valrows.sort(key=lambda r:r["caption_row"])
    assert [r["caption_row"] for r in valrows]==list(range(729))
    with (OUT/"valid.metadata.jsonl").open("wb") as f:
        for r in valrows: f.write(encode(r))
    for name, target in {
        "train.caption.jsonl": REL/"train.unique.jsonl", "train.balanced.jsonl":REL/"train.epoch0.jsonl",
        "train.balanced.ids.jsonl":REL/"train.epoch0.ids.jsonl","valid.caption.jsonl":V2/"views/caption_sft/valid.jsonl"}.items():
        (OUT/name).symlink_to(os.path.relpath(target,OUT))
    balanced=collections.Counter()
    for ids in rows(OUT/"train.balanced.ids.jsonl"):
        split,_,a,b,_=CAP[ids["pair_id"]]
        assert split=="train"
        balanced["identity" if a==b else "changed"]+=1
    assert balanced=={"identity":47016,"changed":423144}
    totals={"rows":sum(counts.values()),"balanced_training_exposures":balanced,
        "counts":[{"kind":k,"caption_split":s,"artifact":a,"count":n} for (k,s,a),n in sorted(counts.items())],
        "validation_policy":"Parent V2 validation captions preserved verbatim; no training-only curation applied."}
    (OUT/"verification.json").write_text(json.dumps(totals,indent=2)+"\n")
    shutil.copyfile(H/"code/team_catalog_README.md",OUT/"README.md")
    shutil.rmtree(PARTS)  # only ephemeral partitions generated by this invocation
    with (OUT/"SHA256SUMS").open("w") as f:
        for p in sorted(OUT.iterdir()):
            if p.name!="SHA256SUMS":
                f.write(f"{digest(p)}  {p.name}\n")
    if (H/"team").exists(): raise FileExistsError(H/"team")
    OUT.rename(H/"team")
    print("published", totals["rows"],flush=True)

def main():
    if (H/"team").exists(): raise FileExistsError(H/"team")
    OUT.mkdir(exist_ok=True)
    PARTS.mkdir(exist_ok=True)
    index_inputs()
    jobs=[(i,a,b,BASE,"production") for i,(a,b) in enumerate(spans(BASE,16))]
    for path,k in [(M/"virtual_identities.jsonl","identity"),(M/"targeted_audio.jsonl","diagnostic")]:
        jobs.append((len(jobs),0,path.stat().st_size,path,k))
    with mp.get_context("fork").Pool(6) as pool:
        results=pool.map(render,jobs,chunksize=1)
    publish(jobs,results)

if __name__=="__main__":
    main()

