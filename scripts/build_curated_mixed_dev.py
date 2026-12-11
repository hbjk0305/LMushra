"""Publish a fixed, source-disjoint seven-corpus development view for new runs."""
import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import random
import shutil
import sqlite3

VERSION = "mixed_dev_v1"
SEED = 20261203
ART = ("LP", "SH", "UN", "QN")
# (number of source groups, number of unique development pairs)
DESIGN = {
    "AISHELL-3": (8, 80), "EARS": (8, 200), "HiFiTTS-clean": (1, 80),
    "VCTK-0.92": (12, 120), "GuitarSet": (1, 160),
    "MAESTRO-v3": (16, 160), "VocalSet-ordinary": (4, 160),
}


def rows(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def put(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def rank(*items):
    return sha256(json.dumps([VERSION, SEED, *items]).encode()).digest()


def hashfile(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keyed(row):
    return {k for k in row["wider_keys"] if k.split("|")[1] in {"work", "opus", "catalog", "book", "song", "chart"}}


def read_candidates(project, team):
    m = project / "production/phase1_real_speech_music_v2/manifests/source_eligibility.jsonl"
    ref = {r["reference_id"]: r for r in rows(m) if r["eligible"] and r["split"] == "train"}
    historic = set()
    for name in ["historical_train_provenance", "train_provenance", "02b_probe_train"]:
        f = project / "experiments/abx/perceptual_grounding_v2/manifests" / (name + ".jsonl")
        historic.update(r["group"] for r in rows(f))
    dbfile = team.parent / "work/build.sqlite"
    with sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True) as db:
        # Stable pair IDs link the curated selection, source registry and loader targets.
        items = {pid: (a, rid, level) for pid, a, rid, level in db.execute(
            "select c.id,c.a,c.ref,c.lev from candidates c join selected s using(id)")}
        for (entry,) in db.execute("select record from identities"):
            r = json.loads(entry)
            assert r["pair_id"] not in items
            items[r["pair_id"]] = ("none", r["reference_id"], None)
    assert len(items) == 449016
    return ref, items, historic


def select_development(ref, items, historic):
    by_corpus = defaultdict(lambda: defaultdict(list))
    for rid, info in ref.items():
        by_corpus[info["corpus"]][info["source_group"]].append(rid)
    hold = set()
    domains = {}
    for corpus, (n_groups, n_rows) in DESIGN.items():
        groups = by_corpus[corpus]
        candidates = sorted(groups, key=lambda g: (g in historic, rank("group", g)))
        chosen = candidates[:n_groups]
        assert len(chosen) == n_groups < len(groups)
        hold.update(chosen)
        domains[corpus] = {r for g in chosen for r in groups[g]}
        if corpus == "GuitarSet":
            # All guitarists play some of the same charts. Hold out both player and repertoire.
            chart_keys = sorted({k for r in domains[corpus] for k in keyed(ref[r])}, key=lambda k: rank("chart", k))
            charts = set()
            for chart in chart_keys:
                charts.add(chart)
                permitted = {r for r in domains[corpus] if keyed(ref[r]) & charts}
                if len(charts) >= 3 and len(permitted) >= n_rows // 10:
                    domains[corpus] = permitted
                    break
            else:
                raise ValueError("Insufficient independent guitar chart coverage")
    available = defaultdict(list)
    for pid, (a, rid, level) in items.items():
        corpus = ref[rid]["corpus"]
        if rid in domains[corpus]:
            available[corpus, a].append((pid, rid, level))

    panel = set()
    for corpus, (_, n_rows) in DESIGN.items():
        ref_use, parent_use = Counter(), Counter()
        for a in ("none", *ART):
            quota = n_rows // 10 if a == "none" else n_rows * 9 // 40
            group_count, level_count, pair_ref = Counter(), Counter(), Counter()
            buckets = defaultdict(list)
            for pid, rid, level in available[corpus, a]:
                buckets[ref[rid]["source_group"]].append((rank("pair",pid),pid,rid,level))
            for _ in range(quota):
                nonempty = [g for g in buckets if buckets[g]]
                if not nonempty:
                    raise ValueError(f"Insufficient {corpus}/{a} candidates for quota {quota}")
                g = min(nonempty, key=lambda group:(group_count[group],rank("round",a,group)))
                def priority(row):
                    tie, _, rid, level = row
                    # Half fixed and half continuous where supported. Spread fixed selections over Q1–Q5.
                    tier = "continuous" if level == "continuous" else "fixed"
                    return (pair_ref[rid], level_count[tier], parent_use[ref[rid]["parent_sha256"]],
                            ref_use[rid], level_count["level:"+str(level)], tie)
                idx = min(range(len(buckets[g])), key=lambda i: priority(buckets[g][i]))
                _, pid, rid, level = buckets[g].pop(idx)
                assert pid not in panel
                panel.add(pid)
                group_count[g] += 1
                pair_ref[rid] += 1
                level_count["continuous" if level == "continuous" else "fixed"] += 1
                level_count["level:"+str(level)] += 1
                ref_use[rid] += 1
                parent_use[ref[rid]["parent_sha256"]] += 1
    assert len(panel) == sum(n for _,n in DESIGN.values())
    return hold, panel


def balanced_train(ids, items, ref):
    by_art = defaultdict(list)
    for pid in ids:
        by_art[items[pid][0]].append(pid)
    unit = (max(len(by_art[a]) for a in ART) + 8) // 9
    targets = {**dict.fromkeys(ART, 9*unit), "none": 4*unit}
    order = []
    for a, target in targets.items():
        remaining = sorted(by_art[a])
        assert 0 < len(remaining) <= target
        order += remaining
        # Cover each group once per round before taking another extra from it.
        per_group = defaultdict(list)
        for pid in sorted(remaining, key=lambda p: rank("repeat",p)):
            per_group[ref[items[pid][1]]["source_group"]].append(pid)
        groups = sorted(per_group, key=lambda g: rank("cycle",a,g))
        queues = deque(deque(per_group[g]) for g in groups)
        extra_order = []
        while queues:
            current = queues.popleft()
            extra_order.append(current.popleft())
            if current:
                queues.append(current)
        for j in range(target-len(remaining)):
            order.append(extra_order[j % len(extra_order)])
    random.Random(SEED).shuffle(order)
    return order


def main(project, dest):
    project, dest = project.resolve(), dest.resolve()
    team = project/"production/phase1_real_speech_music_v2_curated_half_v1/team"
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    stage = dest.with_name("." + dest.name + ".building")
    stage.mkdir()
    ref, items, historic = read_candidates(project, team)
    hold, panel = select_development(ref, items, historic)
    dev_refs = {items[p][1] for p in panel}
    parents = {r["parent_sha256"] for r in ref.values() if r["source_group"] in hold}
    aliases = {k for rid in dev_refs for k in keyed(ref[rid])}
    allowed = {rid for rid,r in ref.items() if r["source_group"] not in hold
               and r["parent_sha256"] not in parents and not (keyed(r) & aliases)}
    train_ids = {pid for pid,(_,rid,_) in items.items() if rid in allowed}
    assert train_ids.isdisjoint(panel)
    assert {ref[r]["source_group"] for r in dev_refs} == hold
    # Recover the caption ID from its audio roles, independently of metadata ordering.
    identity = {rid:p for p,(a,rid,_) in items.items() if a=="none"}
    members = {p:"train" for p in train_ids}
    members.update(dict.fromkeys(panel,"valid"))
    index, positions, caption_digest = {}, {}, {}
    expected = Counter(members.values())
    with ExitStack() as st:
        caps = {s:st.enter_context((stage/(s+".caption.jsonl")).open("wb")) for s in expected}
        offsets = Counter()
        with (team/"train.caption.jsonl").open("rb") as f:
            for line in f:
                row = json.loads(line)
                path1, path2 = row["audios"]
                rid = Path(path1).stem
                pid = identity[rid] if path1 == path2 else Path(path2).parent.name
                assert items[pid][1] == rid
                if pid not in members:
                    continue
                s = members[pid]
                assert pid not in index
                index[pid] = caps[s].tell()
                positions[pid] = offsets[s]
                caption_digest[pid] = sha256(json.dumps([row["audios"],row["messages"][-1]["content"]]).encode()).digest()
                offsets[s] += 1
                caps[s].write(line)
        assert offsets == expected
    print("selected",dict(expected),flush=True)
    metrics = defaultdict(Counter)
    source_sets = defaultdict(lambda:defaultdict(set))
    seen=set()
    with ExitStack() as st:
        meta = {s:st.enter_context((stage/(s+".metadata.jsonl")).open("wb")) for s in expected}
        written = Counter()
        for r in rows(team/"train.metadata.jsonl"):
            pid=r["pair_id"]
            if pid not in members:
                continue
            s=members[pid]
            assert pid not in seen and positions[pid] == written[s]
            seen.add(pid)
            rid, a, corp = r["reference_id"], r["artifact"], r["corpus"]
            assert (a,rid) == items[pid][:2]
            rr=ref[rid]
            v=r["v2_pair"]
            audio=v["audios"] if a=="none" else [v["audio_paths"][k] for k in ("reference","degraded")]
            assert sha256(json.dumps([audio,r["description"]]).encode()).digest()==caption_digest[pid]
            if s=="valid":
                assert all(Path(p).is_file() for p in audio)
            for k, value in {"pair":pid,"reference":rid,"group":rr["source_group"],"parent":rr["parent_sha256"]}.items():
                source_sets[s][k].add(value)
            source_sets[s]["alias"].update(keyed(rr))
            if s=="valid":
                for k,value in {"groups":rr["source_group"],"references":rid,"parents":rr["parent_sha256"]}.items():
                    source_sets[s][corp+"|"+k].add(value)
                metrics["valid_corpus_artifact"][corp+"|"+a]+=1
                metrics["valid_level_by_artifact"][a+"|"+str(r["processing_level"])]+=1
                metrics["valid_review_action"][str((r.get("curated_sidecar") or {}).get("decision"))]+=1
            metrics[s+"_artifacts"][a]+=1
            r.update(parent_caption_split=r["caption_split"],parent_caption_row=r["caption_row"],
                     caption_split=s,caption_row=written[s],split_version=VERSION)
            put(meta[s],r)
            written[s]+=1
    assert seen==set(members) and written==expected
    leakage={k:len(source_sets["train"][k]&source_sets["valid"][k]) for k in ["pair","reference","group","parent","alias"]}
    assert not any(leakage.values())
    order=balanced_train(train_ids,items,ref)
    exposures=Counter(items[p][0] for p in order)
    assert set(order)==train_ids and 10*exposures["none"]==len(order)
    assert all(40*exposures[a]==9*len(order) for a in ART)
    with (stage/"train.caption.jsonl").open("rb") as src,(stage/"train.balanced.jsonl").open("wb") as out,(stage/"train.balanced.ids.jsonl").open("wb") as side:
        for pid in order:
            src.seek(index[pid])
            out.write(src.readline())
            put(side,{"pair_id":pid})
    report={"version":VERSION,"seed":SEED,"parent_team":str(team),"design_groups_and_rows":DESIGN,
            "unique_pairs":expected,"balanced_exposures":exposures,"quarantined_parent_train_pairs":len(items)-len(members),
            "counts":dict(metrics),"source_counts":{s:{k:len(v) for k,v in d.items()} for s,d in source_sets.items()},
            "observed_overlap":leakage,"reserved_groups":sorted(hold),"reserved_aliases":sorted(aliases),
            "reserved_groups_in_named_historical_training_provenance":sorted(hold&historic),
            "parent_team_checksums_sha256":hashfile(team/"SHA256SUMS")}
    (stage/"selection.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    with (stage/"metadata.jsonl").open("xb") as master:
        for split in ("train", "valid"):
            with (stage/(split+".metadata.jsonl")).open("rb") as side:
                shutil.copyfileobj(side, master, length=8 << 20)
    with (stage/"SHA256SUMS").open("w") as f:
        for p in sorted(stage.iterdir()):
            if p.name!="SHA256SUMS":
                f.write(f"{hashfile(p)}  {p.name}\n")
    stage.rename(dest)
    print("published",dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    main(args.project,args.output)
