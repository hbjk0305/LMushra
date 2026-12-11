"""Summarize production wording and preselect training-only examples for a future repair pilot."""
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
import gzip, json, re, sqlite3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H = ROOT / 'production/phase1_real_speech_music_v2_curated_half_v1'
technical = re.compile(r'\bcells?\b|\btime[- ]frequency\b|\bpost[- ]reconstruction\b|\bafter reconstruction\b|\baggregate\b',re.I)
def rank(s):return sha256(('pilot-20261207/'+s).encode()).digest()
with gzip.open(HERE/'pair_screen.jsonl.gz','rt') as f:
    index={r['pair_id']:r for r in map(json.loads,f)}
db=sqlite3.connect((H/'work/build.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
ids_by_bucket=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
stats=defaultdict(Counter); details={}; lp_by_ref=defaultdict(list)
for pid,a,group,ref,corpus,level,q,text,action in db.execute('select c.id,c.a,c.g,c.ref,c.corpus,c.lev,c.quality,r.caption,r.action from candidates c join selected using(id) join review r using(id)'):
    if pid not in index:continue
    row=index[pid]; sig=row['signature']
    if not sig:continue
    gap='band_gaps' in (sig['primary'],sig['secondary'])
    for key in (a,a+'/'+action):
        stats[key]['rows']+=1;stats[key]['technical_marker']+=bool(technical.search(text))
    details[pid]={'pair_id':pid,'reference_id':ref,'source_group':group,'corpus':corpus,'level':level,'quality_proxy':q,'original_caption':text,
                  'action':action,'artifact':a,'prior_claim_reader':sig,'sh_hf_only':row['sh_hf_only']}
    if a=='SH':
        bucket=('gap' if gap else 'upper')+('_flag' if row['sh_hf_only'] else '_clear')
        ids_by_bucket[bucket][corpus][group].append(pid)
    else:lp_by_ref[ref].append(pid)
quotas={'upper_flag':80,'upper_clear':40,'gap_flag':40,'gap_clear':40}
chosen=[]
for bucket,quota in quotas.items():
    pool=ids_by_bucket[bucket]
    corpora=deque(sorted(pool,key=lambda k:rank(bucket+k)))
    groups={c:deque(sorted(g,key=lambda k:rank(bucket+k))) for c,g in pool.items()}
    for g in pool.values():
        for values in g.values():values.sort(key=rank,reverse=True)
    for j in range(quota):
        corpus=corpora.popleft()
        group=groups[corpus].popleft()
        candidates=pool[corpus][group]
        pid=candidates.pop()
        chosen.append(dict(details[pid],selection_stratum=bucket))
        if candidates:groups[corpus].append(group)
        if groups[corpus]:corpora.append(corpus)
# For 50 different training references, choose nearest-proxy same-reference LP, without touching dev.
used=set(); controls=[]
for s in sorted(chosen,key=lambda r:rank(r['pair_id'])):
    ref=s['reference_id']
    if ref in used or ref not in lp_by_ref:continue
    pid=min(lp_by_ref[ref],key=lambda p:(abs(details[p]['quality_proxy']-s['quality_proxy']),rank(p)))
    if abs(details[pid]['quality_proxy']-s['quality_proxy'])>5:continue
    controls.append(dict(details[pid],selection_stratum='LP_same_reference',matched_SH=s['pair_id'],
                         quality_proxy_distance=abs(details[pid]['quality_proxy']-s['quality_proxy'])))
    used.add(ref)
    if len(controls)==50:break
assert len(chosen)==200 and len(controls)==50 and len({r['pair_id'] for r in chosen+controls})==250
with (HERE/'pilot_ids.jsonl').open('w') as f:
    for r in chosen+controls:f.write(json.dumps(r,ensure_ascii=False)+'\n')
(HERE/'style_and_pilot.json').write_text(json.dumps({'style_markers':stats,'pattern':technical.pattern,'SH_quotas':quotas,'LP_same_reference':len(controls),
    'pilot_corpora':Counter(r['corpus'] for r in chosen),'pilot_SH_source_groups':len({r['source_group'] for r in chosen}),
    'max_control_proxy_distance':max(r['quality_proxy_distance'] for r in controls)},indent=2)+'\n')
