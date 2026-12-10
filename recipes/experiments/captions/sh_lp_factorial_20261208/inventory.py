from pathlib import Path
from collections import Counter,defaultdict
import json, hashlib, re
import numpy as np
P=Path('/scratch/tingyup2/projects/AudioLM/production')
base=P/'phase1_real_speech_music_v2/manifests'
mix=P/'phase1_real_speech_music_v2_curated_half_v1/mixed_dev_v1'
cur=P/'phase1_corrective_captions_v1/release'
def rows(path):
    with open(path,'rb') as f:
        for line in f: yield json.loads(line)
currefs=set()
groups=set()
counters=defaultdict(Counter)
features=defaultdict(lambda:defaultdict(list))
def record(name,j):
    a=j['artifact']; p=j['parameters']; counters[name][a]+=1
    if a=='SH':
        for key in ['start_hz','run_frames','band_width_hz','attenuation_db']: counters[name+'/'+key][str(p[key])]+=1
        features[name]['probability'].append(p['hole_probability'])
        m=j['measurements']; features[name]['relative_residual_energy'].append(m['relative_residual_energy'])
        for b,v in m['spectral_energy_change_db_by_band'].items(): features[name][b].append(v)
        if 'evidence' in j:
            e=j['evidence'];features[name]['selected_minus_neighbor_db'].append(e['selected_change_db']-e['retained_neighbor_change_db'])
            counters[name+'/caption_action'][j['caption_action']]+=1
    if a=='LP':
        features[name]['lp_cutoff'].append(p['cutoff_hz'])
        if p['cutoff_hz']>=15000: counters[name+'/LP_ge15k'][str(p['cutoff_hz'])]+=1
for name in ('main','supplement'):
    for j in rows(cur/(name+'.metadata.jsonl')):
        currefs.add(j['reference_id']);groups.add(j['source_group']);record(name,j)
exposures=Counter(x['pair_id'] for x in rows(mix/'train.balanced.ids.jsonl'))
refs=defaultdict(dict)
for j in rows(base/'base_audio_index.jsonl'):
    record('base',j); a=j['artifact']; occurrences=exposures.get(j['pair_id'],0)
    if occurrences:
        counters['exposure'][a]+=occurrences
        record('balanced_unique',j)
        if a=='SH' and j['reference_id'] not in currefs:
            refs[j['dataset']][j['reference_id']]=(j['source_group'],j['audio_paths']['reference'])
counters['exposure']['none']=sum(exposures.values())-sum(counters['exposure'].values())
for j in rows(base/'targeted_audio.jsonl'): counters['targeted'][j['artifact']+'/'+j['operator']]+=1
selection=[]
def rank(s): return hashlib.sha256(('shlp-dec8-v1:'+s).encode()).hexdigest()
for corpus,items in sorted(refs.items()):
    per=defaultdict(list)
    for ref,(g,path) in items.items():per[g].append((ref,path))
    ordered=sorted(per,key=lambda g:(g in groups,rank(g)))
    lists={g:sorted(per[g],key=lambda v:rank(v[0])) for g in ordered}
    for i in range(8):
        for g in ordered:
            if i<len(lists[g]) and sum(e['corpus']==corpus for e in selection)<8:
                ref,path=lists[g][i];selection.append(dict(corpus=corpus,group=g,reference_id=ref,path=path,group_in_corrective=g in groups))
print('Selected',len(selection),flush=True)
Path('references.json').write_text(json.dumps(selection,indent=2))
quant=lambda x:dict(zip(('min','p10','median','p90','max'),map(float,np.percentile(x,[0,10,50,90,100]))))
Path('inventory.json').write_text(json.dumps(dict(counts=counters,features={k:{m:quant(v) for m,v in d.items()} for k,d in features.items()},unique_corrective_refs=len(currefs),reference_groups=len(set(x['group'] for x in selection))),indent=2))
