"""Find a same-reference, identical-prose LP/SH example and inspect the saved waveforms."""
from collections import defaultdict
import gzip, json, sqlite3, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import hashlib
from scipy.ndimage import maximum_filter1d

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
H=ROOT/'production/phase1_real_speech_music_v2_curated_half_v1'
sys.path.insert(0,str(ROOT/'LMushra/src'))
from deepmushra_data.stft import STFTConfig,analyze

def sha(x):return hashlib.sha256(x).hexdigest()
def load_at(f,off):
    f.seek(off);return json.loads(f.readline())
def change(x,y,mask):
    a=x[mask].sum();b=y[mask].sum()
    return float(10*np.log10(b/a)) if min(a,b)>0 else None

with gzip.open(OUT/'pair_screen.jsonl.gz','rt') as f:
    eligible={r['pair_id'] for r in map(json.loads,f)}
db=sqlite3.connect((H/'work/build.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
groups=defaultdict(lambda:defaultdict(list))
for pid,a,ref,off,q,txt in db.execute("select c.id,c.a,c.ref,c.off,c.quality,r.caption from candidates c join selected using(id) join review r using(id) where c.a in ('LP','SH')"):
    if pid in eligible:groups[ref,txt][a].append((pid,off,q))
paired=[(k,v) for k,v in groups.items() if len(v)==2]
if not paired: raise ValueError("No identical same-reference captions")
matching=[(abs(lp[2]-sh[2]),sha((lp[0]+sh[0]).encode()),k,lp,sh) for k,v in paired for lp in v['LP'] for sh in v['SH']]
matching.sort(key=lambda x:(x[0]>2,x[1]))
diff,_,(ref,txt),lp,sh=matching[0]
demo={'reference_id':ref,'original_for_both':txt,'groups_with_same_ref_and_exact_text':len(paired),
      'distinct_refs_with_same_ref_and_exact_text':len({k[0] for k,v in paired}),
      'same_ref_and_exact_text_pair_combinations':len(matching),'difference_in_proxy':diff}
with (ROOT/'production/phase1_real_speech_music_v2/manifests/base_audio_index.jsonl').open('rb') as base:
 for a,(pid,off,q) in [('LP',lp),('SH',sh)]:
    b=load_at(base,off); assert b['pair_id']==pid and b['reference_id']==ref and b['split']=='train'
    p=b['audio_paths']
    with (ROOT/'production/phase1_real_speech_music_v1/manifests/checkpoint_1000000/train.metadata.jsonl').open('rb') as f:original=load_at(f,b['v1_metadata_byte_offset'])
    assert original['sample_id']==pid
    deg=original['metadata']['degradation']; cfg=deg['algorithm_evidence'].get('stft') or {'n_fft':2048,'hop_length':512}
    grid=STFTConfig(cfg['n_fft'],cfg['hop_length'])
    power=[]
    for role in ['reference','degraded']:
        path=Path(p[role]);assert sha(path.read_bytes())==b['sha256'][role]
        y,sr=sf.read(path,always_2d=True);assert sr==44100
        fr,t,z=analyze(y,sr,grid);power.append(abs(z[:,:,0])**2)
    x,y=power; active=x>=max(float(x.max())*1e-8,1e-30)
    detail={'id':pid,'quality_proxy':q,'corpus':b['dataset'],'params':b['parameters'],'archived_band_delta_db':b['measurements']['spectral_energy_change_db_by_band']}
    if a=='LP':
        cut=b['parameters']['cutoff_hz'];stop=cut+b['parameters']['transition_hz']
        for name,select in [('below_passband',fr<cut),('above_stopband',fr>=stop)]:
            detail[name+'_db']=change(x,y,active & select[None,:])
            detail[name+'_reference_energy_fraction']=float(x[:,select].sum()/x.sum())
    else:
        m=deg['mask'];mask_path=Path(original['source_dataset'])/m['path']
        assert sha(mask_path.read_bytes())==m['sha256']
        with np.load(mask_path) as archive:
            assert np.allclose(archive['frequencies_hz'],fr) and np.allclose(archive['times_s'],t)
            mask=archive['selected_mask'][:,:,0]
        assert mask.shape==active.shape
        p=b['parameters'];width=p['band_width_hz'];start=p['start_hz']; eligible_bins=fr>=start
        sel=mask & eligible_bins & active
        neighbor=(maximum_filter1d(mask.astype(np.uint8),size=2*int(np.ceil(width/(fr[1]-fr[0])))+1,axis=1,mode='constant')>0) & (~mask) & eligible_bins & active
        detail.update(eligible_mask_fraction=float(mask[:,eligible_bins].mean()),
                      active_selected_energy_change_db=change(x,y,sel),active_unselected_neighbor_change_db=change(x,y,neighbor),
                      active_selected_cells=int(sel.sum()),active_neighbor_cells=int(neighbor.sum()),
                      reference_energy_fraction_in_selection=float(x[sel].sum()/x.sum()))
        contrasts=[]
        for low in np.arange(start,fr[-1],width):
            band=(fr>=low)&(fr<low+width); s=sel & band; u=active & ~mask & band
            if s.any(axis=1).sum()<5 or u.any(axis=1).sum()<5:continue
            ds=change(x,y,s);du=change(x,y,u)
            if ds is not None and du is not None:contrasts.append(du-ds)
        detail['bands_with_both_mask_states_on_5plus_active_frames']=len(contrasts)
        detail['median_within_band_difference_db']=float(np.median(contrasts)) if contrasts else None
    demo[a]=detail
(OUT/'same_reference_evidence.json').write_text(json.dumps(demo,indent=2)+'\n')
print(json.dumps(demo,indent=1))
