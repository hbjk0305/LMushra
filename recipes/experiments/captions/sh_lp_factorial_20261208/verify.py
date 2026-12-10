from pathlib import Path
import csv,json,hashlib
p=Path('/scratch/tingyup2/projects/AudioLM/production')
refs=json.loads(Path('references.json').read_text())
ids={r['reference_id'] for r in refs};groups={r['group'] for r in refs}
assert len(ids)==len(refs)==49 and len(groups)==40
vref=set();vgroup=set();n=0
for line in open(p/'phase1_real_speech_music_v2_curated_half_v1/mixed_dev_v1/valid.metadata.jsonl'):
    j=json.loads(line);vref.add(j['reference_id']);vgroup.add(j['source_group']);n+=1
split=dict(validation_rows=n,shared_validation_groups=len(groups&vgroup),shared_validation_references=len(ids&vref))
assert split['shared_validation_groups']==split['shared_validation_references']==0
Path('split_check.json').write_text(json.dumps(split,indent=2))
corrective=set()
for part in ('main','supplement'):
    for line in open(p/f'phase1_corrective_captions_v1/release/{part}.metadata.jsonl'):
        corrective.add(json.loads(line)['reference_id'])
assert not (corrective & ids)
cases=list(csv.DictReader(open('factorial.csv')))
assert len(cases)==1029 and len(set((r['reference_id'],r['start'],r['p'],r['lp']) for r in cases))==1029
assert sum(int(r['start'])>0 and int(r['lp'])>0 for r in cases)==588
assert len(json.load(open('curated_waveforms.json')))==960
assert Path('training_signal_results.png').read_bytes().startswith(b'\x89PNG')
inv=json.load(open('inventory.json'))
assert inv['counts']['base/start_hz']=={'4000':250000} and inv['counts']['balanced_unique/start_hz']=={'4000':97179}
names=('REPORT.md','protocol.md','inventory.py','factorial.py','curated_waveforms.py','summarize.py','verify.py','references.json','inventory.json','factorial.csv','signal_summary.json','curated_waveforms.json','split_check.json','training_signal_results.png')
Path('SHA256SUMS').write_text(''.join(hashlib.sha256(Path(k).read_bytes()).hexdigest()+'  '+k+'\n' for k in names))
print('Verified references, source separation, control grid, published rows, inventory, and figure. Checksums recorded.')
