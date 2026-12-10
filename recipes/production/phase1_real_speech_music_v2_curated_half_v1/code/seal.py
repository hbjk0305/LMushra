from pilot_io import *
def main():
 candidate=W/'candidate';dest=W/'release'
 assert not dest.exists()
 gate=json.loads((W/'reports/qualification.json').read_text())
 stats=json.loads((W/'reports/distribution.json').read_text())
 assert gate['passed'] and json.loads((W/'reports/loader.json').read_text())['pairs']==20
 verify=json.loads((W/'reports/manifest_checks.json').read_text())
 eng=json.loads((W/'work/engine.json').read_text())
 jobs=[dict(json.loads(f.read_text()),gpu_count=2 if f.name.startswith(('baseline-','selected-')) else 1) for f in (W/'work/responses').glob('*.done')]
 cost=dict(model=eng['model'],revision=eng['revision'],inference_requests=sum(r['n'] for r in jobs),measured_inference_gpu_hours=sum(r['seconds']*r['gpu_count'] for r in jobs)/3600,basis='Measured request service time times GPU count. NNN used one H100; outstanding final baseline/selected comparison queries used two KNN L40S GPUs, the same pinned model weights and prompts. Includes earlier qualification attempts and excludes idle time and initialization. No tariff available.')
 save(W/'reports/cost.json',cost)
 txt=f"""# DeepMUSHRA curated full V2 training release

The source population is 898,047 full V2 training pairs. The unique view contains {sum(stats['unique'].values()):,} existing pairs. Use train.epoch0.jsonl for the fixed 10% identity and 22.5% per effect exposure. It contains {sum(stats['exposures'].values()):,} rows. train.epoch0.ids.jsonl records their order. train.unique.jsonl and train.metadata.jsonl align in unique order. Use pair_id for joins. No audio was copied or rendered.

## Quality targets

A changed pair inherits its provisional ODAQ-derived 0–100 proxy. An exact identity receives 100 by convention and a zero loss proxy. Human MUSHRA scores are unknown. The loader receives only the reference, processed waveform, common instruction and assistant prose.

## Caption curation

Full V2 and original V1 prose were checked against signal evidence. Where necessary, existing clauses were edited or the pinned Qwen3-32B teacher drafted a replacement using the pair evidence. Automatic assessments are not independent listening observations. See decisions.jsonl for selection, prior wording, decisions and receipt IDs. Unreviewed items outside quotas are not known-bad examples. The fixed evaluation portal was outside this procedure. The random-half comparison uses equal counts per artifact and source group and reuses the automatic rubric: it does not establish external model improvement.

## Reproduction

Use the sibling code and reports in the curation workspace. Run prepare.py once, start code/teacher.sh on an idle H100, then run code/curate.py and code/challenge.py to qualify the reviewer, followed by bash code/release.sh. Restart with the same workspace to reuse completed receipts. Run python code/deliver.py EPOCH for subsequent epoch orders. The original V2 validation view is unchanged.
"""
 (candidate/'DATASET_CARD.md').write_text(txt)
 hashes={p.name:filehash(p) for p in sorted(candidate.iterdir()) if p.is_file() and p.name!='SHA256SUMS'}
 (candidate/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in hashes.items()))
 save(W/'reports/code_hashes.json',{p.name:filehash(p) for p in sorted((W/'code').glob('*.py'))})
 candidate.rename(dest);(W/'work/STOP').touch()
 print(str(dest),flush=True)
if __name__=='__main__':main()
